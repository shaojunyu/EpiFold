#!/usr/bin/env python
"""
Interactive tuning sandbox for peak-anchored loop calling.

Strategy:
  1. Run loop_calling once with very loose params to collect ALL candidate
     peak-pair loops and their per-loop statistics (fold, obs, score).
  2. Embed loop data + heatmap panels into a self-contained HTML.
  3. JS sliders let the user adjust fold/count/score thresholds in real time
     and see the loop count update instantly — no Python re-run needed.

Keep good threshold values in sync with 05_peak_apa_loops.py.
"""
import os, sys, gzip, json, warnings
import numpy as np
import pandas as pd
import yaml
import cooler

PROJ_DIR_TMP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJ_DIR_TMP, "src"))
from epifold.interpret.loop_calling import call_loops as _call_loops_module, LoopParams

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR   = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TMP_BASE   = os.path.join(PROJ_DIR, "tmp", "multi-modal")
DATA_DIR   = os.path.join(os.path.dirname(SCRIPT_DIR), "data", "HCT116")
OUT_DIR    = os.path.join(os.path.dirname(SCRIPT_DIR), "results", "_tune")
os.makedirs(OUT_DIR, exist_ok=True)

# ── dataset ────────────────────────────────────────────────────────────────────
MARK      = "H3K27ac"
BASE      = "HCT116"
RES       = 5_000
CHROM     = "chr11"
PEAK_FILE = "ENCFF083ADY_HCT116_H3K27ac.bed.gz"

# ── sliding-window parameters ──────────────────────────────────────────────────
WINDOW_MB  = 8    # must be large enough to cover max loop distance (4Mb)
STEP_MB    = 4    # 50 % overlap so no loop is cut at window edge

# ── loose params — collect all candidates; user tightens in browser ───────────
LOOSE_PARAMS = LoopParams(
    method="poisson", min_dist_bins=20, max_dist_bins=800,
    fold_thresh=1.5, min_count=3, fdr=0.1, nms_radius=0, is_log2=False,
)

# ── display ────────────────────────────────────────────────────────────────────
DISP_MB   = 3      # heatmap panel width (Mb)
N_WINDOWS = 6      # panels to show (chosen by peak density)
LOG2_VMAX = 6.0


# ── helpers ───────────────────────────────────────────────────────────────────

def get_cool():
    run_dir = os.path.join(TMP_BASE, BASE, MARK, "seq_chip")
    hp = yaml.safe_load(open(os.path.join(run_dir, "lightning_logs", "hparams.yaml")))["data_params"]
    cf = hp["cool_files"][0]
    cf = cf if os.path.isabs(cf) else os.path.join(PROJ_DIR, cf)
    uri = f"{cf}::resolutions/{RES}" if cf.endswith(".mcool") else cf
    return cooler.Cooler(uri)


def native(clr):
    for cand in (CHROM, CHROM[3:], f"chr{CHROM}"):
        if cand in clr.chromnames:
            return cand
    raise ValueError(f"{CHROM} not in cooler")


def load_peaks():
    rows = []
    path = os.path.join(DATA_DIR, PEAK_FILE)
    with gzip.open(path, "rt") as fh:
        for line in fh:
            cols = line.split()
            if cols[0] != CHROM:
                continue
            start = int(cols[1]); end = int(cols[2])
            try:    summit = start + int(cols[9])
            except: summit = (start + end) // 2
            rows.append({"summit": summit})
    df = pd.DataFrame(rows).sort_values("summit").reset_index(drop=True)
    df["bin"] = df["summit"] // RES
    return df


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    clr      = get_cool()
    nc       = native(clr)
    chrom_bp = int(clr.chromsizes[nc])
    n_total  = clr.extent(nc)[1] - clr.extent(nc)[0]

    peaks    = load_peaks()
    peak_set = set(peaks["bin"].values)
    print(f"{CHROM}: {n_total} bins, {len(peaks)} peaks")

    # ── 1. Loose loop calling (one pass) ─────────────────────────────────────
    win_bins  = WINDOW_MB * 1_000_000 // RES
    step_bins = STEP_MB   * 1_000_000 // RES
    p = LOOSE_PARAMS

    print("Running loose loop calling…")
    chunks = []
    for ws in range(0, n_total, step_bins):
        we   = min(ws + win_bins, n_total)
        e_bp = min(we * RES, chrom_bp)
        if we - ws < p.min_dist_bins + 2 * p.donut_w + 2:
            continue
        M_win = clr.matrix(balance=False).fetch(f"{nc}:{ws*RES}-{e_bp}").astype(np.float32)
        M_win = np.nan_to_num(M_win, nan=0.0)

        df_win = _call_loops_module(M_win, p, return_dataframe=True)
        if df_win.empty:
            continue

        df_win["bin1"] += ws
        df_win["bin2"] += ws

        mask   = df_win["bin1"].isin(peak_set) & df_win["bin2"].isin(peak_set)
        df_win = df_win[mask]
        if not df_win.empty:
            chunks.append(df_win)

    if chunks:
        loops = (pd.concat(chunks, ignore_index=True)
                   .sort_values("score", ascending=False)
                   .drop_duplicates(subset=["bin1", "bin2"], keep="first")
                   .reset_index(drop=True))
    else:
        loops = pd.DataFrame(columns=["bin1","bin2","distance","obs","expected","fold","score"])

    loops["start1"]      = (loops["bin1"] * RES).astype(int)
    loops["start2"]      = (loops["bin2"] * RES).astype(int)
    loops["distance_bp"] = (loops["distance"] * RES).astype(int)
    print(f"Candidate peak-pair loops: {len(loops)}")

    # ── 2. Choose display windows by peak density ─────────────────────────────
    disp_n   = DISP_MB * 1_000_000 // RES
    peak_wins = peaks["bin"].values // disp_n
    top_wins  = pd.Series(peak_wins).value_counts().head(N_WINDOWS).index.tolist()

    heatmaps    = []
    win_bs_list = []
    win_labels  = []
    win_ticks   = []

    print("Fetching display heatmaps…")
    for dw in top_wins:
        s   = int(dw) * DISP_MB * 1_000_000
        e   = min(s + DISP_MB * 1_000_000, chrom_bp)
        bs  = s // RES
        M_d = clr.matrix(balance=False).fetch(f"{nc}:{s}-{e}").astype(np.float32)
        M_d = np.nan_to_num(M_d, nan=0.0)
        R   = np.round(np.log2(M_d + 1), 2)
        nb  = R.shape[0]

        heatmaps.append(R.tolist())
        win_bs_list.append(int(bs))
        win_labels.append(f"{CHROM}:{s/1e6:.1f}–{e/1e6:.1f} Mb")

        ts = max(1, nb // 6)
        tv = list(range(0, nb, ts))
        tt = [f"{(s + v*RES)/1e6:.1f}Mb" for v in tv]
        win_ticks.append({"vals": tv, "text": tt})

    # ── 3. Serialise loop data ────────────────────────────────────────────────
    cols = ["bin1","bin2","start1","start2","distance_bp","obs","expected","fold","score"]
    records = loops[cols].copy()
    for c in ["obs","expected","fold","score"]:
        records[c] = records[c].round(2)
    loop_json = records.to_dict(orient="records")

    # ── 4. Score stats for slider init ───────────────────────────────────────
    score_max = float(np.ceil(loops["score"].quantile(0.99))) if len(loops) else 20.0
    fold_max  = float(np.ceil(loops["fold"].quantile(0.99)))  if len(loops) else 10.0
    count_max = float(np.ceil(loops["obs"].quantile(0.99)))   if len(loops) else 50.0

    # ── 5. Build HTML ─────────────────────────────────────────────────────────
    plotly_cmap = json.dumps([[0.0,"#FFFFFF"],[0.25,"#FFDFDF"],
                               [0.5,"#FF7575"],[0.75,"#FF2626"],[1.0,"#F70000"]])
    win_opts_html = "\n".join(
        f'<option value="{i}">{win_labels[i]}</option>'
        for i in range(len(win_labels)))

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>EpiFold loop tuning — {MARK} {CHROM}</title>
<script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
<style>
  body {{ font-family: monospace; margin: 16px; background: #fafafa; }}
  h3   {{ margin-bottom: 10px; }}
  .controls {{
    display: flex; flex-wrap: wrap; gap: 20px; align-items: flex-end;
    background: white; border: 1px solid #ddd; border-radius: 6px;
    padding: 14px 20px; margin-bottom: 14px;
  }}
  .ctrl {{ display: flex; flex-direction: column; min-width: 180px; }}
  .ctrl label {{ font-size: 12px; color: #555; margin-bottom: 4px; }}
  .ctrl .val  {{ font-size: 14px; font-weight: bold; color: #333; }}
  input[type=range] {{ width: 180px; accent-color: #1f77ff; }}
  select {{ font-family: monospace; font-size: 13px; padding: 4px; }}
  #counter {{
    font-size: 15px; font-weight: bold; color: #1f77ff;
    background: white; border: 1px solid #ddd; border-radius: 6px;
    padding: 8px 14px; margin-bottom: 10px; display: inline-block;
  }}
</style>
</head>
<body>
<h3>Peak-anchored loop tuning — {MARK} 4M ({CHROM})</h3>

<div class="controls">
  <div class="ctrl">
    <label>Fold enrichment (obs/expected) ≥ <span class="val" id="v-fold">2.0</span></label>
    <input type="range" id="s-fold"  min="1.5" max="{min(fold_max, 10.0):.1f}"  step="0.5" value="2.0">
  </div>
  <div class="ctrl">
    <label>Min raw count ≥ <span class="val" id="v-count">5</span></label>
    <input type="range" id="s-count" min="3"   max="{min(count_max, 60.0):.0f}" step="1"   value="5">
  </div>
  <div class="ctrl">
    <label>Min score  −log₁₀(p) ≥ <span class="val" id="v-score">2.0</span></label>
    <input type="range" id="s-score" min="1"   max="{min(score_max, 30.0):.0f}" step="0.5" value="2.0">
  </div>
  <div class="ctrl">
    <label>NMS radius (bins, 1 bin={RES//1000}kb) ≤ <span class="val" id="v-nms">3</span></label>
    <input type="range" id="s-nms"   min="0"   max="15"  step="1"   value="3">
  </div>
  <div class="ctrl">
    <label>Display window</label>
    <select id="s-win">{win_opts_html}</select>
  </div>
</div>

<div id="counter">Loops on {CHROM}: … (in panel: …)</div>
<div id="plot"></div>

<script>
const LOOPS    = {json.dumps(loop_json)};
const HMAPS    = {json.dumps(heatmaps)};
const WIN_BS   = {json.dumps(win_bs_list)};
const WIN_TICK = {json.dumps(win_ticks)};
const CMAP     = {plotly_cmap};
const ZMAX     = {LOG2_VMAX};
const RES      = {RES};
const CHROM    = "{CHROM}";

var initWin = 0;
var initNb  = HMAPS[0].length;
var initTs  = Math.max(1, Math.floor(initNb / 6));
var initTv  = Array.from({{length: Math.ceil(initNb/initTs)}}, (_,i) => i*initTs);

Plotly.newPlot('plot',
  [
    {{ type:'heatmap', z: HMAPS[0], colorscale: CMAP, zmin: 0, zmax: ZMAX,
       colorbar: {{title:'log2(cnt+1)', thickness:12, len:0.5}},
       hoverinfo:'skip' }},
    {{ type:'scatter', x:[], y:[], mode:'markers', showlegend:false,
       marker:{{symbol:'circle-open', size:12, color:'rgba(31,119,255,0.9)',
               line:{{width:2}}}},
       text:[], hovertemplate:'%{{text}}<extra></extra>' }}
  ],
  {{
    width:820, height:820,
    xaxis:{{tickvals:initTv, ticktext:initTv.map(v=>((WIN_BS[0]+v)*RES/1e6).toFixed(1)+'Mb'),
            showgrid:false, zeroline:false, constrain:'domain'}},
    yaxis:{{tickvals:initTv, ticktext:initTv.map(v=>((WIN_BS[0]+v)*RES/1e6).toFixed(1)+'Mb'),
            autorange:'reversed', showgrid:false, zeroline:false,
            scaleanchor:'x', scaleratio:1}},
    plot_bgcolor:'white', paper_bgcolor:'white',
    margin:{{l:70, r:40, t:40, b:70}},
    hoverlabel:{{bgcolor:'white', font:{{size:12, family:'monospace'}}}}
  }}
);

function fmt(n) {{ return n.toLocaleString(); }}

// Greedy NMS: LOOPS must be pre-sorted by score descending (Python ensures this).
function applyNms(loops, radius) {{
  if (radius <= 0) return loops;
  var keep = new Uint8Array(loops.length).fill(1);
  for (var i = 0; i < loops.length; i++) {{
    if (!keep[i]) continue;
    var b1i = loops[i].bin1, b2i = loops[i].bin2;
    for (var j = i + 1; j < loops.length; j++) {{
      if (!keep[j]) continue;
      if (Math.abs(loops[j].bin1 - b1i) <= radius &&
          Math.abs(loops[j].bin2 - b2i) <= radius) {{
        keep[j] = 0;
      }}
    }}
  }}
  return loops.filter((_, i) => keep[i]);
}}

function update() {{
  var fold  = parseFloat(document.getElementById('s-fold').value);
  var count = parseFloat(document.getElementById('s-count').value);
  var score = parseFloat(document.getElementById('s-score').value);
  var nms   = parseInt(document.getElementById('s-nms').value);
  var win   = parseInt(document.getElementById('s-win').value);

  document.getElementById('v-fold').textContent  = fold.toFixed(1);
  document.getElementById('v-count').textContent = count.toFixed(0);
  document.getElementById('v-score').textContent = score.toFixed(1);
  document.getElementById('v-nms').textContent   = nms + ' (' + (nms*RES/1000).toFixed(0) + 'kb)';

  var thresholded = LOOPS.filter(l => l.fold >= fold && l.obs >= count && l.score >= score);
  var filtered = applyNms(thresholded, nms);

  var bs = WIN_BS[win];
  var nb = HMAPS[win].length;
  var panel = filtered.filter(l => l.bin1 >= bs && l.bin2 < bs + nb);

  var bx = [], by = [], texts = [];
  panel.forEach(l => {{
    var bi = l.bin1 - bs, bj = l.bin2 - bs;
    bx.push(bj, bi);
    by.push(bi, bj);
    var h = '<b>' + fmt(l.start1) + ' – ' + fmt(l.start2) + '</b><br>' +
            'Dist: ' + Math.round(l.distance_bp/1000) + ' kb<br>' +
            'Obs: ' + l.obs + '  Exp: ' + l.expected + '<br>' +
            '<b>Fold: ' + l.fold + '  Score: ' + l.score + '</b>';
    texts.push(h, h);
  }});

  Plotly.restyle('plot', {{z: [HMAPS[win]]}}, [0]);
  Plotly.restyle('plot', {{x:[bx], y:[by], text:[texts]}}, [1]);

  var tk = WIN_TICK[win];
  Plotly.relayout('plot', {{
    'xaxis.tickvals': tk.vals,
    'xaxis.ticktext': tk.text,
    'yaxis.tickvals': tk.vals,
    'yaxis.ticktext': tk.text
  }});

  document.getElementById('counter').textContent =
    'Loops on {CHROM}: ' + fmt(filtered.length) +
    '  (in panel: ' + panel.length + ')';
}}

['s-fold','s-count','s-score','s-nms'].forEach(id =>
  document.getElementById(id).addEventListener('input', update));
document.getElementById('s-win').addEventListener('change', update);

update();
</script>
</body>
</html>"""

    out = os.path.join(OUT_DIR, "tune_interactive_H3K27ac_4M.html")
    with open(out, "w") as f:
        f.write(html)
    print(f"\nSaved: {out}  ({os.path.getsize(out)//1024} KB)")


if __name__ == "__main__":
    main()
