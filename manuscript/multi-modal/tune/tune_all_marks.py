#!/usr/bin/env python
"""
Generate a single interactive HTML for all mark × scale combinations.

For each combo:
  - Run loose Poisson loop calling on chr11 (sliding windows).
  - Keep only peak-pair loops.
  - Embed loop stats + 3 heatmap panels (2 Mb each) into the HTML.

The HTML has Mark + Scale dropdowns, four sliders (fold / count / score / NMS),
a window selector, and a live loop-count display.  Everything runs in the browser;
no Python re-run needed.

Output: results/_tune_peak_apa/tune_all_marks.html
"""
import os, sys, gzip, json, warnings
import numpy as np
import pandas as pd
import yaml
import cooler

PROJ_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJ_DIR, "src"))
from epifold.interpret.loop_calling import call_loops as _call_loops, LoopParams

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TMP_BASE   = os.path.join(PROJ_DIR, "tmp", "multi-modal")
DATA_DIR   = os.path.join(os.path.dirname(SCRIPT_DIR), "data", "HCT116")
OUT_DIR    = os.path.join(os.path.dirname(SCRIPT_DIR), "results", "_tune")
os.makedirs(OUT_DIR, exist_ok=True)

CHROM = "chr11"

MARKS = ["H3K27ac", "H3K27me3", "CTCF", "RNAP2", "H3K4me1"]
SCALES = {
    "4M": {"base": "HCT116",        "res": 5_000},
    "8M": {"base": "HCT116_8M_10K", "res": 10_000},
}
PEAK_FILES = {
    "H3K27ac":  "ENCFF083ADY_HCT116_H3K27ac.bed.gz",
    "H3K27me3": "ENCFF806AYM_HCT116_H3K27me3.bed.gz",
    "CTCF":     "4DNFI4KMVSMY_HCT116_CTCF.bed.gz",
    "RNAP2":    "4DNFI4KMVSMY_HCT116_RNAPII.bed.gz",
    "H3K4me1":  "ENCFF963BLP_HCT116_ H3K4me1.bed.gz",
}
DEFAULT_COUNT = {5_000: 5, 10_000: 10}
DEFAULT_NMS   = {5_000: 8, 10_000: 4}   # bins, both = 40 kb

WINDOW_MB = 8
STEP_MB   = 4
DISP_MB   = 2     # display panel width
N_PANELS  = 3     # panels per combo (by peak density)
LOG2_VMAX = 6.0


# ── helpers ───────────────────────────────────────────────────────────────────

def get_cool(mark, scfg):
    run_dir = os.path.join(TMP_BASE, scfg["base"], mark, "seq_chip")
    hp_path = os.path.join(run_dir, "lightning_logs", "hparams.yaml")
    if not os.path.exists(hp_path):
        return None
    hp = yaml.safe_load(open(hp_path))["data_params"]
    cf = hp["cool_files"][0]
    cf = cf if os.path.isabs(cf) else os.path.join(PROJ_DIR, cf)
    uri = f"{cf}::resolutions/{scfg['res']}" if cf.endswith(".mcool") else cf
    try:
        return cooler.Cooler(uri)
    except Exception:
        return None


def native(clr, chrom):
    for c in (chrom, chrom[3:], f"chr{chrom}"):
        if c in clr.chromnames:
            return c
    return None


def load_peaks(mark, chrom):
    path = os.path.join(DATA_DIR, PEAK_FILES[mark])
    rows = []
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if cols[0] != chrom:
                continue
            s, e = int(cols[1]), int(cols[2])
            try:    summit = s + int(cols[9])
            except: summit = (s + e) // 2
            rows.append(summit)
    return sorted(rows)


def build_combo(mark, scale, scfg):
    res = scfg["res"]
    clr = get_cool(mark, scfg)
    if clr is None:
        print(f"  [{mark} {scale}] cooler not found — skipping")
        return None

    nc = native(clr, CHROM)
    if nc is None:
        print(f"  [{mark} {scale}] {CHROM} not in cooler — skipping")
        return None

    summits  = load_peaks(mark, CHROM)
    if not summits:
        print(f"  [{mark} {scale}] no peaks — skipping")
        return None

    peak_bins = np.array(sorted(set(s // res for s in summits)))
    peak_set  = set(peak_bins.tolist())

    chrom_bp  = int(clr.chromsizes[nc])
    n_total   = clr.extent(nc)[1] - clr.extent(nc)[0]
    win_bins  = WINDOW_MB * 1_000_000 // res
    step_bins = STEP_MB   * 1_000_000 // res

    loose = LoopParams(
        method="poisson",
        min_dist_bins=100_000 // res,
        max_dist_bins=4_000_000 // res,
        fold_thresh=1.5, min_count=3, fdr=0.1, nms_radius=0, is_log2=False,
    )

    chunks = []
    for ws in range(0, n_total, step_bins):
        we   = min(ws + win_bins, n_total)
        e_bp = min(we * res, chrom_bp)
        if we - ws < loose.min_dist_bins + 2 * loose.donut_w + 2:
            continue
        M = clr.matrix(balance=False).fetch(f"{nc}:{ws*res}-{e_bp}").astype(np.float32)
        M = np.nan_to_num(M, nan=0.0)
        df = _call_loops(M, loose, return_dataframe=True)
        if df.empty:
            continue
        df["bin1"] += ws; df["bin2"] += ws
        mask = df["bin1"].isin(peak_set) & df["bin2"].isin(peak_set)
        df = df[mask]
        if not df.empty:
            chunks.append(df)

    if chunks:
        loops = (pd.concat(chunks, ignore_index=True)
                   .sort_values("score", ascending=False)
                   .drop_duplicates(subset=["bin1","bin2"], keep="first")
                   .reset_index(drop=True))
    else:
        loops = pd.DataFrame(columns=["bin1","bin2","distance","obs","expected","fold","score"])

    loops["start1"]      = (loops["bin1"] * res).astype(int)
    loops["start2"]      = (loops["bin2"] * res).astype(int)
    loops["distance_bp"] = (loops["distance"] * res).astype(int)
    print(f"  [{mark} {scale}] {len(peaks_df := pd.DataFrame({'bin': list(peak_set)}))} peaks, "
          f"{len(loops)} candidate loops")

    # choose N_PANELS display windows by peak density
    disp_n    = DISP_MB * 1_000_000 // res
    pw        = np.array(list(peak_set)) // disp_n
    top_wins  = pd.Series(pw).value_counts().head(N_PANELS).index.tolist()

    heatmaps = []; win_bs_list = []; win_labels = []; win_ticks = []
    for dw in top_wins:
        s  = int(dw) * DISP_MB * 1_000_000
        e  = min(s + DISP_MB * 1_000_000, chrom_bp)
        bs = s // res
        M_d = clr.matrix(balance=False).fetch(f"{nc}:{s}-{e}").astype(np.float32)
        M_d = np.nan_to_num(M_d, nan=0.0)
        R   = np.round(np.log2(M_d + 1), 1)
        nb  = R.shape[0]
        heatmaps.append(R.tolist())
        win_bs_list.append(int(bs))
        win_labels.append(f"{CHROM}:{s/1e6:.1f}–{e/1e6:.1f} Mb")
        ts = max(1, nb // 5)
        tv = list(range(0, nb, ts))
        tt = [f"{(s + v*res)/1e6:.1f}Mb" for v in tv]
        win_ticks.append({"vals": tv, "text": tt})

    cols = ["bin1","bin2","start1","start2","distance_bp","obs","expected","fold","score"]
    rec  = loops[cols].copy() if not loops.empty else pd.DataFrame(columns=cols)
    for c in ["obs","expected","fold","score"]:
        rec[c] = rec[c].round(2)
    loop_list = rec.to_dict(orient="records")

    score_max = float(np.ceil(loops["score"].quantile(0.99))) if len(loops) > 10 else 20.0
    fold_max  = float(np.ceil(loops["fold"].quantile(0.99)))  if len(loops) > 10 else 10.0
    count_max = float(np.ceil(loops["obs"].quantile(0.99)))   if len(loops) > 10 else 50.0

    return {
        "loops":         loop_list,
        "heatmaps":      heatmaps,
        "win_bs":        win_bs_list,
        "win_ticks":     win_ticks,
        "win_labels":    win_labels,
        "res":           res,
        "default_count": DEFAULT_COUNT[res],
        "default_nms":   DEFAULT_NMS[res],
        "score_max":     min(score_max, 30.0),
        "fold_max":      min(fold_max,  10.0),
        "count_max":     min(count_max, 80.0),
    }


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    all_data  = {}
    all_keys  = []

    for mark in MARKS:
        for scale, scfg in SCALES.items():
            key = f"{mark}_{scale}"
            print(f"\n=== {key} ===")
            result = build_combo(mark, scale, scfg)
            if result is not None:
                all_data[key] = result
                all_keys.append(key)

    if not all_data:
        print("No data found.")
        return

    # build dropdown options
    mark_opts  = "\n".join(f'<option value="{m}">{m}</option>' for m in MARKS)
    scale_opts = "\n".join(f'<option value="{s}">{s}</option>' for s in SCALES)

    plotly_cmap = json.dumps([[0.0,"#FFFFFF"],[0.25,"#FFDFDF"],
                               [0.5,"#FF7575"],[0.75,"#FF2626"],[1.0,"#F70000"]])

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>EpiFold loop tuning — all marks × scales</title>
<script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
<style>
  body  {{ font-family: monospace; margin: 16px; background: #fafafa; }}
  h3    {{ margin: 0 0 10px 0; }}
  .row  {{ display:flex; flex-wrap:wrap; gap:16px; align-items:flex-end;
            background:white; border:1px solid #ddd; border-radius:6px;
            padding:12px 18px; margin-bottom:10px; }}
  .ctrl {{ display:flex; flex-direction:column; min-width:160px; }}
  .ctrl label {{ font-size:11px; color:#555; margin-bottom:3px; }}
  .val  {{ font-size:13px; font-weight:bold; color:#222; }}
  input[type=range] {{ width:160px; accent-color:#1f77ff; }}
  select {{ font-size:13px; padding:3px 6px; font-family:monospace; }}
  #counter {{ font-size:14px; font-weight:bold; color:#1f77ff;
               background:white; border:1px solid #ddd; border-radius:5px;
               padding:7px 12px; margin-bottom:8px; display:inline-block; }}
  #no-data {{ display:none; font-size:15px; color:#999; padding:40px;
               text-align:center; }}
</style>
</head>
<body>
<h3>Peak loop tuning — all marks × scales ({CHROM})</h3>

<div class="row">
  <div class="ctrl">
    <label>Mark</label>
    <select id="s-mark">{mark_opts}</select>
  </div>
  <div class="ctrl">
    <label>Scale</label>
    <select id="s-scale">{scale_opts}</select>
  </div>
  <div class="ctrl">
    <label>Fold ≥ <span class="val" id="v-fold">2.0</span></label>
    <input type="range" id="s-fold" min="1.5" max="10" step="0.5" value="2.0">
  </div>
  <div class="ctrl">
    <label>Min count ≥ <span class="val" id="v-count">5</span></label>
    <input type="range" id="s-count" min="3" max="80" step="1" value="5">
  </div>
  <div class="ctrl">
    <label>Score −log₁₀(p) ≥ <span class="val" id="v-score">2.0</span></label>
    <input type="range" id="s-score" min="1" max="30" step="0.5" value="2.0">
  </div>
  <div class="ctrl">
    <label>NMS radius ≤ <span class="val" id="v-nms">8 (40kb)</span></label>
    <input type="range" id="s-nms" min="0" max="20" step="1" value="8">
  </div>
  <div class="ctrl">
    <label>Window</label>
    <select id="s-win"></select>
  </div>
</div>

<div id="counter">Loops: …</div>
<div id="no-data">No data for this combination.</div>
<div id="plot"></div>

<script>
const DATA  = {json.dumps(all_data)};
const CMAP  = {plotly_cmap};
const ZMAX  = {LOG2_VMAX};

var plotReady = false;

function fmt(n) {{ return n.toLocaleString(); }}

function applyNms(loops, r) {{
  if (r <= 0) return loops;
  var k = new Uint8Array(loops.length).fill(1);
  for (var i = 0; i < loops.length; i++) {{
    if (!k[i]) continue;
    for (var j = i+1; j < loops.length; j++) {{
      if (!k[j]) continue;
      if (Math.abs(loops[j].bin1 - loops[i].bin1) <= r &&
          Math.abs(loops[j].bin2 - loops[i].bin2) <= r) k[j] = 0;
    }}
  }}
  return loops.filter((_, i) => k[i]);
}}

function currentKey() {{
  return document.getElementById('s-mark').value + '_' +
         document.getElementById('s-scale').value;
}}

function rebuildWindowSelect(d) {{
  var sel = document.getElementById('s-win');
  sel.innerHTML = '';
  d.win_labels.forEach(function(lbl, i) {{
    var opt = document.createElement('option');
    opt.value = i; opt.textContent = lbl;
    sel.appendChild(opt);
  }});
}}

function onComboChange() {{
  var key = currentKey();
  var d   = DATA[key];
  var noDataEl = document.getElementById('no-data');
  var plotEl   = document.getElementById('plot');

  if (!d) {{
    noDataEl.style.display = 'block';
    plotEl.style.display   = 'none';
    document.getElementById('counter').textContent = 'No data';
    return;
  }}
  noDataEl.style.display = 'none';
  plotEl.style.display   = 'block';

  // set scale-appropriate defaults
  document.getElementById('s-count').value = d.default_count;
  document.getElementById('s-nms').value   = d.default_nms;

  rebuildWindowSelect(d);

  if (!plotReady) {{
    var nb0 = d.heatmaps[0].length;
    var ts0 = Math.max(1, Math.floor(nb0/5));
    var tv0 = Array.from({{length: Math.ceil(nb0/ts0)}}, (_, i) => i*ts0);
    var tt0 = tv0.map(v => ((d.win_bs[0]+v)*d.res/1e6).toFixed(1)+'Mb');
    Plotly.newPlot('plot',
      [{{ type:'heatmap', z:d.heatmaps[0], colorscale:CMAP, zmin:0, zmax:ZMAX,
          colorbar:{{title:'log2(cnt+1)', thickness:12, len:0.5}}, hoverinfo:'skip' }},
       {{ type:'scatter', x:[], y:[], mode:'markers', showlegend:false,
          marker:{{symbol:'circle-open', size:10, color:'rgba(31,119,255,0.9)',
                  line:{{width:2}}}},
          text:[], hovertemplate:'%{{text}}<extra></extra>' }}],
      {{ width:820, height:820,
         xaxis:{{tickvals:tv0, ticktext:tt0, showgrid:false, zeroline:false, constrain:'domain'}},
         yaxis:{{tickvals:tv0, ticktext:tt0, autorange:'reversed', showgrid:false,
                 zeroline:false, scaleanchor:'x', scaleratio:1}},
         plot_bgcolor:'white', paper_bgcolor:'white',
         margin:{{l:70, r:40, t:30, b:70}},
         hoverlabel:{{bgcolor:'white', font:{{size:12, family:'monospace'}}}} }}
    );
    plotReady = true;
  }}
  update();
}}

function update() {{
  var key = currentKey();
  var d   = DATA[key];
  if (!d) return;

  var fold  = parseFloat(document.getElementById('s-fold').value);
  var count = parseFloat(document.getElementById('s-count').value);
  var score = parseFloat(document.getElementById('s-score').value);
  var nms   = parseInt(document.getElementById('s-nms').value);
  var win   = parseInt(document.getElementById('s-win').value);

  document.getElementById('v-fold').textContent  = fold.toFixed(1);
  document.getElementById('v-count').textContent = count.toFixed(0);
  document.getElementById('v-score').textContent = score.toFixed(1);
  document.getElementById('v-nms').textContent   =
    nms + ' (' + (nms * d.res / 1000).toFixed(0) + 'kb)';

  var thr      = d.loops.filter(l => l.fold >= fold && l.obs >= count && l.score >= score);
  var filtered = applyNms(thr, nms);
  var bs       = d.win_bs[win];
  var nb       = d.heatmaps[win].length;
  var panel    = filtered.filter(l => l.bin1 >= bs && l.bin2 < bs + nb);

  var bx = [], by = [], texts = [];
  panel.forEach(function(l) {{
    var bi = l.bin1 - bs, bj = l.bin2 - bs;
    bx.push(bj, bi); by.push(bi, bj);
    var h = '<b>' + fmt(l.start1) + ' – ' + fmt(l.start2) + '</b><br>' +
            'Dist: ' + Math.round(l.distance_bp/1000) + ' kb<br>' +
            'Obs: ' + l.obs + '  Exp: ' + l.expected + '<br>' +
            '<b>Fold: ' + l.fold + '  Score: ' + l.score + '</b>';
    texts.push(h, h);
  }});

  var tk = d.win_ticks[win];
  Plotly.restyle('plot', {{z: [d.heatmaps[win]]}}, [0]);
  Plotly.restyle('plot', {{x:[bx], y:[by], text:[texts]}}, [1]);
  Plotly.relayout('plot', {{
    'xaxis.tickvals': tk.vals, 'xaxis.ticktext': tk.text,
    'yaxis.tickvals': tk.vals, 'yaxis.ticktext': tk.text
  }});

  document.getElementById('counter').textContent =
    'Loops on {CHROM}: ' + fmt(filtered.length) +
    '  (in panel: ' + panel.length + ')';
}}

// wire up events
document.getElementById('s-mark').addEventListener('change',  onComboChange);
document.getElementById('s-scale').addEventListener('change', onComboChange);
['s-fold','s-count','s-score','s-nms'].forEach(function(id) {{
  document.getElementById(id).addEventListener('input', update);
}});
document.getElementById('s-win').addEventListener('change', update);

// initial render
onComboChange();
</script>
</body>
</html>"""

    out = os.path.join(OUT_DIR, "tune_all_marks.html")
    with open(out, "w") as f:
        f.write(html)
    print(f"\nSaved: {out}  ({os.path.getsize(out)//1024} KB)")
    print(f"Combos included: {', '.join(all_data.keys())}")


if __name__ == "__main__":
    main()
