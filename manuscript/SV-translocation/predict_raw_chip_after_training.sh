#!/usr/bin/env bash
set -euo pipefail

cd /gpfs/projects/p32700/EpiFold

run_dir=tmp/SV-translocation/GSM5028224/epifold_4m_5k_seq_h3k27ac_raw_shift200
checkpoint_dir="${run_dir}/lightning_logs/checkpoints"
prediction_dir=tmp/SV-translocation/GSM5028224/sv_prediction_raw_chip
training_log="${run_dir}/train.log"

while ! rg -q 'Training complete' "${training_log}" 2>/dev/null; do
  if ! screen -ls 2>/dev/null | rg -q 'epifold_raw_chip_qgpu2004'; then
    echo "Raw-signal training stopped before completion" >&2
    exit 1
  fi
  sleep 30
done

checkpoint="$({
  find "${checkpoint_dir}" -maxdepth 1 -type f \
    -name 'epoch=*-val_loss=*-val_pearson=*.ckpt' -printf '%f\t%p\n'
} | sort -t= -k4,4n | head -1 | cut -f2-)"

if [[ -z "${checkpoint}" ]]; then
  echo "No validation checkpoint found under ${checkpoint_dir}" >&2
  exit 1
fi

echo "Using best checkpoint: ${checkpoint}"

srun --jobid=5837220 -N1 -n1 --cpus-per-task=8 --mem=80G \
  --gres=gpu:1 --gpu-bind=none \
  bash -lc "
    export CUDA_VISIBLE_DEVICES=0
    export MPLCONFIGDIR=/tmp/matplotlib-epifold-raw-chip-predict
    export PYTHONPATH=src
    /gpfs/projects/p32700/conda_envs/epifold/bin/python -u \
      manuscript/SV-translocation/predict_sjall068279_sv.py \
        --checkpoint '${checkpoint}' \
        --cool_file manuscript/data/SV_translocation/GSM5028224/GSM5028224_H3K27ac_HiChIP_SJALL068279_5kb.cool \
        --bw_file manuscript/data/SV_translocation/GSM5028224/GSM5028224_SJALL068279_D1.coverage.bw \
        --bw_transform none \
        --prediction_label 'EpiFold raw-H3K27ac SV prediction' \
        --output_dir '${prediction_dir}' \
        --device cuda:0
  "

echo "Raw-signal prediction complete: ${prediction_dir}"
