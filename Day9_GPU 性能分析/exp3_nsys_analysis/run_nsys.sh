#!/usr/bin/env bash
# 实验 3：用 Nsight Systems 采集并分析 Softmax 执行时间线。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-/home/niuxiang/miniconda3/envs/infraLearning/bin/python}"
# Nsight Systems 可执行文件：优先使用环境变量 NSYS_BIN
DEFAULT_NSYS="/home/niuxiang/miniconda3/envs/infraLearning/nsight-compute-2025.1.0/host/target-linux-x64/nsys"
NSYS_BIN="${NSYS_BIN:-$(command -v nsys || echo "$DEFAULT_NSYS")}"
if [[ ! -x "$NSYS_BIN" ]]; then
  echo "nsys not found: $NSYS_BIN" >&2
  exit 1
fi

OUT="$HERE/out"
mkdir -p "$OUT"
ITERS="${ITERS:-20}"

echo "==> using nsys: $NSYS_BIN ($($NSYS_BIN --version | head -1))"
echo "==> profiling (iters=$ITERS) ..."
"$NSYS_BIN" profile \
  --force-overwrite true \
  --trace=cuda,nvtx \
  --output "$OUT/softmax_profile" \
  "$PY" "$HERE/profile_target.py" --iters "$ITERS"

echo "==> exporting sqlite ..."
"$NSYS_BIN" export \
  --type sqlite \
  --force-overwrite true \
  --output "$OUT/softmax_profile.sqlite" \
  "$OUT/softmax_profile.nsys-rep"

echo "==> running nsys stats ..."
"$NSYS_BIN" stats \
  --force-export true \
  --report cuda_gpu_kern_sum,cuda_api_sum,nvtx_sum \
  --format csv \
  --output "$OUT/stats" \
  "$OUT/softmax_profile.nsys-rep" || true

echo "==> summarizing ..."
"$PY" "$HERE/summarize_nsys.py" --sqlite "$OUT/softmax_profile.sqlite" --out "$OUT"
echo "==> done. report: $OUT/nsys_summary.md"
echo "    timeline: $OUT/softmax_profile.nsys-rep (open with nsys-ui)"
