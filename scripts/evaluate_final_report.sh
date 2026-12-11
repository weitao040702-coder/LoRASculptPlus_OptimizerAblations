#!/usr/bin/env bash
# Score both methods at all three ranks and record elapsed wall time for this run.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
export LORASCULPT_ROOT="$root"
export LORASCULPT_FINAL_OCR=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# Check inputs before the first model load. A fresh directory prevents accidental
# reuse of predictions from another adapter that happened to have the same name.
python scripts/verify_upstream_eval.py --eval-root assets/data/eval
for method in Original-paper-seed42 OrbitStiefel-paper-seed42; do
  for rank in 16 32 64; do
    test -s "checkpoints/${method}-r${rank}/adapter_model.bin" || {
      echo "Missing adapter: checkpoints/${method}-r${rank}/adapter_model.bin" >&2
      exit 1
    }
  done
done

mkdir -p "$root/eval-output"
run_root="$(mktemp -d "$root/eval-output/final-report.XXXXXXXX")"
echo "Evaluation output: $run_root"
printf 'adapter\tdataset\telapsed_seconds\n' > "$run_root/timings.tsv"
run_start=$SECONDS
for method in Original-paper-seed42 OrbitStiefel-paper-seed42; do
  for rank in 16 32 64; do
    adapter="${method}-r${rank}"
    result="$run_root/$adapter"
    mkdir -p "$result"
    for dataset in okvqa ocrvqa gqa textvqa; do
      eval_start=$SECONDS
      bash "scripts/v1_5/eval/upstream/eval_${dataset}.sh" \
        "$root/checkpoints/$adapter" "$result" "$result/summary.txt"
      printf '%s\t%s\t%d\n' "$adapter" "$dataset" "$((SECONDS - eval_start))" >> "$run_root/timings.tsv"
    done
    python scripts/summarize_milestone_eval.py --result-dir "$result" | tee "$result/means.txt"
  done
done
printf 'ALL\tALL\t%d\n' "$((SECONDS - run_start))" >> "$run_root/timings.tsv"
echo "Completed all 24 evaluations. Timings: $run_root/timings.tsv"
