#!/bin/bash
set -e

gpu_list="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
IFS=',' read -ra GPULIST <<< "$gpu_list"

CHUNKS=${#GPULIST[@]}


MODEL_PATH=""
ROOT="${LORASCULPT_ROOT:-$(cd "$(dirname "$0")/../../../.." && pwd)}"
MODEL_BASE="$ROOT/assets/models/llava-v1.5-7b"
CKPT="llava-v1.5-7b"
SPLIT="ocrvqa"
RESULT_DIR=""
OCR_ROOT="$ROOT/assets/data/eval/ocrvqa"
OCR_QUESTIONS="$OCR_ROOT/sampled_ocrvqa_test.jsonl"
OCR_IMAGES="$OCR_ROOT/sampled_images"
if [[ "${LORASCULPT_FINAL_OCR:-0}" == 1 ]]; then
    OCR_QUESTIONS="$OCR_ROOT/seed42-2000/sampled_ocrvqa_test.jsonl"
    OCR_IMAGES="$OCR_ROOT/raw/images"
fi
eval_input_hash=$(sha256sum < "$OCR_QUESTIONS")
eval_input_hash=${eval_input_hash%% *}
if [[ "${LORASCULPT_FINAL_OCR:-0}" == 1 && "$eval_input_hash" != 9a45d9928cbe35d7a89d0dcd099be67e5c244465ace4d8335ad2be6a057496e9 ]]; then
    echo "Final OCR-VQA annotation checksum mismatch: $OCR_QUESTIONS" >&2
    exit 1
fi
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/eval_serial_guard.sh"


if [ ! -n "$1" ] ;then
    MODEL_PATH=$MODEL_PATH
else
    MODEL_PATH=$1
fi

if [ ! -n "$2" ] ;then
    RESULT_DIR=$RESULT_DIR
else
    RESULT_DIR=$2
fi

if [ ! -n "$3" ] ;then
    SUMMARY_OUTPUT_DIR="None"
else
    SUMMARY_OUTPUT_DIR=$3
fi

OUTPUT_DIR="$RESULT_DIR/$SPLIT/$CKPT"
mkdir -p "$OUTPUT_DIR"





declare -a pids=()
for IDX in $(seq 0 $((CHUNKS-1))); do
    CUDA_VISIBLE_DEVICES=${GPULIST[$IDX]} python -m llava.eval.model_vqa_loader \
        --model-path $MODEL_PATH \
        --model-base $MODEL_BASE \
        --question-file "$OCR_QUESTIONS" \
        --image-folder "$OCR_IMAGES" \
        --answers-file "$OUTPUT_DIR/${CHUNKS}_${IDX}.jsonl" \
        --num-chunks $CHUNKS \
        --chunk-idx $IDX \
        --temperature 0 \
        --conv-mode vicuna_v1 &
    pids+=("$!")
done





status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
if [ "$status" -ne 0 ]; then
    echo "OCR-VQA inference failed" >&2
    exit "$status"
fi

for IDX in $(seq 0 $((CHUNKS-1))); do
    test -s "$OUTPUT_DIR/${CHUNKS}_${IDX}.jsonl" || {
        echo "Missing or empty OCR-VQA shard: $OUTPUT_DIR/${CHUNKS}_${IDX}.jsonl" >&2
        exit 1
    }
done



output_file="$OUTPUT_DIR/llava-v1.5-7b-ocrvqa.jsonl"

# Clear out the output file if it exists.
> "$output_file"

# Loop through the indices and concatenate each file.
for IDX in $(seq 0 $((CHUNKS-1))); do
    cat "$OUTPUT_DIR/${CHUNKS}_${IDX}.jsonl" >> "$output_file"
done
expected_count=$(wc -l < "$OCR_QUESTIONS")
actual_count=$(wc -l < "$output_file")
test "$actual_count" -eq "$expected_count" || {
    echo "OCR-VQA prediction count mismatch: expected=$expected_count actual=$actual_count" >&2
    exit 1
}


python -m llava.eval.eval_ocrvqa \
    --annotation-file "$OCR_QUESTIONS" \
    --result-file "$output_file" \
    --output-dir "$OUTPUT_DIR" \
    --summary-output-dir "$SUMMARY_OUTPUT_DIR"
