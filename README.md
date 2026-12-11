# OrbitStiefel for multimodal low-rank adaptation

This project asks how a low-rank adapter changes visual question answering after LLaVA-v1.5-7B is fine-tuned on 10,000 IconQA text-choice examples. We compare a local LoRASculpt+ control and OrbitStiefel at language-model ranks 16, 32 and 64. OrbitStiefel selects sparse generators for the language adapters, enforces orthogonal directions through QR, protects leading subspaces of frozen attention weights and shrinks the connector's learned scales. The connector rank is 128 for both methods.

## Reproduce the final report from the archived scores

Clone the public repository and run the following commands from its root. These two scripts use the Python 3.10 standard library and finish in seconds on a CPU. They require no model or dataset downloads.

```bash
git clone https://github.com/weitao040702-coder/LoRASculptPlus_OptimizerAblations.git
cd LoRASculptPlus_OptimizerAblations
python3 scripts/milestone_results.py --final-report
python3 scripts/report_figure.py --output report-output/figure-1.svg
```

The first command after cloning and entering the repository prints the evaluation protocol (Table 1), all six runs and their within-rank differences (Table 2), the OCR-VQA answer-count differences and the rank-64 weighting calculation. The figure command writes the training diagram (Figure 1) as a vector graphic. The two JSON files in `milestone_results/` contain the archived benchmark percentages. Run `python3 scripts/milestone_results.py` for the historical two-decimal display.

| LLM rank | Method | OK-VQA | OCR-VQA | GQA | TextVQA | Four-task mean |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16 | Local control | 57.60 | 63.60 | 60.77 | 57.04 | 59.7525 |
| 16 | OrbitStiefel | 57.66 | 62.70 | 61.35 | 56.86 | 59.6425 |
| 32 | Local control | 57.15 | 63.45 | 61.07 | 57.73 | 59.8500 |
| 32 | OrbitStiefel | 58.01 | 62.90 | 61.59 | 57.07 | 59.8925 |
| 64 | Local control | 57.51 | 63.15 | 61.11 | 57.36 | 59.7825 |
| 64 | OrbitStiefel | 58.18 | 62.95 | 61.69 | 57.08 | 59.9750 |

Scores are percentages. The last column is the equal-weight mean of four reported scores. OrbitStiefel gains on OK-VQA and GQA and loses on both reading tasks at each rank. The mean differences are −0.1100, +0.0425 and +0.1925 percentage points. All runs use seed 42. The available scores cover upstream performance after adaptation. Held-out IconQA and pre-adaptation scores are unavailable.

## Set up the training and inference environment

Use Linux with Bash, Python 3.10, a compatible NVIDIA driver, one or two sufficiently large NVIDIA GPUs, `curl`, `unzip`, `tar`, GNU `sha256sum`, `flock` and a C++ build toolchain. The historical environment used CUDA 12.8 PyTorch wheels and DeepSpeed 0.16.9. Allow tens of minutes for installation, several hours for downloads and extraction, and well over 100 GB for models and datasets. Install the CUDA wheel first so the DeepSpeed build can discover PyTorch.

```bash
python3.10 -m venv .venv_new_scheme
source .venv_new_scheme/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-milestone.txt
python -m pip install -e . --no-deps
source setup_env.sh
```

The final environment uses `requirements-milestone.txt`. The `--no-deps` flag on the editable install preserves these versions because `pyproject.toml` also contains older LLaVA pins. In a new shell, activate the virtual environment and source `setup_env.sh` again.

## Prepare the final datasets and base models

The downloader retrieves the public LLaVA and CLIP weights and raw archives. Its final protocol normalizes the GQA and TextVQA question paths. The following commands also retrieve the OCR metadata and the GQA test-dev answers. Dataset and model access terms are linked under [Data and code sources](#data-and-code-sources).

```bash
export LORASCULPT_FINAL_OCR=1
python scripts/download_public_assets.py --protocol final
mkdir -p assets/data/upstream/downloads assets/data/eval/gqa/data
curl -fL --retry 5 -o assets/data/upstream/downloads/ocrvqa-official-dataset.json https://huggingface.co/datasets/nick121381/ocr_vqa_json/resolve/f6f6a8246fa846768bef63bbe7606e0ad1810162/dataset.json
curl -fL --retry 5 -o assets/data/upstream/downloads/gqa-questions.zip https://huggingface.co/datasets/zrchen03/llava_eval/resolve/main/gqa/questions1.2.zip
unzip -j -o assets/data/upstream/downloads/gqa-questions.zip testdev_balanced_questions.json -d assets/data/eval/gqa/data
python scripts/prepare_milestone_iconqa.py --icon-root assets/data/iconqa/raw/data/iconqa_data --output assets/data/iconqa/iconqa_txt-train-10000-seed42-paper.json
python scripts/prepare_milestone_eval.py --eval-root assets/data/eval --ocr-metadata assets/data/upstream/downloads/ocrvqa-official-dataset.json
python scripts/verify_upstream_eval.py --eval-root assets/data/eval
```

| Input | Expected records | Identification |
| --- | ---: | --- |
| IconQA training subset | 10,000 | SHA-256 `636ef6b88ef780bb82b26fb6f0a573496b0f91d340b406d280e222c90fba1199` |
| OCR-VQA test subset | 2,000 | SHA-256 `9a45d9928cbe35d7a89d0dcd099be67e5c244465ace4d8335ad2be6a057496e9` |
| OK-VQA | 5,046 | Validation questions |
| GQA | 12,578 | Balanced test-dev questions |
| TextVQA | 5,000 | Validation questions |

`LORASCULPT_FINAL_OCR=1` selects `assets/data/eval/ocrvqa/seed42-2000/sampled_ocrvqa_test.jsonl` and the images in `ocrvqa/raw/images`. An existing 5,000-question legacy subset can coexist with the final subset. The final evaluation wrapper sets the variable automatically. Set it explicitly when running individual preparation, verification or evaluation scripts in a new shell. The original authors' subset IDs were unavailable. This project uses the same reconstructed sample for all six adapters.

## Obtain the six adapters

Choose **one** route for a given set of checkpoint directories.

### Use the published inference adapters

```bash
bash scripts/download_milestone_weights.sh
```

The script downloads six archives from the [weights release](https://github.com/weitao040702-coder/LoRASculptPlus_OptimizerAblations/releases/tag/milestone-weights-v1), verifies their SHA-256 checksums, extracts them into `checkpoints/` and sets the local CLIP path in each configuration. Download size is about 2.28 GB in total. The release contains inference adapters. Resuming training requires a training checkpoint with optimizer state.

### Train each adapter

The following commands use one GPU, three epochs, batch size 4 and four accumulation steps, for global batch size 16. Start with the prepared data and unused checkpoint directories. Run the OrbitStiefel block first in a fresh shell with the project environment activated.

```bash
export CUDA_VISIBLE_DEVICES=0 OPTAB_WORLD_SIZE=1 OPTAB_BATCH_SIZE=4 OPTAB_GRAD_ACCUM=4
export OPTAB_GRAD_CHECKPOINTING=False TORCHDYNAMO_DISABLE=1
for rank in 16 32 64; do
  OPTAB_RANK="$rank" OPTAB_TAG="OrbitStiefel-paper-seed42-r${rank}" bash scripts/train_new_scheme.sh
done

export LORASCULPT_ROOT="$PWD" OPTAB_METHOD=original OPTAB_PYTHON="$PWD/.venv_new_scheme/bin/python"
export OPTAB_GRAD_CHECKPOINTING=True
for rank in 16 32 64; do
  export OPTAB_RANK="$rank" OPTAB_OUTPUT="$PWD/checkpoints/Original-paper-seed42-r${rank}"
  export OPTAB_PROGRESS_FILE="$OPTAB_OUTPUT/baseline-progress.json"
  bash scripts/train_original_baseline.sh
done
```

Expect 1,875 optimizer steps per run and an `adapter_model.bin` plus adapter and model configuration in each checkpoint directory. The historical OrbitStiefel trainer times were approximately 1.8, 2.6 and 2.8 hours at ranks 16, 32 and 64. Ranks 16 and 32 used two GPUs with per-device batch 4 and accumulation 2; rank 64 used one GPU. Baseline runs differed in GPU and recovery conditions. Different execution configurations can change the exact scores. The method settings are in `configs/orbit_stiefel.json` and the shared training budget is in `configs/paper_training_protocol.json`.

## Evaluate the six adapters from predictions

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/evaluate_final_report.sh
```

The wrapper verifies the data and adapter paths, then runs each of the four inference and scoring scripts for each adapter. It prints the path of a fresh `eval-output/final-report.*/` directory. Each adapter subdirectory contains predictions, four `result-*.txt` scores and `means.txt` from those new scores. The final `timings.tsv` contains wall-clock seconds for all 24 adapter/dataset evaluations and their serial total.

For planning, allow **about one hour per adapter or six hours serially** on a comparable A100, after setup. An earlier project run on A100 80 GB hardware recorded 3,245–3,304 seconds per adapter, using different adapters and a larger 5,000-question OCR-VQA subset. The selected final runs lack a measured total in the repository. Use the generated timing file for the actual time on your machine. [Historical timing records](https://github.com/weitao040702-coder/LoRASculptPlus_OptimizerAblations/blob/455735a0919aa725826db498205be91765c0cb53/results.csv)

## Check the implementation

```bash
python tests/test_final_data_protocol.py
python tests/test_orbit_stiefel.py
```

These CPU checks run in seconds once the environment is installed. They exercise data preparation and validation, generator supports, orthogonality, gradients, regularization, adapter export and state restoration. The repository also contains PEFT integration and distributed tests in `tests/`. A complete clean-machine download, training and inference cycle for the revised instructions still requires verification.

## Data and code sources

The project builds on [LoRASculpt](https://github.com/LiangJian24/LoRASculpt) and [LLaVA](https://github.com/haotian-liu/LLaVA). The model implementation is in [orbit_stiefel.py](llava/model/orbit_stiefel.py) and the training hooks are in [OrbitStiefel_Trainer.py](llava/train/OrbitStiefel_Trainer.py). The public [LLaVA-v1.5-7B](https://huggingface.co/liuhaotian/llava-v1.5-7b) and [CLIP ViT-L/14-336](https://huggingface.co/openai/clip-vit-large-patch14-336) model cards describe the base weights.

Dataset descriptions and access terms are available from [IconQA](https://iconqa.github.io/), [OK-VQA](https://okvqa.allenai.org/), [OCR-VQA](https://ocr-vqa.github.io/), [GQA](https://cs.stanford.edu/people/dorarad/gqa/) and [TextVQA](https://textvqa.org/dataset/). The individual download URLs are recorded in the scripts and data-preparation commands above.
