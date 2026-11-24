# Spec: Mars Rover Terrain Segmentation

Status: 2026-11-25. Full 20-epoch run trained in Docker and evaluated on both expert test sets.

## Goal

Label every pixel of a Curiosity navcam image as soil, bedrock, sand or big rock. This is the terrain
information a rover needs to plan a safe drive. Sand matters most: soft sand is what trapped Spirit.

The baseline to beat is "everything is soil".

## Data

| Item | Value |
|---|---|
| Source | AI4MARS (NASA JPL), Curiosity subset on Hugging Face `hassanjbara/AI4MARS`, CC0 → `data/ai4mars/*.parquet`, 6.5 GB (`./download.sh`) |
| Rows | train 18,130 (crowdsourced labels) · test_min1, test_min2, test_min3: 322 each (expert labels, 100% agreement) |
| Columns | `image`, `label_mask`, `rover_mask`, `range_mask` (1024×1024 uint8 PNG), plus `has_masks` and `has_labels` |
| Classes | 0 soil · 1 bedrock · 2 sand · 3 big rock (taller than 30 cm, at least 50 cm wide) · 255 no label |
| Test label pixels (min3) | soil 60.1 M · bedrock 26.2 M · sand 30.6 M · big rock 0.08 M |

`data.load_split` reads the parquet files through `datasets`, keeps only the rows with `has_labels`, and
memory-maps them. The first call builds an Arrow cache in `data/hf_cache`, about the same size again.

## Protocol

1. **Masks.** Rover body (`rover_mask > 0`) and terrain beyond 30 m (`range_mask > 0`) are set to 255,
   because labellers were told to skip them. Pixels set to 255 are left out of the loss and the metrics.
2. **Split.** 10% of train is held out for validation, using a seeded random permutation. test_min3 and
   test_min1 are used only by `evaluate.py`, after training.
3. **Resizing.** Images use bilinear interpolation and masks use **nearest-neighbour**. Training runs at
   512×512. At evaluation, logits are upsampled to the full 1024×1024 and scored against the original
   labels.

## Pipeline (`src/`)

| Step | File | Details |
|---|---|---|
| Metrics | `metrics.py` | 4×4 confusion matrix over labelled pixels, then per-class IoU, mIoU over the classes present, and pixel accuracy. Includes a self-check |
| Baseline | `baseline.py` | All-soil prediction on test_min3 and test_min1 |
| Data | `data.py` | `prepare` applies the masks. Class weights are 1 − class share over 2,000 training images, as in the AI4Mars paper. `Terrain` applies the same horizontal flip to image and mask, plus brightness and contrast jitter |
| Model | `train.py` | `smp.DeepLabV3Plus("resnet50", encoder_weights="imagenet", classes=4)`, weighted CE with `ignore_index=255`, AdamW with a one-cycle schedule (3e-4), bf16 autocast, batch 8, 20 epochs. Keeps the checkpoint with the best val mIoU |
| Evaluate | `evaluate.py` | Full-resolution test scores, `confusion_<split>.csv`, and `sand_misses_<split>.csv`: each image's sand recall and what the sand was predicted as |
| Demo | `app.py` | Gradio: upload an image and get a colour overlay, with sand highlighted and the share of each class |

GPU budget: the host GPU is shared. At 512 px with batch 8 the run needs well under 10 GB, so size the batch
to the free VRAM minus a 3 GB margin. `--limit 200 --epochs 1` is the smoke test.

## Metrics

- **Headline:** per-class IoU and mIoU on test_min3 (strictest labels) and test_min1 (densest labels).
- **Also reported:** pixel accuracy, only to compare with the paper. It is inflated because soil dominates.
- **Sand IoU** gets its own column in the README and the resume line.

## Results so far

| Model | Split | IoU soil | IoU bedrock | IoU sand | IoU big rock | mIoU | Pixel acc |
|---|---|---|---|---|---|---|---|
| All soil (baseline) | test_min3 | 0.514 | 0 | 0 | 0 | 0.128 | 0.514 |
| All soil (baseline) | test_min1 | 0.459 | 0 | 0 | 0 | 0.115 | 0.459 |
| DeepLabV3+ R50, smoke (180 imgs, 1 epoch) | test_min3 | 0.897 | 0.859 | 0.787 | 0.000 | 0.635 | 0.923 |
| DeepLabV3+ R50, smoke (180 imgs, 1 epoch) | test_min1 | 0.820 | 0.726 | 0.636 | 0.001 | 0.546 | 0.851 |
| DeepLabV3+ R50, full (runs/full, best val epoch 19) | test_min3 | 0.986 | 0.943 | 0.974 | 0.395 | 0.825 | 0.986 |
| DeepLabV3+ R50, full | test_min1 | 0.916 | 0.809 | 0.866 | 0.112 | 0.676 | 0.927 |
| AI4Mars paper (DeepLabv3+) | Curiosity NAVCAM test | | | | | | ≈0.967 |

### Error analysis (runs/full)

Confusion matrices, as % of each true class (rows = truth):

| truth \ pred | soil | bedrock | sand | big rock |
|---|---|---|---|---|
| soil (min3) | 99.2 | 0.7 | 0.1 | 0.0 |
| bedrock (min3) | 1.3 | 98.2 | 0.1 | 0.4 |
| sand (min3) | 0.1 | 2.2 | 97.7 | 0.0 |
| big rock (min3) | 3.4 | 0.0 | 0.0 | 96.6 |
| sand (min1) | 0.6 | 10.5 | 88.7 | 0.2 |
| big rock (min1) | 17.7 | 25.1 | 7.5 | 49.7 |

- **Sand.** It is confused with *bedrock*, not soil as the guide expected. In test_min1, 78 of 170 sand
  images have sand recall below 0.5, and in 54 of those the sand is predicted as bedrock. Next step: review
  those images for flat, smooth bedrock that resembles rippled sand.
- **Big rock.** It is a precision problem, not a recall one. On test_min3 it has 96.6% recall but IoU 0.40,
  because false alarms (mostly from bedrock) outnumber its 77k true pixels.
- **test_min1 vs test_min3.** min1 includes pixels only one expert labelled, which are harder and more
  ambiguous. mIoU drops from 0.825 to 0.676 there.

## Done criteria

- [x] Data downloaded: 18,130 train rows and 3 × 322 test rows.
- [x] Metric self-check, and the baseline in `runs/results.csv`.
- [x] Smoke train (`--limit 200 --epochs 1`) runs end to end, including `evaluate.py`. It took about 11 s
  per 180 images on a shared GPU, so a full epoch is about 20 min and 20 epochs about 6–7 h.
- [x] Full run: test_min3 mIoU 0.825 vs 0.128 for the all-soil baseline. Confusion matrices are in `runs/full/`.
- [ ] Sand-miss review: what the worst 20 images have in common (lighting, texture, distance).
- [x] README figure (`src/figure.py` → `docs/img/terrain.png`).

## Risks

- **Big rock is 0.04% of test_min3 labelled pixels.** Its IoU will swing between runs. Report it with
  that caveat.
- **Crowdsourced training labels are sparse and noisy.** Expert test labels are cleaner, so a gap between
  val and test is expected.
- **Validation leakage.** Neighbouring frames from the same sol can land in both train and val, which makes
  val optimistic. Test is unaffected.
