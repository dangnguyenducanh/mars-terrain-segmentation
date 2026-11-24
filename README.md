# Mars Rover Terrain Segmentation

DeepLabV3+ labels every pixel of a Curiosity navcam image as soil, bedrock, sand or big rock. That is the
terrain map a rover needs to plan a safe drive, and sand matters most because soft sand trapped Spirit.

Data: AI4MARS from NASA JPL ([paper](https://openaccess.thecvf.com/content/CVPR2021W/AI4Space/papers/Swan_AI4MARS_A_Dataset_for_Terrain-Aware_Autonomous_Driving_on_Mars_CVPRW_2021_paper.pdf)).
Full spec and protocol are in [docs/spec.md](docs/spec.md).

## Results

Expert-labelled test sets (100% agreement). Unlabelled pixels, the rover body and terrain beyond 30 m are
excluded.

| Model | Split | IoU soil | IoU bedrock | IoU sand | IoU big rock | mIoU | Pixel acc |
|---|---|---|---|---|---|---|---|
| All soil (baseline) | test_min3 | 0.514 | 0 | 0 | 0 | 0.128 | 0.514 |
| All soil (baseline) | test_min1 | 0.459 | 0 | 0 | 0 | 0.115 | 0.459 |
| **DeepLabV3+ ResNet-50** | test_min3 | **0.986** | **0.943** | **0.974** | 0.395 | **0.825** | 0.986 |
| **DeepLabV3+ ResNet-50** | test_min1 | 0.916 | 0.809 | 0.866 | 0.112 | 0.676 | 0.927 |
| AI4Mars paper (DeepLabv3+, Curiosity NAVCAM) | | | | | | | ≈0.967 |

These are 20 epochs on 16k labelled images, scored at full 1024×1024 resolution against expert labels.

- **Sand.** Sand IoU is 0.97 on the strictest test labels. When sand is missed, it's mostly predicted as
  *bedrock* (54 of 78 hard images in test_min1), not soil.
- **Big rock.** It is 0.04% of labelled pixels. The model finds 96.6% of big-rock pixels on test_min3, but
  its IoU is 0.40 because of false alarms: a 0.4% spill from bedrock alone outweighs all the true big rock.

![Curiosity navcam, expert labels and model prediction for three test_min3 images](docs/img/terrain.png)

Every run appends its rows to `runs/results.csv`.

<!-- figure: Gradio overlay screenshot (python src/app.py runs/<run>/model.pt) -->

## Quickstart

```bash
pip install -r requirements.txt
./download.sh                                  # AI4MARS parquet, ~6.5 GB
python src/metrics.py                          # self-check
python src/baseline.py                         # all-soil baseline
python src/train.py --epochs 1 --limit 200     # smoke test
python src/train.py --run-dir runs/full        # full run (GPU), resumable, ends with evaluate
python src/figure.py runs/full                  # README figure
python src/evaluate.py runs/<run>              # re-score; confusion matrix + sand misses
python src/app.py runs/<run>/model.pt          # Gradio demo
```

### Train in Docker

Needs the NVIDIA container toolkit. Code, `data/` and `runs/` are bind-mounted, so results land in the repo.
The container restarts on failure and resumes from `runs/full/last.pt`.

```bash
./download.sh
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose up -d --build   # train in the background
docker compose logs -f                                             # watch progress
```


## Layout

```
src/metrics.py   confusion matrix, per-class IoU, mIoU, pixel accuracy
src/data.py      masks -> ignore, class weights, Dataset + paired augmentation
src/baseline.py  all-soil baseline
src/train.py     DeepLabV3+ training
src/evaluate.py  full-res test scoring, sand-miss list
src/app.py       Gradio overlay demo
docs/spec.md     spec
data/  runs/     gitignored
```

## Limitations

- **Curiosity only.** The training labels are crowdsourced and sparse; Opportunity and Spirit images are
  not in this release.
- **Big rock IoU is unstable.** Big rock is 0.04% of labelled test pixels, so its score jumps between runs.
- **Pixel accuracy flatters the model.** It is high mostly because soil dominates, so IoU is the honest
  number.
