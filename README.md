# FireVision: forest fire and smoke detection from images and video

M.Tech project. It follows on from the reference paper by Han et al. (2026, *Eng. Appl. of AI* 163, 113099).
The goal is to pick the most accurate model *by experiment*, test whether combining two models helps, add
temporal (video) alerting and weather-robustness testing, and cross-check camera alerts against NASA FIRMS
satellite hotspots.

It has two parts:
1. **Detection research** (experiments in `scripts/`, results in `results/`): which model is most accurate, does combining two help, video and weather robustness.
2. **FireVision Command** (`app/command_app.py`): a command-centre app. It detects a fire from a camera image, a video or NASA FIRMS satellite hotspots, extracts variables from the images, and predicts spread from wind, terrain and fuel. It also estimates the resources needed, compares dispatch strategies, simulates wind shifts and other disruptions live, and issues alerts.

Read **docs/PROJECT_REPORT.md** for the method, every result table, the button guide (§7.6) and the limitations.
Read **DATASETS.md** for the licences and citations. Tests: `python -m pytest -q tests` (20 tests, offline).

## Quick start (demo app, CPU is fine)
```bash
# unzip computervision.zip, then work inside the folder it creates:
cd computervision
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export HF_HUB_DISABLE_XET=1          # Windows PowerShell: $env:HF_HUB_DISABLE_XET=1   (only needed behind strict proxies)
export FIRMS_MAP_KEY=<your key>      # optional: LIVE satellite detection (or paste it in the sidebar)
streamlit run app/command_app.py     # full command centre (recommended)
# streamlit run app/app.py           # simple detector only
```
First steps in the app: press **🎬 Load demo** in the sidebar (real FIRMS fire, 19 Apr 2026, Nilgiris), then walk down the pages
① → ⑦. Or open **① Detect fire**, pick a bundled sample image or video, press **🔍 Analyse**, then **➡ Create incident**.
**API service** (logins, operator-confirmed alerts, SMS/WhatsApp/webhook hooks, metrics):
```bash
pip install -r requirements-service.txt
export FIREVISION_ADMIN_USER=admin FIREVISION_ADMIN_PASSWORD=<choose one>
PYTHONPATH=src uvicorn firevision.service.api:app --port 8000     # docs at http://localhost:8000/docs
# or everything in containers:  cp .env.example .env  (fill in)  &&  docker compose up --build
```
**Upgrade scripts** (report §8): `scripts/gpu_train_all.sh` (GPU fine-tune + full YOLO), `21_rgb_thermal_fusion.py` (FLAME 2),
`22_eval_local_footage.py` (your videos), `24_hard_negatives.py`, `26_export_edge.py` (ONNX/INT8), `27_validate_spread_firms.py`,
`28_fetch_osm_resources.py` (stations, water points, roads), `29_sentinel2_burn_scar.py`,
`30_calibrate_spread.py` (spread calibration on real FIRMS fires), `31_gradcam_pointing.py`, `32_train_segmenter.py`.

**New in round 3 (report §8.4–8.8):** Detect page now has **🚁 Drone** (photo EXIF or DJI .SRT telemetry → fire on the map, burning area)
and **📐 Multi-camera triangulation** tabs; camera images get fire/smoke masks, a Grad-CAM "why" panel, and automatic distance and
plume height from camera geometry on the 30 m terrain model. **Telegram field bot:** set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_IDS`
in `.env` (token from @BotFather), then run `PYTHONPATH=src python -m firevision.service.telegram`. Confirmed alerts then go to Telegram
too, and rangers can `/confirm`, `/reject` and send photos for checking.

Internet is used for: pretrained weights (first run), terrain/land cover for new locations (AWS open data), live FIRMS, and live weather (Open-Meteo). Without it the app falls back to the bundled Nilgiris grid, the FIRMS archive replay and manual weather.
On first launch the app downloads the pretrained backbone weights from the Hugging Face hub (about 150 MB, once).
The trained heads, the YOLO detector, the GRU and `deploy.json` are in `models/`.

## Reproduce the experiments
```bash
# 1. data (D-Fire ~3.2 GB; video sequences: 9.3 GB zip, only val/test are used)
huggingface-cli download hanvithSai/gavin-dfire-raw --repo-type dataset --local-dir data/raw/dfire   # then untar train.tar/test.tar
huggingface-cli download pyronear/wildfires2025 videos/pyronear2025.zip --repo-type dataset --local-dir data/raw/pyro  # unzip val/ test/
python scripts/01_prepare_dfire.py --root data/raw/dfire            # manifests + 224px cache
python scripts/02_extract_features.py --backbones efficientnet_b0 convnext_tiny dinov2_vits14 resnet50 --max_train 6000
python scripts/04_compare_backbones.py                               # E1-E3 backbones + ensembles
python scripts/07_video_temporal.py --root data/raw/pyro/pyronear2025/data --backbones <top2> --max_frames 40   # E6-E8
python scripts/06_weather_robustness.py --backbones <top2>          # E4-E5
python scripts/05_prepare_yolo.py --max_train 5000 --max_val 800 && python scripts/09_train_yolo.py --epochs 6   # E10
python scripts/10_final_eval.py                                      # E11 fusion + models/deploy.json
python scripts/11_make_figures.py
```
`run_all_cpu.sh` is the exact chain used to produce the numbers in the report, on a 4-core CPU with no GPU.

### On a GPU (recommended next step, e.g. RTX laptop or Colab T4)
```bash
python scripts/05_prepare_yolo.py                       # full train/val
python scripts/09_train_yolo.py --model yolo11s.pt --imgsz 640 --epochs 60 --batch 32 --device 0
python scripts/08_finetune.py --backbone convnext_tiny --epochs 10 --device cuda   # end-to-end fine-tune
```
The CPU numbers in the report are a lower bound. The GPU commands train on all data for longer.

## Layout
```
app/command_app.py          FireVision Command (detect -> incident -> forecast -> resources -> live/disruptions -> alerts)
app/ui.py                   theme, KPI cards, maps
app/app.py                  simple detector app (image, video, satellite)
src/firevision/             data, models, metrics, weather corruptions, temporal rules, FIRMS client, inference
src/firevision/command/     satellite (live/replay + clustering), aoi (DEM + WorldCover on demand), weather_live,
                            cv_features (variables from images/video), incident (detection -> simulated incident),
                            geometry (camera ranging, triangulation, drone projection), spread_eval (FIRMS validation/calibration)
src/firevision/segment.py   fire/smoke patch segmenter;  explain.py  Grad-CAM
fireline/                   fire-spread + response engine (Rothermel/Byram CA, agents, strategies, disruptions, alerts)
config/default.yaml         every physical/response parameter (ESTIMATED values marked)
data/processed/             bundled Nilgiris terrain/fuel grid;  data/firms_archive/  real VIIRS archive (replay)
demo/                       sample images (D-Fire, CC0) and videos (Pyronear, Apache-2.0)
docs/screens/               screenshots
src/firevision/service/     REST API (FastAPI), SQLite store, notification hooks, Telegram bot;  Dockerfile, docker-compose.yml, deploy/
scripts/01..11              reproducible experiment pipeline
models/                     deploy.json + trained heads/detector/GRU
results/                    every CSV/JSON behind the report tables + logs
docs/PROJECT_REPORT.md      full project document;  docs/figures/  plots
DATASETS.md                 dataset/weights licences and citations
```
