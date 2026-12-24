#!/bin/bash
# Full experiment chain used for the report (CPU-only build machine). See README for GPU settings.
set -x
export HF_HUB_DISABLE_XET=1
while pgrep -f 02_extract_features >/dev/null; do sleep 10; done
python3 scripts/04_compare_backbones.py > results/log_compare.txt 2>&1
TOP2=$(python3 -c "import pandas as pd;print(' '.join(pd.read_csv('results/backbone_comparison.csv').model[:2]))")
python3 scripts/07_video_temporal.py --root /home/user/data/videos/pyronear2025/data --backbones $TOP2 --max_frames 40 > results/log_video.txt 2>&1
python3 scripts/06_weather_robustness.py --backbones $TOP2 > results/log_weather.txt 2>&1
python3 scripts/09_train_yolo.py --model weights/yolo11n.pt --imgsz 416 --epochs 6 --batch 16 > results/log_yolo.txt 2>&1
echo CHAIN_DONE > results/chain.done
