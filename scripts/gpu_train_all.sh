#!/usr/bin/env bash
# Upgrade 1: full GPU training (run on your RTX laptop or Colab). Nothing here was run in the CPU build;
# results appear in results/ only after you run it. Approximate times on an RTX 3060/4060 (estimates, not measured).
set -euo pipefail
export HF_HUB_DISABLE_XET=1
DEV=${DEV:-cuda}
# 0. data (skip if data/cache exists): D-Fire download + 224 px cache + YOLO layout
[ -f data/cache/train_224.npy ] || python scripts/01_prepare_dfire.py
python scripts/05_prepare_yolo.py                     # full train/val/test, no subsetting
# 1. check the pipeline in 1 minute before the long run
python scripts/08_finetune.py --backbone convnext_tiny+dinov2_vits14 --smoke_test --device $DEV --amp
rm -f models/*SMOKETEST* results/*SMOKETEST*
# 2. end-to-end fine-tune of the single best backbone and of the deployed pair (~1-2 h each)
python scripts/08_finetune.py --backbone convnext_tiny --epochs 10 --bs 64 --lr 1e-4 --device $DEV --amp
python scripts/08_finetune.py --backbone convnext_tiny+dinov2_vits14 --epochs 10 --bs 48 --lr 5e-5 --device $DEV --amp --deploy
# 3. same with hard look-alike negatives up-weighted (needs results/hard_negatives_train.csv from scripts/24)
[ -f results/hard_negatives_train.csv ] && python scripts/08_finetune.py --backbone convnext_tiny+dinov2_vits14 --epochs 10 --bs 48 --lr 5e-5 --device $DEV --amp --hard_neg_weight 3 --tag _hardneg
# 4. full YOLO: all training images, 640 px, 60 epochs (~2-4 h)
python scripts/09_train_yolo.py --model yolo11s.pt --imgsz 640 --epochs 60 --batch 32 --device 0 --name dfire_yolo11s_full
# 5. compare against the frozen-feature results in the report (same test split, paired bootstrap)
python scripts/25_compare_finetuned.py
echo "To use the fine-tuned model in the app:  export FIREVISION_DEPLOY=models/deploy_finetuned.json"
