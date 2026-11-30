#!/usr/bin/env bash
# Full pipeline in the right order. Edit the paths below, then:  bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"

# Svanström dataset (labelled; see README "Get labelled data"):
VIDEOS=~/data/svanstrom/Data/Video_V
ANNOTATIONS=~/data/svanstrom_labels   # made by convert_svanstrom.py (or by pseudo_label.py if YOLO_WEIGHTS is set)
CLASSES="drone bird airplane helicopter"
YOLO_WEIGHTS=""                       # your YOLO 11x drone .pt -> pseudo-labels into $ANNOTATIONS; blank = labels already exist
CHECK_VIDEO=""                        # one labelled video for the label check (blank = first one found)
DESCRIPTION=~/data/svanstrom/Data/Video_dataset_description.xlsx   # close/medium/distant per video
DEMO_VIDEO=~/Downloads/00_02_45_to_00_03_10_cut.mpg
DECK=../MBT_Slides_of_DOOM.pptx       # original deck (left unchanged)
CACHE=cache/dvb_384
SEEDS="0 1 2"
EPOCHS=20

mkdir -p out results

echo "== 1/7 unit tests"
python -m pytest -q tests

SKIP=""
if [ -n "$YOLO_WEIGHTS" ]; then
  echo "== pseudo-labels from $YOLO_WEIGHTS"
  python pseudo_label.py --videos "$VIDEOS" --weights "$YOLO_WEIGHTS" --out "$ANNOTATIONS" --imgsz 1280
  SKIP="--skip-unlabeled"
fi

if ! ls "$ANNOTATIONS"/*.txt >/dev/null 2>&1; then
  echo "No label files in $ANNOTATIONS."
  echo "Set YOLO_WEIGHTS at the top of this script to make pseudo-labels, or point ANNOTATIONS at real labels."
  exit 1
fi
if [ -z "$CHECK_VIDEO" ]; then
  # the video whose label file has the most boxed frames
  BEST=$(for f in "$ANNOTATIONS"/*.txt; do echo "$(awk '$2>0' "$f" | wc -l) $(basename "$f" .txt)"; done | sort -rn | head -n 1)
  if [ "${BEST%% *}" = "0" ]; then
    echo "Label files exist but none has a box. YOLO kept nothing: see $ANNOTATIONS/pseudo_label_report.json"
    echo "Try a lower --conf (e.g. 0.3) or check --class in the pseudo_label.py line."
    exit 1
  fi
  CHECK_VIDEO=$(find "$VIDEOS" -type f -name "${BEST#* }.*" | head -n 1)
fi
echo "== 2/7 label check (no model needed): $CHECK_VIDEO"
python demo.py --video "$CHECK_VIDEO" --annotations "$ANNOTATIONS" --out out/label_check.mp4
echo "Open out/label_check.mp4: the green box should sit on the drone in every frame."
read -r -p "Labels line up? [y/N] " ok
if [[ ! "$ok" =~ ^[Yy] ]]; then
  echo "Stop here. Re-run the check with --frame-offset 1 (or -1) on demo.py, then pass the"
  echo "same --frame-offset to cache_features.py below."
  exit 1
fi

echo "== 3/7 cache frozen ResNet34 features (one-time, slowest step)"
python cache_features.py --videos "$VIDEOS" --annotations "$ANNOTATIONS" \
    --out "$CACHE" --img-size 384 --stride 3 --neg-keep 0.3 --classes $CLASSES $SKIP

echo "== 3b/7 pack the cache into memory-mapped files (one-time, keeps training RAM low)"
if ! grep -q split_method "$CACHE/meta.json"; then
  # balanced train/val/test by class x distance; also packs
  python resplit.py --cache "$CACHE" --description "$DESCRIPTION"
elif [ ! -f "$CACHE/packed/pack.json" ]; then
  python pack_cache.py --cache "$CACHE" --description "$DESCRIPTION"
fi

echo "== 4/7 experiment: 5 conditions x seeds ($SEEDS); re-running resumes after a crash"
python run_ablation.py --cache "$CACHE" --seeds $SEEDS --epochs "$EPOCHS"

echo "== 5/7 additive-noise ablation"
python noise_ablation.py --cache "$CACHE" --annotations "$ANNOTATIONS"

echo "== 6/7 demo video"
python demo.py --video "$DEMO_VIDEO" --checkpoint runs/rgb+motion_seed0.pt \
    --annotations "$ANNOTATIONS" --out out/mbt_demo.mp4

echo "== 7/7 write results into the deck"
if [ -f "$DECK" ]; then
  python build_deck.py --deck "$DECK" --out MBT_updated.pptx   # data/program/results/impact slides
  python fill_deck_results.py --deck MBT_updated.pptx --results results --out MBT_with_results.pptx
else
  echo "Deck not found at $DECK; copy it here and run fill_deck_results.py yourself."
fi
echo "Done: results/, out/mbt_demo.mp4, MBT_with_results.pptx"
