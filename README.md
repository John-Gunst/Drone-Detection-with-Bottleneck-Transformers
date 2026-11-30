# Does temporal information help spot drones? (RGB + motion-map fusion, PyTorch)

Two frozen ImageNet ResNet34 backbones feed a Multimodal Bottleneck Transformer
(4 bottleneck tokens, 8 heads, dim 512) with a class head and a grid detection head.
The backbones are frozen, so their features are computed once and cached. After that,
only the fusion block and heads train.

## The experiment

A motion map is computed from the same camera as the RGB frame, so it is not a new
sensor. What it adds is time: it is built from frames t-2, t-1 and t, while the RGB
stream sees only frame t. Comparing "RGB + motion" with "RGB alone" cannot tell
temporal information apart from simply having a second stream and twice the
parameters, so the experiment adds two controls:

| condition | stream A | stream B | role |
|---|---|---|---|
| `rgb` | RGB t | – | baseline |
| `rgb+rgb` | RGB t | the same RGB t | capacity control |
| `rgb+shuffled_motion` | RGB t | motion map from another video | information control |
| `rgb+motion` | RGB t | motion map (t-2, t-1, t) | main condition |
| `motion` | – | motion map | motion alone |

- **H1**: `rgb+motion` > `rgb+rgb`. The gain is temporal information, not capacity.
- **H2**: the gain is largest for distant / small targets (distance bins from the
  dataset sheet; Johnson size bins).
- **H3**: motion lowers drone <-> bird confusion (flapping vs. rigid motion).

Conditions are compared on the same test videos with a paired bootstrap that resamples
whole videos (`results/ablation.json` -> `comparisons`). For H2, `rgb+motion` vs `rgb+rgb`
(and vs `rgb`) is also broken down per class (`class:drone`, ...) and for drone videos per
distance (`drone/close`, ...), because distance and class overlap in this dataset: a bigger
gain at "distant" could otherwise just be a bigger gain on airplanes. H3 is tested the same
way, with drone→bird and bird→drone rates and a video-level interval
(`confusion_comparisons`). Test has only 7 bird videos (51 in the whole dataset), so read
the H3 interval, not the point value. Each run stores a fingerprint of the split, and
runs made on a different split are never resumed. With ~40 test videos, the
spread between seeds alone understates the uncertainty. Report the interval.
Fusion type (concat / joint / bottleneck) is a side experiment on `rgb+motion`
(`--fusion-compare`).

## Memory

Training reads features from memory-mapped files (`cache/<name>/packed/`, made once
by `pack_cache.py`), so RAM use stays around 1 GB however big the dataset is. The old
loader read the whole cache into RAM and concatenated it (~12 GB peak), which got it
killed on a 16 GB laptop. Linux will show the packed files in "buff/cache". That
memory is reclaimable and is not what runs a machine out of memory.

```
mbt_drone/            library: motion maps, data, backbones + fusion variants, metrics, training
cache_features.py     step 1  videos -> motion maps -> frozen ResNet34 tokens on disk
resplit.py            step 1b split stratified by class x distance, then packs (one-time, ~1 min)
pack_cache.py                 per-video cache -> memory-mapped files per split
run_ablation.py       step 2  the 5 conditions, N seeds, same recipe, paired bootstrap; resumable
noise_ablation.py     step 3  Gaussian noise on one modality at test time, re-score all models
demo.py               step 4  side-by-side video: RGB + box | motion map
fill_deck_results.py  step 5  writes results/*.json into the results tables of the slide deck
tests/                fusion-block checks (shapes, bottleneck-only path, overfit one batch)
make_synthetic.py     tiny fake dataset for smoke tests only
MBT_pipeline.ipynb    the same steps as a notebook
```

## Setup (Fedora)

```bash
python -m venv ~/venvs/mbt && source ~/venvs/mbt/bin/activate
# AMD GPU (ROCm). Plain `pip install torch` gives a build that can't see AMD GPUs.
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.2
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.version.hip)"
```

`mbt_drone/common.py` sets `HSA_OVERRIDE_GFX_VERSION=11.0.0`, which RDNA3 laptop
GPUs (RX 7700S = gfx1102) usually need. If PyTorch picks the iGPU, run with
`HIP_VISIBLE_DEVICES=0`. If there is no GPU, everything falls back to CPU. Caching is
the slow part on CPU. Training on cached tokens is fine on CPU.

## Run

Easiest: edit the paths at the top of `run_all.sh`, copy the deck into this folder, then `bash run_all.sh`.
Or step by step:

```bash
python -m pytest -q tests                                  # ~15 s, should be 32 passed

# label check first: no model needed, green = ground truth
python demo.py --video ~/data/dvb/videos/<one>.mpg --annotations ~/data/dvb/annotations \
    --out out/label_check.mp4 --max-frames 300

python cache_features.py --videos ~/data/dvb/videos --annotations ~/data/dvb/annotations \
    --out cache/dvb_384 --img-size 384 --stride 3 --neg-keep 0.3
python resplit.py --cache cache/dvb_384 \
    --description ~/data/svanstrom/Data/Video_dataset_description.xlsx   # balanced split + pack
# (later re-packs without changing the split: python pack_cache.py --cache ... --description ...)
python run_ablation.py --cache cache/dvb_384 --seeds 0 1 2 --epochs 20   # re-run to resume
python noise_ablation.py --cache cache/dvb_384 --annotations ~/data/dvb/annotations
python demo.py --video ~/Downloads/00_02_45_to_00_03_10_cut.mpg \
    --checkpoint runs/rgb+motion_seed0.pt --out ~/Downloads/mbt_demo.mp4
python fill_deck_results.py --deck MBT_Slides_of_DOOM.pptx --results results --out MBT_with_results.pptx
```

**Check the labels first.** The label-check demo above needs no checkpoint. Confirm the green ground-truth box sits on the drone. If it lags
by one frame, add `--frame-offset 1` (or -1) to demo.py and cache_features.py.

## Get labelled data: Svanström drone-detection dataset (recommended)

285 visible-light videos (114 drone, 51 bird, 59 airplane, 61 helicopter), 10 s each,
640×512 at 30 fps, every frame hand-labelled: about 89,000 boxed frames, ~125 MB.

```bash
cd ~/data
git clone --filter=blob:none --sparse https://github.com/DroneDetectionThesis/Drone-detection-dataset svanstrom
cd svanstrom && git sparse-checkout set Data/Video_V && cd ~/path/to/mbt_drone
pip install mat-io
python convert_svanstrom.py --data ~/data/svanstrom/Data/Video_V --out ~/data/svanstrom_labels
```

`run_all.sh` is already set up for these paths and classes. Nearly every frame contains
an object, so the class head learns drone vs bird vs airplane vs helicopter, and the
false-alarm rate is not meaningful on this data.

## No labels? Pseudo-label with your YOLO drone detector

```bash
python pseudo_label.py --videos ~/data/dvb/videos --weights ~/yolo/best.pt \
    --out ~/data/dvb/pseudo_labels --imgsz 1280
python cache_features.py ... --annotations ~/data/dvb/pseudo_labels --skip-unlabeled
```

The best YOLO box per frame becomes the label if it scores at least `--conf` (0.5) and is
backed by nearby detections in neighbouring frames (drops one-frame hits on birds or
bugs). Frames with no kept box are skipped, not labelled "none", because every video
has a drone. `pseudo_label_report.json` shows how many frames each video kept. Then:

- **Hand-check the test videos** with the label-check demo. Only checked frames count
  as honest ground truth, and on the slides you should say the training labels come from YOLO.
- The class head has almost no "none" frames to learn from, so the false-alarm rate
  doesn't mean much. To get negatives, keep a few drone-free clips, or use
  `--write-negatives` if YOLO rarely misses.
- Classes are effectively drone-only. Birds and bugs need their own labels before
  those classes mean anything.

## Data

- Drone-vs-Bird / WOSDETC `.txt` per video (same stem as the video):
  `framenum num_objs x y w h class ...`. Or use one CSV via `--ann-csv` with columns
  `video,frame,x,y,w,h,class`.
- Classes default to `drone bird bug`; for Svanström use `--classes drone bird airplane helicopter`. Label 0 is always "none". Unknown class names
  are ignored.
- The split is **by video**, never by frame, stratified by class x distance
  (`resplit.py`; the earlier hash split put 16 of 37 val videos in one class). Adjacent frames are
  near-duplicates, so a frame-level split would leak.
- The model predicts one object per frame. On frames with several objects the largest
  is the target. `n_obj` is stored if you want to report how often that happens.

## Metrics (what the numbers mean)

Every frame yields one prediction (box, class, score = 1 − P(none)).
Svanström has almost no empty frames (8 across all splits), so the false-alarm rate is
reported as n/a (it needs at least 50 empty frames). AP50 here effectively measures
"right class and IoU ≥ 0.5", ranked by confidence.

- **AP50**: a true positive needs an object present, the right class, and IoU ≥ 0.5.
  All-point interpolated AP over all test frames, so false alarms on empty frames count.
- **mean IoU** on frames that contain an object. **frame acc** = none/class correct at 0.5.
- **recall@0.5 by Johnson bin**: object's smaller side in original pixels.
  <8 px is below recognition (4 cycles ≈ 8 px), 8–13 px is recognition, and ≥13 px
  (6.4 cycles) is identification.
- Seeds: mean ± std over seeds. With few test videos, std across seeds understates
  the real uncertainty, so report the number of test videos and frames too.

## Known limits

- Stride-32 features: at 384 px input a 1920 px frame is downscaled 5×, so a 10 px
  drone becomes about 2 px, a fraction of one token. Expect the <8 px bin to be weak.
  The fix (tiling or a stride-16 layer3 tap) costs more compute. Defer it with the
  cloud work.
- One box per frame, and no tracking in this package.
- The Svanström IR videos are NOT recorded alongside the visible ones (same-numbered
  IR/V clips mostly have different distance classes), so RGB + thermal fusion is not
  possible on this dataset without finding matching clips by hand.
- Deck: `fill_deck_results.py` fills rows named like the conditions (`RGB only`,
  `RGB + RGB`, `RGB + shuffled motion`, `RGB + motion`, `Motion only`). Add rows for
  the two controls to `tbl_ablation`; `Bottleneck (MBT)` maps to `rgb+motion`.
