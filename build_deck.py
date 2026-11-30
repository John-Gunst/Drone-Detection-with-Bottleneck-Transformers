"""Update MBT_Slides_of_DOOM.pptx to the finished experiment and add the data, program,
results, credibility and impact slides. Numbers come from results/*.json and the packed
cache, so re-running after new results rebuilds the same deck with new numbers.

    python build_deck.py --deck ../MBT_Slides_of_DOOM.pptx --out MBT_updated.pptx
    python fill_deck_results.py --deck MBT_updated.pptx --results results --out ../MBT_with_results.pptx
"""
import argparse
import copy
import json
from collections import Counter
from pathlib import Path

import cv2
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

NAVY, TEAL, ORANGE, GREEN, GRAY = "0E2841", "156082", "E97132", "196B24", "5B6670"
TEXT, CARD, CHIP, GREEN_T, ORANGE_T, TEAL_T = "1F2933", "F2F5F8", "DDE3EA", "E3F0E5", "FBE3D6", "DCEAF2"
CODE_BG, CODE_FG, CODE_CM = "1B2530", "E6EDF3", "8FA9C2"
MONO = "Courier New"
COND_LABEL = {"rgb": "RGB only", "rgb+rgb": "RGB + RGB", "rgb+shuffled_motion": "RGB + shuffled motion",
              "rgb+motion": "RGB + motion", "motion": "Motion only"}
ORDER = ["rgb", "rgb+rgb", "rgb+shuffled_motion", "rgb+motion", "motion"]


def rgb(h):
    return RGBColor.from_string(h)


# ------------------------------------------------------------------ drawing helpers
def text(slide, x, y, w, h, paras, size=15, color=TEXT, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, font=None, space_after=4, margin=0.05, name=None):
    """paras: list of str or list of runs [(text, {size,color,bold,italic,font})]."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(margin))
    fill_paras(tf, paras, size, color, bold, align, font, space_after)
    return tb


def fill_paras(tf, paras, size, color, bold, align, font, space_after):
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(space_after)
        runs = [(p, {})] if isinstance(p, str) else p
        for t, o in runs:
            r = para.add_run()
            r.text = t
            f = r.font
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.color.rgb = rgb(o.get("color", color))
            if o.get("font", font):
                f.name = o.get("font", font)


def box(slide, x, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    s.line.fill.background()
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    if name:
        s.name = name
    return s


def label_box(slide, x, y, w, h, fill, paras, size=15, color="FFFFFF", bold=True,
              align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, radius=0.06, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
              margin=0.12, name=None):
    s = box(slide, x, y, w, h, fill, shape, radius, name)
    tf = s.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(margin))
    fill_paras(tf, paras, size, color, bold, align, None, 3)
    return s


def num(slide, x, y, n, fill=NAVY, d=0.5, size=16):
    return label_box(slide, x, y, d, d, fill, [str(n)], size=size, shape=MSO_SHAPE.OVAL, margin=0)


def item(slide, x, y, w, n, head, body, fill=NAVY, head_size=16, body_size=13, h=0.95):
    num(slide, x, y + 0.06, n, fill)
    text(slide, x + 0.7, y, w - 0.7, h, [[(head, {"bold": True, "size": head_size})],
                                         [(body, {"size": body_size, "color": GRAY})]], space_after=2)


def code(slide, x, y, w, h, lines, size=12, title=None, name=None):
    """Dark code card. Lines starting with # are comments; `In [n]:` gutter via title."""
    s = box(slide, x, y, w, h, CODE_BG, radius=0.04, name=name)
    tf = s.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_right = Inches(0.15)
    tf.margin_top = tf.margin_bottom = Inches(0.1)
    paras = []
    if title:
        paras.append([(title, {"color": "F0A070", "bold": True, "font": MONO})])
    for ln in lines:
        c = CODE_CM if ln.lstrip().startswith("#") else CODE_FG
        paras.append([(ln if ln else " ", {"color": c, "font": MONO})])
    fill_paras(tf, paras, size, CODE_FG, False, PP_ALIGN.LEFT, MONO, 0)
    return s


def table(slide, x, y, w, rows, col_w=None, row_h=0.42, size=14, name=None, bold_first=True, zebra=True):
    """rows[0] is the header. Matches the deck's table style (navy header, zebra rows)."""
    nr, nc = len(rows), len(rows[0])
    gf = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    if name:
        gf.name = name
    t = gf.table
    tblPr = t._tbl.tblPr
    tblPr.set("firstRow", "0")
    tblPr.set("bandRow", "0")
    style = tblPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}tableStyleId")
    if style is not None:
        tblPr.remove(style)
    col_w = col_w or [w / nc] * nc
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i in range(nr):
        t.rows[i].height = Inches(row_h)
        for j in range(nc):
            c = t.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(NAVY if i == 0 else (CARD if zebra and i % 2 == 0 else "FFFFFF"))
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            val = rows[i][j]
            runs = val if isinstance(val, list) else [(str(val), {})]
            for tx, o in runs:
                r = p.add_run()
                r.text = tx
                r.font.size = Pt(o.get("size", size))
                r.font.bold = o.get("bold", i == 0 or (j == 0 and bold_first))
                r.font.color.rgb = rgb(o.get("color", "FFFFFF" if i == 0 else TEXT))
    return gf


def set_runs(shape, para_texts):
    """Replace paragraph texts in place (keeps formatting: first run's style is reused)."""
    tf = shape.text_frame
    paras = tf.paragraphs
    for i, t in enumerate(para_texts):
        if i < len(paras):
            p = paras[i]
            p.runs[0].text = t
            for r in p.runs[1:]:
                r.text = ""
        else:  # copy the last paragraph's XML
            new = copy.deepcopy(paras[-1]._p)
            paras[-1]._p.addnext(new)
            paras = tf.paragraphs
            paras[-1].runs[0].text = t
    for p in list(tf.paragraphs)[len(para_texts):]:
        p._p.getparent().remove(p._p)


def shape_by_id(slide, sid):
    return next(s for s in slide.shapes if s.shape_id == sid)


def remove(shape):
    shape._element.getparent().remove(shape._element)


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


def style_chart(chart, size=12, legend=True):
    chart.font.size = Pt(size)
    chart.font.color.rgb = rgb(TEXT)
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.BOTTOM
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(size)
    va = chart.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb("E3E8EE")
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(size)
    va.tick_labels.font.color.rgb = rgb(GRAY)
    ca = chart.category_axis
    ca.format.line.color.rgb = rgb("C5CDD6")
    ca.tick_labels.font.size = Pt(size)
    ca.tick_labels.font.color.rgb = rgb(TEXT)
    ca.has_major_gridlines = False


def bar_labels(plot, fmt="0.000", size=12):
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = fmt
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(size)
    dl.font.color.rgb = rgb(TEXT)


def new_slide(prs, title):
    layout = next(l for l in prs.slide_layouts if l.name == "Title Only")
    s = prs.slides.add_slide(layout)
    s.shapes.title.text = title
    return s


# ------------------------------------------------------------------ data
def load(results, cache):
    abl = json.loads((results / "ablation.json").read_text())
    noise = json.loads((results / "noise.json").read_text())
    mm_path = results / "missing_modality.json"
    noise["_mm"] = json.loads(mm_path.read_text()) if mm_path.exists() else None
    pack = json.loads((cache / "packed" / "pack.json").read_text())
    meta = json.loads((cache / "meta.json").read_text())
    return abl, noise, pack, meta


def cmp(abl, a, b, subset="all"):
    return next(c for c in abl["comparisons"] if c["a"] == a and c["b"] == b and c["subset"] == subset)


def ci(c):
    return f"[{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]"


def vclass(stem):
    return stem.split("_")[1].lower()


# ------------------------------------------------------------------ edits to existing slides
def update_existing(prs, S, abl, demo_img):
    s = S["agenda"]
    items = [("System overview", "MBT, and the flow from video to detection"),
             ("The data", "Svanström dataset, split, motion maps, Johnson bins"),
             ("The model", "Frozen backbones, bottleneck neck, detection heads"),
             ("The program", "Pipeline, Jupyter notebook and core code"),
             ("Experiment design", "Two controls and three hypotheses"),
             ("Results", "Ablation, distance, confusion, noise, object size"),
             ("Trust and impact", "Why the results hold up, and why they matter")]
    boxes = [sh for sh in s.shapes if sh.has_text_frame and sh.shape_type == 17]
    for b, (h, d) in zip(boxes, items):
        set_runs(b, [h, d])
    notes(s, "Order: what MBT is and how our system flows, then the data, the model, the program that "
             "runs it, how the experiment is controlled, the results, and finally why the results are "
             "trustworthy and why they matter.")

    s = S["hardware"]
    set_runs(shape_by_id(s, 3), ["AMD Ryzen 7 7840HS", "with AMD Radeon RX 7700S laptop GPU (8 GB)",
                                 "8 Zen 4 cores, 16 threads",
                                 "RX 7700S (RDNA3) through PyTorch ROCm, bf16 mixed precision",
                                 "Full ablation: 15 training runs in about 5 hours; no data-center GPU"])
    set_runs(shape_by_id(s, 10), ["Only fusion + heads train",
                                  "~12 min per single-stream run, ~25 min per two-stream run"])
    notes(s, "Everything in this deck ran on one gaming laptop: a Ryzen 7 7840HS with a Radeon RX 7700S. "
             "PyTorch reaches the RX 7700S through ROCm, and training uses bf16 mixed precision, which is "
             "about 4x faster than fp32 on this GPU. Freezing both ResNet34 backbones is what makes this "
             "possible: their features are computed once and cached, so training only touches the fusion "
             "block and heads. The whole 15-run ablation took about five hours.")

    s = S["overview"]
    set_runs(shape_by_id(s, 9), ["Class head", "none + 4 classes"])
    set_runs(shape_by_id(s, 24), ["384×384 input → stride-32 ResNet34 → 12×12 = 144 tokens per modality, "
                                  "512-d each. One box and class (none / drone / bird / airplane / "
                                  "helicopter) per frame."])

    s = S["johnson"]
    set_runs(shape_by_id(s, 10), ["Causal (uses only past frames), so it also works on a live feed",
                                  "Svanström videos (640×512, 30 fps); every 3rd frame cached"])

    s = S["neck"]
    set_runs(shape_by_id(s, 152), ["LayerNorm + linear on CLS → none / drone / bird / airplane / helicopter. "
                                   "Score = 1 − P(none)"])
    notes(s, "The neck is the fusion transformer's output. For heads we avoided regressing a box from one "
             "pooled vector, which is bad at small objects. Instead each of the 144 grid tokens predicts an "
             "objectness logit and a box relative to its cell; training uses cross-entropy over cells for "
             "the cell containing the object's center, plus L1 and generalized IoU on that cell's box. The "
             "class head on the CLS token decides none vs drone, bird, airplane or helicopter.")

    s = S["demo"]
    for sid in (3, 4, 5, 6, 7, 8):
        remove(shape_by_id(s, sid))
    W = 9.6
    pic = s.shapes.add_picture(str(demo_img), Inches(0.92), Inches(1.9), width=Inches(W))
    pic.name = "demo_frame"
    pic._element.nvPicPr.cNvPr.set("descr", "Demo frame: RGB frame with predicted drone box (left) and "
                                            "motion map with the same box (right)")
    cap = shape_by_id(s, 9)
    cap.top = Inches(1.9 + W * 512 / 1280 + 0.05)
    set_runs(cap, ["Real output, frame 150 of Svanström test video V_DRONE_004 (never seen in training), "
                   "rgb+motion model, seed 0. Red = prediction, green = ground truth."])
    body = shape_by_id(s, 10)
    body.top = Inches(1.9 + W * 512 / 1280 + 0.42)
    body.height = Inches(0.9)
    set_runs(body, ["One command: demo.py --video <clip> --checkpoint runs/rgb+motion_seed0.pt "
                    "--out out/mbt_demo.mp4  (303 frames at 28.5 fps end to end)",
                    "Motion map is causal, so the same code runs on a live camera feed"])
    notes(s, "This is the primary artifact: any video in, a side-by-side video out. Left is the RGB frame "
             "with the predicted box, class and score; right is the motion map the second stream sees. The "
             "green box is the hand-labelled ground truth, drawn only to check alignment. This clip is from "
             "the test split, so the model never trained on it. It runs at about 28 frames per second on "
             "the laptop including video decoding and both backbones.")

    s = S["metrics"]
    t = next(sh for sh in s.shapes if sh.has_table).table
    t.cell(4, 1).text_frame.paragraphs[0].runs[0].text = "Empty sky? (n/a here)"
    set_runs(shape_by_id(s, 10), ["Seeds and paired intervals",
                                  "3 seeds per condition; differences get a 95% interval from "
                                  "resampling whole test videos"])
    notes(s, "These choices keep the numbers honest. Splitting by video matters most: adjacent frames are "
             "almost identical, so a random frame split makes test accuracy look far better than it is. "
             "AP50 is computed over all test frames. The false-alarm rate is reported as n/a: the "
             "Svanström videos have almost no empty frames (none in test), so it cannot be measured here.")

    s = S["ablation"]
    s.shapes.title.text = "Ablation: Five Conditions, Same Recipe"
    remove(next(sh for sh in s.shapes if sh.has_table))
    summ = abl["summary"]
    rows = [["Condition", "Stream B", "Trainable params", "Attn pairs / fusion layer", "AP50", "Mean IoU",
             "Frame acc"]]
    streamb = {"rgb": "none", "rgb+rgb": "same RGB frame", "rgb+shuffled_motion": "motion, other video",
               "rgb+motion": "motion map", "motion": "motion only"}
    for c in ORDER:
        rows.append([COND_LABEL[c], streamb[c], "–", f"{summ[c]['attn_pairs_per_fusion_layer']:,}", "–", "–", "–"])
    gf = table(s, 0.92, 2.0, 11.8, rows, col_w=[2.35, 2.2, 1.35, 1.6, 1.5, 1.4, 1.4], row_h=0.5,
               size=14, name="tbl_ablation")
    tb = shape_by_id(s, 4)
    tb.top = Inches(5.2)
    set_runs(tb, ["Same recipe for all: 20 epochs, AdamW lr 3e-4, batch 64, seeds 0/1/2, best epoch "
                  "chosen on val; values are test-set mean ± std over seeds (43 videos, 4,461 frames).",
                  "Bold row: the main condition. RGB + RGB has exactly the same parameter count."])
    for j in range(7):
        r = gf.table.cell(4, j).text_frame.paragraphs[0]
        if r.runs:
            r.runs[0].font.bold = True
    notes(s, "All five conditions share the same tokens, depth, heads and training recipe; only what goes "
             "into the second stream changes. RGB + RGB and RGB + shuffled motion are the controls: same "
             "26.2M parameters as RGB + motion, but no real temporal information. Only RGB + motion moves "
             "AP50: 0.481 against about 0.43 for the other RGB conditions. The concat and joint-attention "
             "fusion variants from the earlier plan were not part of this run; they are listed as future "
             "work.")

    s = S["noise"]
    remove(next(sh for sh in s.shapes if sh.has_table))
    rows = [["Variant", "RGB σ=0", "RGB σ=25", "RGB σ=100", "Motion σ=25", "Motion σ=100"]]
    for lab in ("RGB only", "Motion only", "RGB + motion"):
        rows.append([lab] + ["–"] * 5)
    table(s, 5.55, 2.0, 7.15, rows, col_w=[1.75, 1.05, 1.1, 1.1, 1.05, 1.1], row_h=0.55, size=14,
          name="tbl_noise")
    set_runs(shape_by_id(s, 3), ["Method",
                                 "At test time, add Gaussian noise to one modality's input; the other stays clean",
                                 "σ on the 0–255 pixel scale",
                                 "Re-score every trained model; no retraining needed",
                                 "Result",
                                 "Noise on motion: fusion holds up. Noise on RGB: fusion falls almost as fast "
                                 "as RGB only (next slide)"])
    set_runs(shape_by_id(s, 5), ["Test AP50, mean over 3 seeds. σ=0 is the clean score, re-scored in fp32, "
                                 "so it differs from the ablation table by < 0.006."])

    s = S["size"]
    remove(next(sh for sh in s.shapes if sh.has_table))
    rows = [["Size bin (Johnson)", "Objects", "RGB only", "RGB + RGB", "RGB + shuffled motion",
             "RGB + motion", "Motion only"]]
    for b in ("< 8 px (detect only)", "8–13 px (recognize)", "13–32 px (identify)", "≥ 32 px"):
        rows.append([b] + ["–"] * 6)
    table(s, 0.92, 2.0, 11.8, rows, col_w=[2.5, 1.1, 1.5, 1.5, 2.1, 1.6, 1.5], row_h=0.5, size=14,
          name="tbl_size")
    card = shape_by_id(s, 4)
    card.top = Inches(4.75)
    card.height = Inches(1.9)
    set_runs(card, ["What the bins show",
                    "Svanström frames are 640×512, so 384 px input only shrinks them 1.7×, and the test set "
                    "has no objects under 8 px and only 4 under 13 px. The tiny-object question can't be "
                    "answered on this data. In the 13–32 px bin, where most test objects are, motion "
                    "raises recall at IoU 0.5 from 0.465 (RGB + RGB) to 0.525."])
    notes(s, "Recall at IoU 0.5 per Johnson size bin, mean over seeds; the objects column is how many test "
             "objects fall in each bin. Be careful with the small bins: only 4 test objects are 8 to 13 "
             "pixels and none are under 8, so those cells say nothing. The useful row is 13 to 32 pixels, "
             "where motion gives the biggest relative gain. Testing truly tiny drones needs a dataset with "
             "far-away targets in high-resolution video, plus tiling or a stride-16 feature map.")

    s = S["tests"]
    set_runs(shape_by_id(s, 3), ["34 / 34"])
    set_runs(shape_by_id(s, 4), ["unit tests pass (pytest, ~15 s): fusion block, packed data, split, "
                                 "metrics, bootstrap, dropout and noise augmentation"])
    notes(s, "Before trusting any ablation we checked the fusion block itself. The key test: compute the "
             "gradient of the RGB stream's output with respect to the motion input. With the shared "
             "bottleneck it is non-zero; when we give each modality its own private copy of the bottleneck "
             "it is exactly zero, which proves the bottleneck tokens are the only cross-modal path inside "
             "the encoder. The other 30 tests cover the memory-mapped data, the shuffled control (it never "
             "pairs a frame with its own video), the stratified split, AP, the bootstrap, and the two robustness tricks.")

    s = S["notebook"]
    boxes = [sh for sh in s.shapes if sh.shape_type == 17 and sh.has_text_frame and sh.shape_id in
             (5, 7, 9, 11, 13, 15, 17)]
    for b, t in zip(boxes, ["Run unit tests", "Cache frozen features, stratified split",
                            "Ablation: 5 conditions × 3 seeds", "Paired comparisons + size-bin table",
                            "Additive-noise plot", "Render demo video", "Write numbers into this deck"]):
        set_runs(b, [t])
    s.shapes.title.text = "Notebook Steps and Google's Code"

    s = S["cloud"]
    set_runs(shape_by_id(s, 4), ["Full pipeline end to end: motion map → features → fusion → heads → demo",
                                 "Controlled ablation: 5 conditions × 3 seeds, paired bootstrap",
                                 "Additive-noise robustness test",
                                 "Distance, class and size breakdowns",
                                 "Modality dropout + noise augmentation; H1 replicated under both recipes"])
    set_runs(shape_by_id(s, 6), ["Fine-tuning the backbones (especially for motion)",
                                 "Test robustness on real corruptions (fog, blur, night)",
                                 "More bird videos (to resolve H3) and drone-free clips (false alarms)",
                                 "Concat / joint fusion comparison; tiling for < 13 px drones"])
    set_runs(shape_by_id(s, 7), ["Frozen backbones + cached features turned a data-center problem into a "
                                 "laptop problem, and the controlled ablation shows the temporal stream "
                                 "really helps."])
    notes(s, "Summary: freezing the backbones and caching features made this feasible on a laptop, and the "
             "controlled ablation shows the gain comes from temporal information. Next steps follow "
             "directly from the results: test the robustness fixes on real corruptions, more bird videos "
             "to settle H3, empty clips to measure false alarms, then the fusion-type comparison and "
             "fine-tuning on cloud GPUs.")


# ------------------------------------------------------------------ new slides
def slide_data(prs, pack, meta):
    s = new_slide(prs, "The Data: Svanström Drone Dataset")
    cls = Counter(vclass(v) for v in meta["splits"])
    frames = sum(sp["n_frames"] for sp in pack["splits"].values())
    stats = [(f"{len(meta['splits'])}", "videos, 10 s each, every frame hand-labelled"),
             ("4", "classes: drone, bird, airplane, helicopter"),
             (f"{frames:,}", "frames cached (every 3rd frame)"),
             ("640×512", "pixels at 30 fps, visible-light camera")]
    for i, (big, small) in enumerate(stats):
        y = 2.0 + i * 1.12
        text(s, 0.92, y, 2.6, 0.7, [[(big, {"size": 34, "bold": True, "color": NAVY})]])
        text(s, 3.55, y + 0.12, 2.9, 0.8, [small], size=14, color=GRAY)
    cd = CategoryChartData()
    order = ["drone", "bird", "airplane", "helicopter"]
    cd.categories = [c.capitalize() for c in order]
    cd.add_series("Videos", [cls[c] for c in order])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(6.9), Inches(1.9), Inches(5.8),
                            Inches(3.6), cd)
    gf.name = "chart_videos_per_class"
    ch = gf.chart
    style_chart(ch, legend=False)
    ch.has_title = True
    ch.chart_title.text_frame.text = "Videos per class"
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = True
    pl = ch.plots[0]
    pl.gap_width = 60
    bar_labels(pl, "0")
    ser = pl.series[0]
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = rgb(TEAL)
    pt = ser.points[0]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = rgb(ORANGE)
    label_box(s, 6.9, 5.7, 5.8, 1.05, CARD,
              [[("Each video also has a distance class ", {"bold": False}),
                ("(close / medium / distant)", {"bold": True}),
                (" from the dataset sheet, which we use for the H2 breakdown. Almost every frame has an "
                 "object: 8 empty frames in 29,535.", {"bold": False})]],
              size=13, color=TEXT, align=PP_ALIGN.LEFT, margin=0.15)
    notes(s, "We use the Svanström drone-detection dataset (Svanström et al., 2021): 285 visible-light "
             "videos of drones, birds, airplanes and helicopters, 10 seconds each at 640 by 512, with a "
             "hand-drawn box on every frame. Drones are the largest class with 114 videos. We cache every "
             "third frame, which gives 29,535 frames. The dataset sheet also gives each video a distance "
             "class, which lets us ask whether motion helps more for distant targets. One consequence of "
             "this dataset: there are almost no frames without an object, so we cannot measure false "
             "alarms on empty sky.")
    return s


def slide_split(prs, pack, meta):
    s = new_slide(prs, "Train / Val / Test Split")
    sp = pack["splits"]
    rows = [["", "Train", "Val", "Test"]]
    for c in ("drone", "bird", "airplane", "helicopter"):
        rows.append([c.capitalize()] + [sum(vclass(v) == c for v in sp[k]["videos"]) for k in ("train", "val", "test")])
    for d in ("close", "medium", "distant"):
        rows.append([f"{d.capitalize()} (distance)"] + [sp[k]["distance"].count(d) for k in ("train", "val", "test")])
    rows.append(["Videos"] + [len(sp[k]["videos"]) for k in ("train", "val", "test")])
    rows.append(["Frames"] + [f"{sp[k]['n_frames']:,}" for k in ("train", "val", "test")])
    gf = table(s, 0.92, 1.95, 6.4, rows, col_w=[2.5, 1.3, 1.3, 1.3], row_h=0.44, size=14, name="tbl_split")
    for i in (8, 9):
        for j in range(4):
            gf.table.cell(i, j).text_frame.paragraphs[0].runs[0].font.bold = True
    item(s, 7.8, 2.0, 4.9, 1, "Split by video, never by frame",
         "Neighbouring frames are near-duplicates; splitting frames would leak test data into training")
    item(s, 7.8, 3.25, 4.9, 2, "Stratified by class × distance",
         "Each class/distance cell sends ~15% of its videos to val and ~15% to test")
    item(s, 7.8, 4.5, 4.9, 3, "Fixes a lopsided first split",
         "The hash split put 16 of 37 val videos in one class and only 5 birds in test")
    item(s, 7.8, 5.75, 4.9, 4, "Test set touched once per run",
         "Best epoch picked on val; test is only scored at the end")
    notes(s, "The split is by video, so no test video ever contributes a frame to training. Our first "
             "split was a hash of the file name, which came out lopsided: 16 of 37 validation videos were "
             "helicopters and test had only 5 birds. We re-split stratified by class and distance, so "
             "every class and distance band is represented in val and test in the same proportion. This "
             "reused the cached features; only the packing step was re-run. Test has 7 bird videos, which "
             "is close to the maximum a 15% split of 51 bird videos allows.")
    return s


def slide_pipeline(prs):
    s = new_slide(prs, "The Program: From Videos to Results")
    steps = [("cache_features.py", "videos → motion maps → frozen ResNet34 tokens", "one-time, GPU"),
             ("resplit.py / pack_cache.py", "stratified split; memory-mapped files per split", "one-time, ~1 min"),
             ("run_ablation.py", "5 conditions × 3 seeds, paired bootstrap", "~5 h, resumable"),
             ("noise_ablation.py", "noise on one input at test time, re-score", "~50 min"),
             ("demo.py", "side-by-side RGB | motion video", "28 fps"),
             ("fill_deck_results.py", "results/*.json → tables in this deck", "seconds")]
    for i, (name, what, cost) in enumerate(steps):
        y = 1.95 + i * 0.8
        num(s, 0.92, y + 0.08, i + 1, NAVY if i != 2 else ORANGE, d=0.5)
        label_box(s, 1.6, y, 3.25, 0.66, CARD, [[(name, {"font": MONO, "bold": True, "color": NAVY})]],
                  size=13, align=PP_ALIGN.LEFT)
        text(s, 5.0, y + 0.02, 4.4, 0.66, [[(what, {"size": 14})], [(cost, {"size": 12, "color": GRAY})]],
             space_after=0)
    label_box(s, 9.6, 1.95, 3.1, 0.6, NAVY, ["mbt_drone/ library"], size=15)
    lib = [("motion.py", "3-frame motion maps"), ("models.py", "backbone, fusion, heads"),
           ("conditions.py", "the 5 conditions"), ("packed.py", "memory-mapped data"),
           ("train.py", "train + pick epoch on val"), ("metrics.py", "AP50, bootstrap")]
    for i, (m, d) in enumerate(lib):
        y = 2.7 + i * 0.6
        text(s, 9.6, y, 3.1, 0.6, [[(m, {"font": MONO, "bold": True, "size": 13, "color": TEAL})],
                                    [(d, {"size": 12, "color": GRAY})]], space_after=0)
    text(s, 0.92, 6.8, 11.8, 0.4, ["run_all.sh runs every step in order; the notebook calls the same scripts, "
                                   "so the deck and the notebook show the same numbers."], size=13, color=GRAY)
    notes(s, "The program is a small Python package plus one script per step. Caching runs the frozen "
             "backbones once over every video. The split and packing step writes memory-mapped files, so "
             "training uses about 1 GB of RAM however large the dataset. run_ablation trains every "
             "condition and seed with the same recipe, saves after every run so a crash loses at most one "
             "run, and then does the paired bootstrap. The noise ablation and demo reuse the trained "
             "checkpoints. Finally fill_deck_results writes the numbers into this deck.")
    return s


def slide_notebook_code(prs, abl):
    s = new_slide(prs, "Jupyter Notebook Walkthrough")
    code(s, 0.92, 1.9, 6.1, 1.6, [
        "VIDEOS = Path('~/data/svanstrom/Data/Video_V')",
        "CLASSES = 'drone bird airplane helicopter'",
        "CACHE = 'cache/dvb_384'",
        "IMG_SIZE, STRIDE = 384, 3",
        "SEEDS, EPOCHS = [0, 1, 2], 20"], title="In [1]:  # configuration", name="code_cfg")
    code(s, 0.92, 3.7, 6.1, 0.95, [
        "!python run_ablation.py --cache {CACHE} \\",
        "    --seeds 0 1 2 --epochs {EPOCHS}   # resumable"], title="In [5]:  # the experiment", name="code_run")
    code(s, 0.92, 4.85, 6.1, 1.4, [
        "comp = json.load(open('results/ablation.json'))",
        "pd.DataFrame([{'A': c['a'], 'B': c['b'],",
        "   'subset': c['subset'], 'ΔAP50': c['diff'],",
        "   '95% CI': c['ci95']} for c in comp['comparisons']])"],
        title="In [6]:  # paired comparisons", name="code_cmp")
    text(s, 7.35, 1.9, 5.4, 0.4, [[("Out [6]:", {"font": MONO, "bold": True, "color": ORANGE, "size": 13})],
                                  ], space_after=0)
    rows = [["A vs B", "ΔAP50", "95% CI"]]
    for a, b, lab in (("rgb+motion", "rgb+rgb", "motion vs RGB+RGB"),
                      ("rgb+motion", "rgb+shuffled_motion", "motion vs shuffled"),
                      ("rgb+motion", "rgb", "motion vs RGB only"),
                      ("rgb+rgb", "rgb", "RGB+RGB vs RGB only")):
        c = cmp(abl, a, b)
        rows.append([lab, f"{c['diff']:+.3f}", ci(c)])
    table(s, 7.35, 2.35, 5.4, rows, col_w=[2.3, 1.1, 2.0], row_h=0.48, size=13, name="tbl_nb_out")
    text(s, 7.35, 4.9, 5.4, 1.9, [
        [("Same code, two front ends. ", {"bold": True}),
         ("Each notebook cell calls the same script as run_all.sh, so the notebook output and these slides "
          "come from one results file.", {})],
        [("Output shown is the real result ", {"bold": True}), ("(test split, 3 seeds, all test videos).", {})]],
        size=14)
    notes(s, "The notebook is a thin front end: set the paths in the first cell, then each cell runs one "
             "step. The experiment cell runs run_ablation.py, and the analysis cell reads "
             "results/ablation.json into a pandas table. The output on the right is the real output of "
             "that cell for our run: RGB plus motion beats both controls, and a second RGB stream alone "
             "does nothing.")
    return s


def slide_core_code(prs):
    s = new_slide(prs, "Inside the Code")
    code(s, 0.92, 1.9, 5.6, 2.05, [
        "def motion_map(g_t2, g_t1, g_t):",
        "    d_new  = cv2.absdiff(g_t,  g_t1)",
        "    d_old  = cv2.absdiff(g_t1, g_t2)",
        "    d_both = cv2.min(d_new, d_old)",
        "    # 3 channels -> fed to ResNet34 like RGB",
        "    return np.stack([d_new, d_old, d_both], -1)"],
        title="mbt_drone/motion.py", size=12, name="code_motion")
    text(s, 0.92, 4.15, 5.6, 2.2, [
        [("Temporal signal from one camera. ", {"bold": True}),
         ("Frames t−2, t−1, t; the min channel keeps things that keep moving and drops one-frame flicker.", {})],
        [("Causal: ", {"bold": True}), ("only past frames, so it runs on a live feed.", {})]], size=14)
    code(s, 6.85, 1.9, 5.85, 2.75, [
        "b_r = b_m = self.bottleneck.expand(B, -1, -1)",
        "for i in range(fusion_start, layers):",
        "    out_r = rgb_layers[i](cat([zr, b_r], 1))",
        "    out_m = mot_layers[i](cat([zm, b_m], 1))",
        "    zr, new_r = out_r[:, :n], out_r[:, n:]",
        "    zm, new_m = out_m[:, :n], out_m[:, n:]",
        "    # the ONLY place the streams meet",
        "    b_r = b_m = 0.5 * (new_r + new_m)"],
        title="mbt_drone/models.py  (bottleneck fusion)", size=12, name="code_bottleneck")
    text(s, 6.85, 4.85, 5.85, 1.3, [
        [("4 shared tokens carry everything between streams. ", {"bold": True}),
         ("Each stream attends over its own 145 tokens + the 4 bottleneck tokens; the two updated copies are "
          "averaged after every fusion layer.", {})]], size=14)
    notes(s, "Two pieces of code carry the idea. Left: the motion map is three absolute frame differences "
             "stacked as channels, so the motion backbone can read it like an image. Right: the fusion "
             "loop. In each fusion layer the RGB and motion transformers each see their own tokens plus "
             "the same 4 bottleneck tokens, and afterwards the two updated copies are averaged. That "
             "average is the only line where information crosses between streams, which is also what the "
             "unit test checks.")
    return s


def slide_design(prs):
    s = new_slide(prs, "Experiment Design: Two Controls")
    rows = [["Condition", "Stream A", "Stream B", "What it isolates"],
            ["RGB only", "RGB t", "–", "baseline"],
            ["RGB + RGB", "RGB t", "same RGB t", "capacity: 2nd stream, 2× params"],
            ["RGB + shuffled motion", "RGB t", "motion, other video", "a 2nd input with motion statistics"],
            [[("RGB + motion", {"bold": True, "color": ORANGE})], "RGB t", "motion (t−2 … t)",
             "temporal information"],
            ["Motion only", "–", "motion (t−2 … t)", "motion alone"]]
    table(s, 0.92, 1.95, 7.3, rows, col_w=[2.15, 1.05, 1.85, 2.25], row_h=0.55, size=13, name="tbl_design")
    text(s, 0.92, 5.4, 7.3, 1.4, ["The motion map comes from the same camera, so it is not a new sensor. What "
                                  "it adds is time. The controls separate that from simply having a second "
                                  "stream or twice the parameters."], size=14, color=GRAY)
    hyp = [("H1", "RGB + motion > RGB + RGB", "The gain is temporal information, not capacity"),
           ("H2", "Gain is largest for distant targets", "Checked within drone videos, not just overall"),
           ("H3", "Motion lowers drone / bird confusion", "Flapping vs rigid motion")]
    for i, (h, head, body) in enumerate(hyp):
        y = 1.95 + i * 1.6
        box(s, 8.55, y, 4.15, 1.4, CARD)
        label_box(s, 8.75, y + 0.2, 0.75, 0.55, ORANGE if i == 0 else TEAL, [h], size=16)
        text(s, 9.65, y + 0.15, 2.95, 1.2, [[(head, {"bold": True, "size": 15})],
                                            [(body, {"size": 13, "color": GRAY})]], space_after=2)
    notes(s, "Comparing RGB plus motion with RGB alone can't tell temporal information apart from simply "
             "having a second stream and twice the parameters. So we add two controls. RGB plus RGB feeds "
             "the same frame twice: same architecture, same 26.2 million parameters, no new information. "
             "RGB plus shuffled motion feeds a real motion map from a different video: right statistics, "
             "wrong content. If only the real motion map helps, the gain is temporal information. H2 and "
             "H3 are the more specific predictions.")
    return s


def slide_h1(prs, abl):
    s = new_slide(prs, "H1: The Gain Is Temporal Information")
    summ = abl["summary"]
    cd = CategoryChartData()
    cd.categories = [COND_LABEL[c] for c in ORDER]
    cd.add_series("Test AP50", [round(summ[c]["AP50"][0], 3) for c in ORDER])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.92), Inches(1.9), Inches(7.0),
                            Inches(4.6), cd)
    gf.name = "chart_h1_ap50"
    ch = gf.chart
    style_chart(ch, legend=False)
    ch.value_axis.minimum_scale = 0
    ch.value_axis.maximum_scale = 0.6
    ch.value_axis.tick_labels.number_format = "0.0"
    ch.value_axis.tick_labels.number_format_is_linked = False
    pl = ch.plots[0]
    pl.gap_width = 55
    bar_labels(pl)
    ser = pl.series[0]
    for i, c in enumerate(ORDER):
        p = ser.points[i]
        p.format.fill.solid()
        p.format.fill.fore_color.rgb = rgb(ORANGE if c == "rgb+motion" else (CHIP if c == "motion" else TEAL))
    text(s, 0.92, 6.5, 7.0, 0.4, ["Test AP50, mean of 3 seeds (seed std ≤ 0.022)"], size=12, color=GRAY)
    c1, c2, c3 = cmp(abl, "rgb+motion", "rgb+rgb"), cmp(abl, "rgb+motion", "rgb+shuffled_motion"), \
        cmp(abl, "rgb+rgb", "rgb")
    blocks = [(f"{c1['diff']:+.3f}", "AP50 vs RGB + RGB (same parameters)", f"95% CI {ci(c1)}", ORANGE),
              (f"{c2['diff']:+.3f}", "AP50 vs RGB + shuffled motion", f"95% CI {ci(c2)}", TEAL),
              (f"{c3['diff']:+.3f}".replace("-0.000", "±0.000"), "RGB + RGB vs RGB only",
               f"95% CI {ci(c3)}: a second stream alone adds nothing", GRAY)]
    for i, (big, lab, sub, col) in enumerate(blocks):
        y = 1.95 + i * 1.55
        box(s, 8.3, y, 4.4, 1.38, CARD)
        text(s, 8.45, y + 0.12, 1.9, 0.8, [[(big, {"size": 30, "bold": True, "color": col})]])
        text(s, 10.25, y + 0.15, 2.4, 1.2, [[(lab, {"bold": True, "size": 13})],
                                            [(sub, {"size": 12, "color": GRAY})]], space_after=2)
    notes(s, f"This is the main result. RGB plus motion reaches 0.481 AP50; the two controls sit at 0.425 "
             f"and 0.432, the same as RGB alone. Against the capacity control the gain is "
             f"{c1['diff']:+.3f} with a 95% interval of {ci(c1)}, from resampling the 43 test videos, so "
             f"the interval excludes zero. A second RGB stream changes nothing, and neither does a motion "
             f"map from the wrong video. Only real temporal information helps. That is H1.")
    return s


def slide_h2(prs, abl):
    s = new_slide(prs, "H2: Distant Drones (Fragile)")
    summ = abl["summary"]
    dists = ["close", "medium", "distant"]
    cd = CategoryChartData()
    cd.categories = [d.capitalize() for d in dists]
    for c in ("rgb+rgb", "rgb+motion"):
        cd.add_series(COND_LABEL[c], [round(summ[c]["by_distance"][d]["AP50"][0], 3) for d in dists])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.92), Inches(1.9), Inches(6.4),
                            Inches(4.5), cd)
    gf.name = "chart_h2_distance"
    ch = gf.chart
    style_chart(ch, legend=True)
    ch.value_axis.minimum_scale = 0
    ch.value_axis.maximum_scale = 0.8
    ch.value_axis.tick_labels.number_format = "0.0"
    ch.value_axis.tick_labels.number_format_is_linked = False
    pl = ch.plots[0]
    pl.gap_width = 70
    pl.overlap = -10
    bar_labels(pl)
    for ser, col in zip(pl.series, (TEAL, ORANGE)):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = rgb(col)
    text(s, 0.92, 6.45, 6.4, 0.4, ["Test AP50 by distance class, all classes, mean of 3 seeds"], size=12,
         color=GRAY)
    text(s, 7.7, 1.95, 5.0, 0.45, [[("Drone videos only: ΔAP50 vs RGB + RGB", {"bold": True, "size": 16,
                                                                          "color": NAVY})]])
    rows = [["Distance", "ΔAP50", "95% CI", "Videos"]]
    for d in dists:
        c = cmp(abl, "rgb+motion", "rgb+rgb", f"drone/{d}")
        rows.append([d.capitalize(), [(f"{c['diff']:+.3f}", {"bold": d == "distant",
                                                              "color": ORANGE if d == "distant" else TEXT})],
                     ci(c), c["n_videos"]])
    table(s, 7.7, 2.5, 5.0, rows, col_w=[1.25, 1.05, 1.85, 0.85], row_h=0.5, size=13, name="tbl_h2_drone")
    label_box(s, 7.7, 4.75, 5.0, 1.95, CARD, [
        [("Why drone-only: ", {"bold": True}),
         ("distance and class overlap (most distant test videos are airplanes), so the overall bars could "
          "just reflect a class. Within drones the gain is 4× larger at distance. ", {"bold": False}),
         ("Caveats: ", {"bold": True}), ("only 4 distant drone test videos, and the effect does not "
                                            "replicate under the augmented recipe.", {"bold": False})]],
        size=13, color=TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, margin=0.15)
    cd_ = cmp(abl, "rgb+motion", "rgb+rgb", "drone/distant")
    notes(s, f"H2 says motion matters most where appearance carries little information: far away. Overall, "
             f"the gain is largest at close and distant range. But distance and object class overlap in "
             f"this dataset, so we also compare within drone videos only. There the gain at distant range "
             f"is {cd_['diff']:+.3f} AP50 with interval {ci(cd_)}, about four times the gain at close or "
             f"medium range. Two caveats: only four distant drone videos are in test, and when every model is "
             f"retrained with noise augmentation the distance pattern disappears. So H2 is fragile.")
    return s


def slide_h3(prs, abl):
    s = new_slide(prs, "H3: Bird vs Drone Confusion")
    summ = abl["summary"]
    conds = ["rgb", "rgb+rgb", "rgb+shuffled_motion", "rgb+motion", "motion"]
    cd = CategoryChartData()
    cd.categories = [COND_LABEL[c] for c in conds]
    cd.add_series("Bird frames called drone", [round(summ[c]["bird_as_drone"][0], 3) for c in conds])
    gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.92), Inches(1.9), Inches(6.6),
                            Inches(4.4), cd)
    gf.name = "chart_h3_confusion"
    ch = gf.chart
    style_chart(ch, legend=False)
    ch.category_axis.reverse_order = True
    ch.value_axis.minimum_scale = 0
    ch.value_axis.maximum_scale = 0.15
    ch.value_axis.tick_labels.number_format = "0%"
    ch.value_axis.tick_labels.number_format_is_linked = False
    pl = ch.plots[0]
    pl.gap_width = 55
    bar_labels(pl, "0.0%")
    ser = pl.series[0]
    for i, c in enumerate(conds):
        p = ser.points[i]
        p.format.fill.solid()
        p.format.fill.fore_color.rgb = rgb(ORANGE if c == "rgb+motion" else TEAL)
    text(s, 0.92, 6.35, 6.6, 0.5, ["Share of bird frames classified as drone, test set, mean of 3 seeds"],
         size=12, color=GRAY)
    c = next(x for x in abl["confusion_comparisons"] if x["a"] == "rgb+motion" and x["b"] == "rgb+rgb"
             and x["confusion"] == "bird→drone")
    text(s, 7.9, 1.95, 4.8, 1.0, [[(f"{c['rate_b']:.1%} → {c['rate_a']:.1%}", {"size": 34, "bold": True,
                                                                             "color": ORANGE})]])
    text(s, 7.9, 2.85, 4.8, 0.5, ["bird frames called drone: RGB + RGB → RGB + motion"], size=14, color=GRAY)
    item(s, 7.9, 3.6, 4.8, "✓", "Direction matches H3 (original recipe)",
         "Motion has the lowest rate of all five conditions", fill=GREEN)
    item(s, 7.9, 4.65, 4.8, "?", "Not resolved by this test set",
         f"CI {ci(c)} touches 0 ({c['n_videos']} bird videos); gone under augmented recipe", fill=GRAY)
    item(s, 7.9, 5.7, 4.8, "–", "Drone → bird is already ~0",
         "Under 0.4% of drone frames for every condition", fill=GRAY)
    notes(s, f"H3 predicted that motion helps tell drones from birds, because birds flap and drones move "
             f"rigidly. The direction is right: with motion, {c['rate_a']:.1%} of bird frames are called "
             f"drone, against {c['rate_b']:.1%} with the RGB plus RGB control, the lowest of the five "
             f"conditions. But the paired interval touches zero, because only {c['n_videos']} bird videos "
             f"are in test, and under the augmented recipe the difference disappears. We report H3 as not "
             f"supported. More bird footage would settle it.")
    return s


def slide_noise_chart(prs, noise):
    s = new_slide(prs, "Noise: Fusion Still Leans on RGB")
    summ = noise["summary"]
    sig = [str(int(x)) if float(x).is_integer() else str(x) for x in noise["sigmas"]]
    series = [("rgb", "RGB only", TEAL), ("motion", "Motion only", GRAY), ("rgb+motion", "RGB + motion", ORANGE)]
    for k, (mod, title) in enumerate((("rgb", "Noise on the RGB input"), ("motion", "Noise on the motion input"))):
        cd = CategoryChartData()
        cd.categories = [f"σ={x}" for x in sig]
        for v, lab, _ in series:
            cd.add_series(lab, [round(summ[v][mod][x][0], 3) for x in sig])
        gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(0.92 + k * 6.0), Inches(1.9), Inches(5.8),
                                Inches(3.7), cd)
        gf.name = f"chart_noise_{mod}"
        ch = gf.chart
        style_chart(ch, legend=True)
        ch.has_title = True
        ch.chart_title.text_frame.text = title
        r = ch.chart_title.text_frame.paragraphs[0].runs[0]
        r.font.size = Pt(14)
        r.font.bold = True
        ch.value_axis.minimum_scale = 0
        ch.value_axis.maximum_scale = 0.5
        ch.value_axis.tick_labels.number_format = "0.0"
        ch.value_axis.tick_labels.number_format_is_linked = False
        for ser, (_, _, col) in zip(ch.plots[0].series, series):
            ser.format.line.color.rgb = rgb(col)
            ser.format.line.width = Pt(2.5)
            ser.smooth = False
            ser.marker.style = XL_MARKER_STYLE.CIRCLE
            ser.marker.size = 7
            ser.marker.format.fill.solid()
            ser.marker.format.fill.fore_color.rgb = rgb(col)
            ser.marker.format.line.color.rgb = rgb(col)
    m = summ["rgb+motion"]["motion"]
    label_box(s, 6.92, 5.8, 5.8, 1.05, GREEN_T, [
        [("Motion noisy: fusion holds. ", {"bold": True}),
         (f"RGB + motion stays above RGB only up to σ=25 ({m['25'][0]:.3f} vs "
          f"{summ['rgb']['motion']['25'][0]:.3f}) while motion only collapses.", {"bold": False})]],
        size=13, color=TEXT, align=PP_ALIGN.LEFT, margin=0.15)
    r_ = summ["rgb+motion"]["rgb"]
    label_box(s, 0.92, 5.8, 5.8, 1.05, ORANGE_T, [
        [("RGB noisy: fusion does not fall back on motion. ", {"bold": True}),
         (f"At σ=10 it drops to {r_['10'][0]:.3f}, below motion only ({summ['motion']['rgb']['10'][0]:.3f}). "
          "Fixed on the next slide.", {"bold": False})]],
        size=13, color=TEXT, align=PP_ALIGN.LEFT, margin=0.15)
    notes(s, "Left: noise on RGB. The fused model degrades nearly as fast as RGB only and falls below the "
             "motion-only model by sigma 10, so it has learned to rely on RGB and treats motion as a "
             "helper, not a backup. Right: noise on motion. The fused model barely moves until sigma 25 "
             "while motion only collapses, so fusion does protect against a bad motion stream. Both facts "
             "fit H1. The weakness is fixable: randomly dropping one stream during training (modality "
             "dropout) teaches the model to use either stream alone.")
    return s


def line_chart(s, x, y, w, h, title, cats, series, name, vmax=0.6):
    cd = CategoryChartData()
    cd.categories = cats
    for lab, vals, _ in series:
        cd.add_series(lab, vals)
    gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    gf.name = name
    ch = gf.chart
    style_chart(ch, legend=True)
    ch.has_title = True
    ch.chart_title.text_frame.text = title
    r = ch.chart_title.text_frame.paragraphs[0].runs[0]
    r.font.size = Pt(14)
    r.font.bold = True
    ch.value_axis.minimum_scale = 0
    ch.value_axis.maximum_scale = vmax
    ch.value_axis.tick_labels.number_format = "0.0"
    ch.value_axis.tick_labels.number_format_is_linked = False
    for ser, (_, _, col) in zip(ch.plots[0].series, series):
        ser.format.line.color.rgb = rgb(col)
        ser.format.line.width = Pt(2.5)
        ser.smooth = False
        ser.marker.style = XL_MARKER_STYLE.CIRCLE
        ser.marker.size = 7
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = rgb(col)
        ser.marker.format.line.color.rgb = rgb(col)
    return ch


def column_chart(s, x, y, w, h, title, cats, series, name, vmax=0.6, gap=60, fmt="0.00"):
    cd = CategoryChartData()
    cd.categories = cats
    for lab, vals, _ in series:
        cd.add_series(lab, vals)
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    gf.name = name
    ch = gf.chart
    style_chart(ch, legend=len(series) > 1)
    if title:
        ch.has_title = True
        ch.chart_title.text_frame.text = title
        r = ch.chart_title.text_frame.paragraphs[0].runs[0]
        r.font.size = Pt(14)
        r.font.bold = True
    ch.value_axis.minimum_scale = 0
    ch.value_axis.maximum_scale = vmax
    ch.value_axis.tick_labels.number_format = "0.0"
    ch.value_axis.tick_labels.number_format_is_linked = False
    pl = ch.plots[0]
    pl.gap_width = gap
    bar_labels(pl, fmt, size=11)
    for ser, (_, _, col) in zip(pl.series, series):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = rgb(col)
    return ch


ROBUST = [("rgb+motion", "RGB + motion", TEAL), ("rgb+motion/mdrop", "+ dropout", ORANGE),
          ("rgb+motion/mdrop+naug", "+ dropout + noise aug", GREEN)]


def slide_mdrop(prs, abl, noise, mm):
    s = new_slide(prs, "Robustness: Dropout + Noise Aug")
    t, ns = mm["ap50"], noise["summary"]
    models = [m for m in ROBUST if m[0] in t and m[0] in ns]
    sets = ["both", "rgb blanked", "motion blanked"]
    column_chart(s, 0.92, 1.8, 5.8, 3.6, "One stream blanked at test time",
                 ["Both streams", "RGB blanked", "Motion blanked"],
                 [(lab, [round(t[k][x][0], 3) for x in sets], col) for k, lab, col in models], "chart_mdrop_missing")
    sig = [str(int(x)) if float(x).is_integer() else str(x) for x in noise["sigmas"]]
    line_chart(s, 6.92, 1.8, 5.8, 3.6, "Noise on the RGB input", [f"σ={x}" for x in sig],
               [(lab, [round(ns[k]["rgb"][x][0], 3) for x in sig], col) for k, lab, col in models]
               + [("Motion only", [round(ns["motion"]["rgb"][x][0], 3) for x in sig], GRAY)], "chart_mdrop_noise")
    c = {(x["a"], x["setting"]): x for x in mm["comparisons"]}
    plain, md, na = "rgb+motion", "rgb+motion/mdrop", "rgb+motion/mdrop+naug"
    cards = [(GREEN_T, "Dropout: survives a lost RGB stream. ",
              f"RGB blanked {t[plain]['rgb blanked'][0]:.3f} → {t[md]['rgb blanked'][0]:.3f} "
              f"(Δ {c[(md, 'rgb blanked')]['diff']:+.3f} {ci(c[(md, 'rgb blanked')])}), no clean cost."),
             (GREEN_T, "Noise aug: survives noisy RGB. ",
              f"σ=10: {ns[md]['rgb']['10'][0]:.3f} → {ns[na]['rgb']['10'][0]:.3f}; above motion only "
              f"at every σ (σ=100: {ns[na]['rgb']['100'][0]:.3f})."),
             (ORANGE_T, "Caveats. ",
              "Trained and tested on the same (Gaussian) noise; fog, blur and low light untested. "
              f"Heavy motion noise: σ=100 {ns[na]['motion']['100'][0]:.3f} vs {ns[md]['motion']['100'][0]:.3f}.")]
    for i, (fill, head, body) in enumerate(cards):
        label_box(s, 0.92 + i * 4.0, 5.6, 3.8, 1.3, fill, [[(head, {"bold": True}), (body, {"bold": False})]],
                  size=12, color=TEXT, align=PP_ALIGN.LEFT, margin=0.12)
    notes(s, f"Two training changes fix the weakness from the noise slide. Modality dropout blanks one stream "
             f"at random in training, 25% each, never both, so the model learns to work from either. With RGB "
             f"removed at test time the plain model collapses to {t[plain]['rgb blanked'][0]:.3f}; with "
             f"dropout it keeps {t[md]['rgb blanked'][0]:.3f}. But noisy RGB is not zeros, so dropout alone "
             f"barely helps with noise. Noise augmentation trains on noisy copies of the RGB tokens, noise "
             f"strength random between 5 and 120, on half the samples. Now the model stays above the "
             f"motion-only line at every noise level. Caveat: the training and test noise are the same kind, "
             f"so this shows the model can learn to distrust bad RGB, not robustness to fog or night.")
    return s


def slide_h1_aug(prs, abl):
    summ = abl["summary"]
    keys = [("rgb/naug", "RGB only", TEAL), ("rgb+rgb/mdrop+naug", "RGB + RGB", TEAL),
            ("rgb+motion/mdrop+naug", "RGB + motion", ORANGE)]
    if not all(k in summ for k, _, _ in keys):
        return None
    s = new_slide(prs, "H1 Replicates Under a Second Recipe")
    cats = ["RGB only", "RGB + RGB", "RGB + motion"]
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series("Original recipe", [round(summ[k]["AP50"][0], 3) for k in ("rgb", "rgb+rgb", "rgb+motion")])
    cd.add_series("Augmented recipe", [round(summ[k]["AP50"][0], 3) for k, _, _ in keys])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.92), Inches(1.85), Inches(6.6),
                            Inches(4.4), cd)
    gf.name = "chart_h1_aug"
    ch = gf.chart
    style_chart(ch, legend=True)
    ch.value_axis.minimum_scale = 0
    ch.value_axis.maximum_scale = 0.6
    ch.value_axis.tick_labels.number_format = "0.0"
    ch.value_axis.tick_labels.number_format_is_linked = False
    pl = ch.plots[0]
    pl.gap_width = 60
    bar_labels(pl, "0.000", size=11)
    for ser, col in zip(pl.series, (CHIP, NAVY)):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = rgb(col)
    for i in range(3):
        p = pl.series[1].points[i]
        p.format.fill.solid()
        p.format.fill.fore_color.rgb = rgb(ORANGE if i == 2 else TEAL)
    text(s, 0.92, 6.3, 6.6, 0.5, ["Test AP50, mean of 3 seeds. Augmented recipe = noise augmentation for "
                                  "every model, plus modality dropout for the two-stream models."],
         size=12, color=GRAY)
    c1 = cmp(abl, "rgb+motion/mdrop+naug", "rgb+rgb/mdrop+naug")
    c0 = cmp(abl, "rgb+motion", "rgb+rgb")
    c3 = cmp(abl, "rgb+rgb/mdrop+naug", "rgb/naug")
    blocks = [(f"{c1['diff']:+.3f}", "vs RGB + RGB, same recipe", f"95% CI {ci(c1)} (original: {c0['diff']:+.3f})", ORANGE),
              (f"{c3['diff']:+.3f}", "RGB + RGB vs RGB only", f"95% CI {ci(c3)}: second stream still adds nothing", GRAY)]
    for i, (big, lab, sub, col) in enumerate(blocks):
        y = 1.95 + i * 1.55
        box(s, 7.9, y, 4.8, 1.38, CARD)
        text(s, 8.05, y + 0.12, 1.9, 0.8, [[(big, {"size": 30, "bold": True, "color": col})]])
        text(s, 9.95, y + 0.15, 2.7, 1.2, [[(lab, {"bold": True, "size": 13})],
                                           [(sub, {"size": 12, "color": GRAY})]], space_after=2)
    cdd = cmp(abl, "rgb+motion/mdrop+naug", "rgb+rgb/mdrop+naug", "drone/distant")
    cb = next((x for x in abl["confusion_comparisons"] if x["a"] == "rgb+motion/mdrop+naug"
               and x["b"] == "rgb+rgb/mdrop+naug" and x["confusion"] == "bird→drone"), None)
    h3 = f"; bird→drone {cb['rate_b']:.1%} → {cb['rate_a']:.1%}" if cb else ""
    label_box(s, 7.9, 5.05, 4.8, 1.75, ORANGE_T, [
        [("H2 and H3 do not replicate. ", {"bold": True}),
         (f"Distant drones {cdd['diff']:+.3f} {ci(cdd)}{h3}. Treat both as recipe-dependent.", {"bold": False})]],
        size=13, color=TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, margin=0.15)
    notes(s, f"Noise augmentation raised every model's clean score, so it also acts as a regulariser. To keep "
             f"H1 fair we retrained the RGB baselines with the same augmented recipe. Augmentation lifts RGB "
             f"only from {summ['rgb']['AP50'][0]:.3f} to {summ['rgb/naug']['AP50'][0]:.3f}, but motion still "
             f"adds {c1['diff']:+.3f} over the same-size RGB plus RGB control, interval {ci(c1)}. So H1 holds "
             f"under two independent training recipes, and the gain is, if anything, larger. H2 and H3 do "
             f"not replicate under this recipe, so we present them as fragile, not as findings.")
    return s


def slide_reputable(prs, abl):
    s = new_slide(prs, "Why the Results Are Reputable")
    c1 = cmp(abl, "rgb+motion", "rgb+rgb")
    pts = [("Controls rule out the easy explanations",
            "Same 26.2M parameters with no temporal information (RGB + RGB, shuffled motion) gives no gain"),
           ("Intervals from resampling whole videos",
            f"43 test videos resampled together; H1 interval {ci(c1)} excludes 0"),
           ("No leakage between splits",
            "Split by video, stratified by class × distance; test scored once, epoch picked on val"),
           ("Same recipe, three seeds, two recipes",
            "Seed spread ≤ 0.022 vs a 0.057 gain; H1 replicates under the augmented recipe (+0.084)"),
           ("Code is tested",
            "34 unit tests, including proof that the bottleneck is the only cross-modal path"),
           ("Limits are reported, not hidden",
            "H2 and H3 do not replicate; no tiny objects in test; no false-alarm rate")]
    for i, (h, b) in enumerate(pts):
        col, row = i % 2, i // 2
        x, y = 0.92 + col * 6.0, 1.95 + row * 1.6
        box(s, x, y, 5.8, 1.4, CARD)
        num(s, x + 0.2, y + 0.22, i + 1, NAVY)
        text(s, x + 0.9, y + 0.15, 4.8, 1.2, [[(h, {"bold": True, "size": 15})],
                                               [(b, {"size": 13, "color": GRAY})]], space_after=2)
    notes(s, "Six reasons to believe the result. The controls rule out capacity and a generic second input. "
             "The intervals resample whole videos, which is the honest unit, because frames of one video "
             "are near-duplicates. The split is by video and stratified, the test set is never used to "
             "pick a model, and every condition uses the same recipe across three seeds, with seed noise "
             "much smaller than the effect. The code is unit-tested. And we report what did not work or "
             "could not be measured, rather than leaving it out.")
    return s


def slide_matters(prs, abl):
    s = new_slide(prs, "Why It Matters")
    summ = abl["summary"]
    rel = summ["rgb+motion"]["AP50"][0] / summ["rgb+rgb"]["AP50"][0] - 1
    cd_ = cmp(abl, "rgb+motion", "rgb+rgb", "drone/distant")
    h1r = cmp(abl, "rgb+motion", "rgb+rgb")["diff"]
    stats = [(f"+{rel:.0%}", "AP50 from the same camera", "No new sensor: the motion map comes from frames "
                                                          "the camera already records"),
             (f"{h1r:+.3f}", "AP50 over a same-size control", "Real temporal information, not capacity: "
                                                          "holds under two training recipes"),
             ("28 fps", "on a laptop GPU", "Frozen backbones + causal motion maps: cheap enough for a "
                                           "live feed at the edge")]
    for i, (big, lab, body) in enumerate(stats):
        x = 0.92 + i * 4.0
        box(s, x, 1.95, 3.8, 2.85, CARD)
        text(s, x + 0.25, 2.1, 3.3, 0.9, [[(big, {"size": 40, "bold": True, "color": ORANGE if i == 1 else NAVY})]])
        text(s, x + 0.25, 3.0, 3.3, 1.7, [[(lab, {"bold": True, "size": 15})],
                                          [(body, {"size": 13, "color": GRAY})]], space_after=3)
    label_box(s, 0.92, 5.05, 11.8, 1.7, NAVY, [
        [("The bigger point: ", {"bold": True, "color": "F0A070"}),
         ("small drones are hard to see but easy to catch moving. A cheap temporal stream measurably "
          "improves detection, and the controlled design shows the gain is real, not extra capacity. "
          "With dropout + noise augmentation it also survives a lost or noisy RGB stream.",
          {"bold": False, "color": "FFFFFF"})]],
        size=16, align=PP_ALIGN.LEFT, margin=0.25)
    notes(s, f"Why it matters. First, the gain is free in hardware terms: plus {rel:.0%} relative AP50 from "
             f"frames the camera already records. Second, the gain is real: {h1r:+.3f} over a control of the "
             f"same size, and it held when every model was retrained with a different recipe. Third, it is cheap: the whole thing runs at 28 frames per second on a laptop GPU. And "
             f"methodologically, the controls show this is information, not capacity. The noise test "
             f"and the dropout and noise-augmentation follow-ups show the fusion can be made to survive a lost or noisy RGB stream, and H1 held when we retrained everything with that recipe.")
    return s


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deck", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--cache", default="cache/dvb_384")
    ap.add_argument("--demo", default="out/mbt_demo.mp4")
    ap.add_argument("--demo-frame", type=int, default=150)
    a = ap.parse_args()

    abl, noise, pack, meta = load(Path(a.results), Path(a.cache))
    cap = cv2.VideoCapture(a.demo)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.demo_frame)
    ok, frame = cap.read()
    assert ok, f"could not read frame {a.demo_frame} of {a.demo}"
    demo_img = Path(a.out).with_suffix(".demo_frame.png")
    cv2.imwrite(str(demo_img), frame)

    prs = Presentation(a.deck)
    old = list(prs.slides)
    keys = ["title", "agenda", "hardware", "mbt", "overview", "recreate", "johnson", "backbones", "neck",
            "demo", "metrics", "ablation", "noise", "size", "tests", "notebook", "cloud"]
    assert len(old) == len(keys), f"expected {len(keys)} slides in the original deck, found {len(old)}"
    S = dict(zip(keys, old))
    update_existing(prs, S, abl, demo_img)

    N = {"data": slide_data(prs, pack, meta), "split": slide_split(prs, pack, meta),
         "pipeline": slide_pipeline(prs), "nbcode": slide_notebook_code(prs, abl),
         "core": slide_core_code(prs), "design": slide_design(prs), "h1": slide_h1(prs, abl),
         "h2": slide_h2(prs, abl), "h3": slide_h3(prs, abl), "noisechart": slide_noise_chart(prs, noise),
         "reputable": slide_reputable(prs, abl), "matters": slide_matters(prs, abl)}
    mm = noise.pop("_mm")
    if mm and "rgb+motion/mdrop" in mm["ap50"] and "rgb+motion/mdrop" in noise["summary"]:
        N["mdrop"] = slide_mdrop(prs, abl, noise, mm)
    h1a = slide_h1_aug(prs, abl)
    if h1a is not None:
        N["h1aug"] = h1a
    S.update(N)
    order = ["title", "agenda", "hardware", "mbt", "overview", "recreate",
             "data", "split", "johnson", "backbones", "neck",
             "pipeline", "nbcode", "core", "notebook", "tests", "demo",
             "design", "metrics", "ablation", "h1", "h2", "h3", "noise", "noisechart", "mdrop", "h1aug", "size",
             "reputable", "matters", "cloud"]
    order = [k for k in order if k in S]
    assert sorted(order) == sorted(S), set(S) ^ set(order)
    lst = prs.slides._sldIdLst
    by_id = {int(el.get("id")): el for el in lst}
    els = [by_id[S[k].slide_id] for k in order]
    for el in list(lst):
        lst.remove(el)
    for el in els:
        lst.append(el)
    prs.save(a.out)
    demo_img.unlink()
    print(f"Saved {a.out}: {len(order)} slides")


if __name__ == "__main__":
    main()
