"""The experimental conditions.

Every condition uses the same backbone tokens, fusion block, heads and training
recipe. Only what goes into the two input streams changes:

  rgb                  A = RGB frame t                  (single stream)
  rgb+rgb              A = RGB t,  B = the same RGB t   capacity control: a second stream, no new information
  rgb+shuffled_motion  A = RGB t,  B = motion map from ANOTHER video
                                                       information control: real motion statistics, wrong frame
  rgb+motion           A = RGB t,  B = motion map (frames t-2, t-1, t)   main condition
  motion               B = motion map only             (single stream)

Main question (H1): rgb+motion > rgb+rgb  -> the gain comes from temporal information,
not from having a second stream / more parameters.
"""

CONDITIONS = {
    "rgb": ("rgb", None),
    "rgb+rgb": ("rgb", "rgb"),
    "rgb+shuffled_motion": ("rgb", "mot_shuffled"),
    "rgb+motion": ("rgb", "mot"),
    "motion": (None, "mot"),
}

# (A, B, what A > B would show). Only pairs whose runs exist are evaluated.
COMPARISONS = [
    ("rgb+motion", "rgb+rgb", "H1: temporal information, not just a second stream"),
    ("rgb+motion", "rgb+shuffled_motion", "the motion content matters, not any second input"),
    ("rgb+motion", "rgb", "total gain from adding motion"),
    ("rgb+rgb", "rgb", "effect of a second stream alone"),
    ("rgb+shuffled_motion", "rgb", "effect of an uninformative second input"),
    ("rgb+motion/concat", "rgb+motion", "concat fusion vs bottleneck"),
    ("rgb+motion/joint", "rgb+motion", "joint attention vs bottleneck"),
    ("rgb+motion/mdrop", "rgb+motion", "modality dropout vs none (cost on clean data)"),
    ("rgb+motion/mdrop", "rgb+rgb", "H1 still holds with modality dropout"),
    ("rgb+motion/mdrop+naug", "rgb+motion/mdrop", "noise augmentation on top of dropout (cost on clean data)"),
    ("rgb+motion/mdrop+naug", "rgb+rgb", "H1 still holds with dropout + noise augmentation"),
    ("rgb+motion/mdrop+naug", "rgb+rgb/mdrop+naug", "H1 under the augmented recipe (fair: same recipe)"),
    ("rgb+motion/mdrop+naug", "rgb/naug", "total gain from motion under the augmented recipe"),
    ("rgb+rgb/mdrop+naug", "rgb/naug", "effect of a second stream alone, augmented recipe"),
]


def arch_for(condition, fusion="bottleneck"):
    """Model variant (models.VARIANTS) used for a condition."""
    a, b = CONDITIONS[condition]
    if b is None:
        return "rgb"
    if a is None:
        return "motion"
    return fusion


def run_name(condition, fusion="bottleneck", mdrop=0.0, naug=0.0):
    """Result key: the condition, plus the fusion type when it is not the default, plus
    the training tricks used: /mdrop (modality dropout), /naug (RGB noise augmentation),
    /mdrop+naug (both)."""
    arch = arch_for(condition, fusion)
    name = condition if arch in ("rgb", "motion", "bottleneck") else f"{condition}/{fusion}"
    tags = [t for t, v in (("mdrop", mdrop), ("naug", naug)) if v > 0]
    return f"{name}/{'+'.join(tags)}" if tags else name


def file_stem(name):
    return name.replace("/", "__")


def streams_needed(conditions):
    need = set()
    for c in conditions:
        for src in CONDITIONS[c]:
            if src:
                need.add("mot" if src.startswith("mot") else "rgb")
    return tuple(sorted(need))
