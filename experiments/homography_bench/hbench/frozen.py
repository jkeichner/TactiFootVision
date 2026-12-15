"""Frozen choices made before any score was seen: C5's 20 clip pairs and the 3 cost clips (seeded shuffles of GSR valid)."""

import json

import numpy as np

from hbench import data, paths

FROZEN = paths.TABLES / "FROZEN.json"
CUT_SEED, COST_SEED = 0, 1
CUT_PAIRS, CUT_TAIL = 20, 100
COST_CLIPS = 3


def choose() -> dict:
    clips = data.gsr_clips("valid")
    order = np.random.default_rng(CUT_SEED).permutation(len(clips))
    pairs = [[clips[order[2 * i]], clips[order[2 * i + 1]]] for i in range(CUT_PAIRS)]
    cost = sorted(
        clips[i]
        for i in np.random.default_rng(COST_SEED).permutation(len(clips))[:COST_CLIPS]
    )
    return {
        "rule": f"GSR valid clips sorted by name; C5 pairs = consecutive pairs of a numpy default_rng({CUT_SEED}) permutation (first {2 * CUT_PAIRS}); cost clips = the first {COST_CLIPS} of default_rng({COST_SEED}).permutation; fixed before any score",
        "cut_tail_frames": CUT_TAIL,
        "cut_pairs": pairs,
        "cost_clips": cost,
    }


def load() -> dict:
    if not FROZEN.exists():
        FROZEN.parent.mkdir(parents=True, exist_ok=True)
        FROZEN.write_text(json.dumps(choose(), indent=1) + "\n")
    return json.loads(FROZEN.read_text())
