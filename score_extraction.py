# score_extraction.py
# module for 4th task

import numpy as np
from constants import ORDERED_COLORS


def extract_score_from_scoreboard(
    img_lab: np.ndarray,
    rois: dict[str, list[np.ndarray]],
) -> tuple[int, ...]: # a tuple of size six
    color_score_tuple: list[int] = []

    for color_id in ORDERED_COLORS:
        chroma_scores = [
            float(np.sqrt(np.square(img_lab[mask].mean(axis=0)[1:] - 128.0).sum()))
            for mask in rois[color_id]
        ]
        color_score_tuple.append(int(np.argmax(chroma_scores)))

    return tuple(color_score_tuple)

