# piece_identification.py
# module for 1st and 2nd task

import numpy as np

from constants import (
    HEX_ADJ_TABLE, LUM_THRESH,
    RED_CELLS_1, RED_CELLS_2,
    GRN_CELLS_1, GRN_CELLS_2,
    BLU_CELLS_1, BLU_CELLS_2,
    YEL_CELLS_1, YEL_CELLS_2,
    ORG_CELLS_1, ORG_CELLS_2,
    PRP_CELLS_1, PRP_CELLS_2,
)
from path_config import AUX_DIR
from utils import (
    compute_lab_diff,
    load_img_lab
)

def identify_new_pc_pos(prev_img, curr_img, rois):
    diff_lab = compute_lab_diff(prev_img, curr_img)
    return _compute_best_score_pair(rois, diff_lab)


def _compute_best_score_pair(rois, diff):
    cell_scores: dict[str, float] = {
        cell_id: float(diff[mask].mean())
        for cell_id, mask in rois.items()
        if cell_id.isdigit()
    }

    # find the highest-scoring adjacent pair of cells
    best_pair, best_score = None, -1.0
    for c1, s1 in cell_scores.items():
        for d in HEX_ADJ_TABLE[c1]:
            c2 = HEX_ADJ_TABLE[c1][d]

            # skip if no adjacent cell in said direction
            # or if the adjacent cell is not labeled 1 - 85
            if c2 is None or not c2.isdigit(): continue
            # check an undirected edge only once
            if int(c2) <= int(c1): continue

            s2 = cell_scores[c2]
            score = s1 + s2
            if score > best_score:
                best_pair = tuple(sorted((c1, c2), key=int))
                best_score = score

    # instead of sorting and getting the first two
    # safely iterate over all pairs and return the best one
    return best_pair


def identify_pc_colors(
    img_lab: np.ndarray,
    cell_pair: tuple[str, str],
    rois: dict[str, np.ndarray],
    templates: dict[str, np.ndarray],
) -> tuple[str, str]:
    pred_colors = []

    for cell_id in cell_pair:
        mean_lab = cell_to_mean_color(img_lab[rois[cell_id]])

        best_color = min(
            templates,
            key=lambda c: float(np.abs(mean_lab - templates[c]).sum())
        )
        pred_colors.append(best_color)

    return pred_colors[0], pred_colors[1]


def build_color_templates(rois: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    img_lab_1 = load_img_lab(AUX_DIR / 'piese_1.jpg')
    img_lab_2 = load_img_lab(AUX_DIR / 'piese_2.jpg')

    # manually annotated colored cells
    color_sources = {
        'r': (RED_CELLS_1, RED_CELLS_2),
        'g': (GRN_CELLS_1, GRN_CELLS_2),
        'b': (BLU_CELLS_1, BLU_CELLS_2),
        'y': (YEL_CELLS_1, YEL_CELLS_2),
        'o': (ORG_CELLS_1, ORG_CELLS_2),
        'p': (PRP_CELLS_1, PRP_CELLS_2),
    }

    return {
        color_code: cell_to_mean_color(
            _temp_list_maker(img_lab_1, img_lab_2, cells_1, cells_2, rois)
        )
        for color_code, (cells_1, cells_2) in color_sources.items()
    }


def cell_to_mean_color(cell_pixels: np.ndarray) -> np.ndarray:
    bright_pixels = cell_pixels[cell_pixels[:, 0] >= LUM_THRESH]

    # fallback if dim light and no brighter pixels found
    if len(bright_pixels) == 0:
        cutoff = np.percentile(cell_pixels[:, 0], 75)
        bright_pixels = cell_pixels[cell_pixels[:, 0] >= cutoff]

    return bright_pixels.mean(axis=0)


# cell id -> ndarray of pixels from mask -> mask applied to img -> lab pixels of masked img
# get column vector of all masks for all cells searched from list1 in img1 and list2 in img2
def _temp_list_maker(img1, img2, list1, list2, rois):
    # is of shape (n, 3)
    return np.vstack([img1[rois[cid]] for cid in list1] +
                     [img2[rois[cid]] for cid in list2])

