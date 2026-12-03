# grid_maker.py
# module for 2nd and 4th task

import cv2 as cv
import numpy as np
import json
from pathlib import Path

from utils import show_image
from constants import (
    START_POINT_GAME, START_POINT_SCORE,
    V_INC_GAME, H_INC_GAME,
    V_INC_SCORE, H_INC_SCORE,
    LIL_SHIFT, HEX_ADJ_TABLE,
    SIZE_BOARD_GAME, SIZE_BOARD_SCORES,
    RADIUS, CONST_RECT_SIZE,
    CORNER_SYMBOLS, ORDERED_COLORS
)
from path_config import AUX_DIR


# 1 - 85 as str -> (x, y) point on image
def _game_img_to_hexgrid_dict() -> dict[str, tuple[int, int]]:
    cresc = np.arange(6, 11) # number of cells in each row
    # use a stopper -1 to avoid fetching non-existing indices
    hexgrid_rows = np.concatenate((cresc, [11], cresc[::-1], [-1])).tolist()

    all_centers = [] # will be of shape (91, 2)
    # use floating point for better precision
    x0, y0 = map(float, START_POINT_GAME)

    for row_ind in range(len(hexgrid_rows) - 1):
        row = hexgrid_rows[row_ind]
        # use floats but round to get usable integer values
        centers = list(map(round, np.linspace(x0, x0 + H_INC_GAME * (row - 1), row)))
        centers = [(center, round(y0)) for center in centers]
        all_centers.extend(centers)

        # simple offset based on the row index
        offset = hexgrid_rows[row_ind] - hexgrid_rows[row_ind + 1]
        x0 += H_INC_GAME / 2 * offset
        y0 += V_INC_GAME

    colored_pieces = CORNER_SYMBOLS
    hexgrid_dict, k = {}, 1
    for i, center in enumerate(all_centers):
        if colored_pieces.get(i):
            hexgrid_dict[colored_pieces[i]] = center
        else:
            hexgrid_dict[str(k)] = center
            k += 1

    return hexgrid_dict


# color of score -> (score value -> (x, y) point on image)
def _score_img_to_grid_dict() -> dict[str, list[tuple[int, int]]]:
    grid_dict = {}
    x0, y0 = START_POINT_SCORE

    for c in ORDERED_COLORS:
        ys = map(round, np.linspace(y0, y0 - V_INC_SCORE * 18, 19))
        xs = map(round, np.linspace(x0, x0 + LIL_SHIFT * 18, 19))
        grid_dict[c] = list(zip(xs, ys))
        x0 += H_INC_SCORE
        y0 += LIL_SHIFT * 2.5

    return grid_dict


# wrapper for game board hexagonal grid
def get_hexgrid_dict() -> dict[str, tuple[int, int]]:
    return _get_dict(AUX_DIR / 'hexgrid_dict.json', _game_img_to_hexgrid_dict)


# wrapper for score board grid
def get_scoregrid_dict() -> dict[str, list[tuple[int, int]]]:
    return _get_dict(AUX_DIR / 'grid_dict.json', _score_img_to_grid_dict)


def _get_dict(path: Path, builder) -> dict:
    if path.is_file():
        with open(path, 'r') as f:
            return json.load(f)

    data = builder()
    with open(path, 'w') as f:
        json.dump(data, f, indent=4)
    return data


# simple runner for each cell in the hexgrid
def create_game_rois(
    hexgrid_dict: dict[str, tuple[int, int]],
) -> dict[str, np.ndarray]:
    rois: dict[str, np.ndarray] = {}

    for cell_id in ORDERED_COLORS:
        rois[cell_id] = _create_circular_mask(
            hexgrid_dict[cell_id])

    for cell_id in range(1, 86):
        cell_id_str = str(cell_id)
        rois[cell_id_str] = _create_circular_mask(
            hexgrid_dict[cell_id_str])

    return rois


# https://stackoverflow.com/questions/44865023/how-can-i-create-a-circular-mask-for-a-numpy-array
def _create_circular_mask(center: tuple[int, int]) -> np.ndarray:
    w, h = SIZE_BOARD_GAME
    y, x = np.ogrid[:h, :w]
    x0, y0 = center
    radius_sqr = np.square(RADIUS)
    dist_aus_mitte_sqr = np.square(x - x0) + np.square(y - y0)

    return dist_aus_mitte_sqr <= radius_sqr


def create_score_rois(grid_dict: dict[str, list[tuple[int, int]]]):
    rois: dict[str, list[np.ndarray]] = {}

    for color, xy_list in grid_dict.items():
        rois[color] = []

        for center in xy_list:
            rois[color].append(
                _create_rectangular_mask(
                    center)
            )

    return rois


def _create_rectangular_mask(
    center: tuple[int, int],
) -> np.ndarray:
    w, h = SIZE_BOARD_SCORES
    y, x = np.ogrid[:h, :w]
    x0, y0 = center
    rect_w, rect_h = CONST_RECT_SIZE

    hor = np.abs(x - x0) <= rect_w
    ver = np.abs(y - y0) <= rect_h
    return hor & ver


# game board calibration check
def color_bs_on_gameboard(img_bgr, radius: int = RADIUS, thickness: int = 1) -> None:
    hexgrid_dict = get_hexgrid_dict()

    img = img_bgr.copy()
    for hex_id, (x, y) in hexgrid_dict.items():
        cv.circle(img, center=(x, y), radius=radius, color=(0, 255, 0), thickness=thickness)
    show_image('circles', img)

    img = img_bgr.copy()
    for hex_id, adj_hex_ids in HEX_ADJ_TABLE.items():
        for adj_hex_id in adj_hex_ids.values():
            if adj_hex_id is None:
                continue
            cv.line(img, tuple(hexgrid_dict[hex_id]), tuple(hexgrid_dict[adj_hex_id]), (0, 255, 0), thickness)
    show_image('lines', img)


# score board calibration check
def color_bs_on_scoreboard(img_bgr,  radius: int = RADIUS, thickness: int = 1) -> None:
    grid_dict = get_scoregrid_dict()

    img = img_bgr.copy()
    for color, xy_list in grid_dict.items():
        for x, y in xy_list:
            cv.circle(img, center=(x, y), radius=radius, color=(0, 255, 0), thickness=thickness)
    show_image('circles', img)
