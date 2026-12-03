# game_logic.py
# module for 3rd task

from constants import (
    HEX_DIR_AX_DELT,
    HEX_ADJ_TABLE,
    ORDERED_COLORS
)

def init_board_state():
    board_state = {}

    for cell_id in ORDERED_COLORS:
        board_state[cell_id] = cell_id

    for cell_id in range(1, 86):
        board_state[str(cell_id)] = '-'

    return board_state

def extract_score_from_gameboard(
    new_cell_pair_ids: tuple[str, str],
    new_cell_pair_colors: tuple[str, str],
    board_state: dict[str, str]
) -> tuple[int, int]:
    scores = [0, 0]

    for i, new_cell_id in enumerate(new_cell_pair_ids):
        for d in HEX_DIR_AX_DELT.keys():
            dir_score = 0
            curr_cell_id = HEX_ADJ_TABLE[new_cell_id][d]

            while curr_cell_id is not None and \
                board_state[curr_cell_id] == new_cell_pair_colors[i]:
                dir_score += 1
                curr_cell_id = HEX_ADJ_TABLE[curr_cell_id][d]

            scores[i] += dir_score

    board_state[new_cell_pair_ids[0]] = new_cell_pair_colors[0]
    board_state[new_cell_pair_ids[1]] = new_cell_pair_colors[1]

    # bundling of scores for same color is done in runner
    return scores[0], scores[1]
