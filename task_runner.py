# task_runner.py
# contains the main orchestrator

import numpy as np
from pathlib import Path

from constants import (
    ORDERED_COLORS,
    SIZE_BOARD_GAME,
    SIZE_BOARD_SCORES,
    NUM_MOVES_PER_GAME
)
from game_logic import (
    extract_score_from_gameboard,
    init_board_state,
)
from grid_maker import (
    create_game_rois,
    create_score_rois,
    get_hexgrid_dict,
    get_scoregrid_dict,
)
from path_config import AUX_DIR
from piece_identification import (
    build_color_templates,
    identify_new_pc_pos,
    identify_pc_colors,
)
from prep_imgs import gen_aux_data, gen_proc_data
from score_extraction import extract_score_from_scoreboard
from utils import load_img_lab


def preindex_candidate_scoreboards(
    scoreboard_dir: Path,
    score_rois: dict[str, list[np.ndarray]]
):
    # bundle all files in a dict with their score as key
    scoreboard_files = sorted(scoreboard_dir.glob('*.jpg'))
    cnd_scrbrd_dic = {}

    for sb_path in scoreboard_files:
        sb_lab = load_img_lab(sb_path)
        score_tuple = extract_score_from_scoreboard(
            sb_lab, score_rois)
        # sb_path name is like '0067.jpg' (extension included)
        cnd_scrbrd_dic[score_tuple] = sb_path.name

    return cnd_scrbrd_dic


# make a dictionary of lists, each key is a game id
# each list is the images of that game
# the first image is the empty board
def load_img_dict(
    img_dir: Path,
    empty_board: np.ndarray
) -> dict[str, list[np.ndarray]]:
    img_files = sorted(img_dir.glob('*.jpg'))
    img_dict_lab: dict[str, list[np.ndarray]] = {}

    for img_path in img_files:
        game_id = img_path.stem.split('_')[0]
        if not img_dict_lab.get(game_id):
            img_dict_lab[game_id] = [empty_board]

        img_dict_lab[game_id].append(load_img_lab(img_path))

    return img_dict_lab


def seq_game_proc(
    game_id: str,
    game_imgs: list[np.ndarray],
    game_rois: dict[str, np.ndarray],
    color_templates: dict[str, np.ndarray],
    cnd_scrbrd_dic,
    output_dir: Path
):
    # what cells are filled and what colors are there
    board_state = init_board_state()
    # keep track of both scores throughout the game
    p1_cum_scores = {c: 0 for c in ORDERED_COLORS}
    p2_cum_scores = {c: 0 for c in ORDERED_COLORS}
    # 4th task final result file content
    scoreboard_lines = []

    for move_idx in range(1, NUM_MOVES_PER_GAME + 1):
        prev_img = game_imgs[move_idx - 1]
        curr_img = game_imgs[move_idx]

        # tasks 1 & 2
        cell_pair = identify_new_pc_pos(prev_img, curr_img, game_rois)
        color_pair = identify_pc_colors(curr_img, cell_pair, game_rois, color_templates)

        # task 3
        s1, s2 = extract_score_from_gameboard(cell_pair, color_pair, board_state)
        c1, c2 = color_pair

        if s1 + s2 == 0:
            turn_score_line = '-'
        elif c1 == c2:
            turn_score_line = f'{s1 + s2}{c1.upper()}'
        elif not s1:
            turn_score_line = f'{s2}{c2.upper()}'
        elif not s2:
            turn_score_line = f'{s1}{c1.upper()}'
        elif ORDERED_COLORS.index(c1) < ORDERED_COLORS.index(c2):
            turn_score_line = f'{s1}{c1.upper()} {s2}{c2.upper()}'
        else:
            turn_score_line = f'{s2}{c2.upper()} {s1}{c1.upper()}'

        move_id = str(move_idx).rjust(2, '0')
        file_stem = f'{game_id}_{move_id}'
        move_out_path = output_dir / f'{file_stem}.txt'
        with open(move_out_path, 'w') as f:
            f.write(f'{cell_pair[0]} {c1.upper()}\n')
            f.write(f'{cell_pair[1]} {c2.upper()}\n')
            f.write(turn_score_line)

        # task 4
        active_player_scores = p1_cum_scores if move_idx % 2 else p2_cum_scores
        active_player_scores[c1] = min(18, active_player_scores[color_pair[0]] + s1)
        active_player_scores[c2] = min(18, active_player_scores[color_pair[1]] + s2)

        target_tuple = tuple(active_player_scores[c] for c in ORDERED_COLORS)
        matched_sb = cnd_scrbrd_dic.get(target_tuple)
        # safe guard
        if matched_sb is None:
            closest_tuple = min(
                cnd_scrbrd_dic,
                key=lambda t: sum(abs(a - b) for a, b in zip(t, target_tuple)),
            ) # fallback that wont work but at least the code wont crash
            matched_sb = cnd_scrbrd_dic[closest_tuple]
            print(f'    warning for {file_stem}: exact {target_tuple} missing, used {closest_tuple}')

        scoreboard_lines.append(f'{file_stem}.jpg {matched_sb}')

    map_out_path = output_dir / f'{game_id}_mapare_table_scor.txt'
    with open(map_out_path, 'w') as f:
        f.write('\n'.join(scoreboard_lines))
        f.write('\n')


# main function
def run_pipeline(
    raw_dir: Path,    # pretty
    rect_dir: Path,   # self
    output_dir: Path, # explanatory
    run_prep: bool = True, # if run first time leave True
    prep_aux: bool = False, # already provided by student
) -> None:
    if prep_aux:
        gen_aux_data()

    if run_prep:
        gen_proc_data(raw_dir, rect_dir, 'table-joc', bsize=SIZE_BOARD_GAME)
        gen_proc_data(raw_dir, rect_dir, 'table-scor', bsize=SIZE_BOARD_SCORES)

    output_dir.mkdir(parents=True, exist_ok=True)

    # load centroids and build roi masks
    print('creating hexgrid and scoregrid dictionaries...')
    hexgrid_dict = get_hexgrid_dict()
    scoregrid_dict = get_scoregrid_dict()
    print('creating game and score rois...')
    game_rois = create_game_rois(hexgrid_dict)
    score_rois = create_score_rois(scoregrid_dict)

    # precompute color templates empty reference board and candidate scoreboards
    print('precomputing color templates for the 2nd task...')
    color_templates = build_color_templates(game_rois)
    empty_board = load_img_lab(AUX_DIR / 'tabla_joc_1.jpg')
    print('mapping score tuples to scoreboard images...')
    cnd_scrbrd_dic = preindex_candidate_scoreboards(rect_dir / 'table-scor', score_rois)

    # load and map all images to some game_id
    game_imgs_dict = load_img_dict(rect_dir / 'table-joc', empty_board)

    for game_id in sorted(game_imgs_dict.keys(), key=int):
        print(f'evaluating game {game_id}...')
        seq_game_proc(
            game_id=game_id,
            game_imgs=game_imgs_dict[game_id],
            game_rois=game_rois,
            color_templates=color_templates,
            cnd_scrbrd_dic=cnd_scrbrd_dic,
            output_dir=output_dir,
        )

