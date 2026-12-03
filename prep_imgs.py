# prep_imgs.py
# module for preprocessing raw images

from pathlib import Path

from board_maker import BoardMaker
from constants import (
    SIZE_BOARD_GAME,
    SIZE_BOARD_SCORES
)
from path_config import (
    TRAIN_RAW_DIR, TRAIN_DIR,
    AUX_RAW_DIR, AUX_DIR,
    TEST_RAW_DIR, TEST_DIR
)


def gen_proc_data(
    src_parent: Path | str,
    dst_parent: Path | str,
    dir_name: str = "",
    bsize: tuple[int, int] = (0, 0)
):
    src_dir = Path(src_parent) / dir_name if dir_name else Path(src_parent)
    dst_dir = Path(dst_parent) / dir_name if dir_name else Path(dst_parent)

    maker = BoardMaker(src_dir=src_dir, dst_dir=dst_dir, bsize=bsize)
    maker.run()


def gen_train_data():
    gen_proc_data(TRAIN_RAW_DIR, TRAIN_DIR, "table-joc", bsize=SIZE_BOARD_GAME)
    gen_proc_data(TRAIN_RAW_DIR, TRAIN_DIR, "table-scor", bsize=SIZE_BOARD_SCORES)


def gen_aux_data():
    maker = BoardMaker(src_dir=AUX_RAW_DIR, dst_dir=AUX_DIR, bsize=(0, 0))

    game_board_files = [AUX_RAW_DIR / 'piese_1.jpg', AUX_RAW_DIR / 'piese_2.jpg', AUX_RAW_DIR / 'tabla_joc_1.jpg']
    maker.raw_img_files = game_board_files
    maker.bsize = SIZE_BOARD_GAME
    maker.run()

    score_board_files = [AUX_RAW_DIR / 'tabla_scor_1.jpg', AUX_RAW_DIR / 'tabla_scor_2.jpg']
    maker.raw_img_files = score_board_files
    maker.bsize = SIZE_BOARD_SCORES
    maker.run()


def gen_test_data():
    gen_proc_data(TEST_RAW_DIR, TEST_DIR, "table-joc", bsize=SIZE_BOARD_GAME)
    gen_proc_data(TEST_RAW_DIR, TEST_DIR, "table-scor", bsize=SIZE_BOARD_SCORES)


def gen_all_data(
    need_train: bool = True,
    need_aux: bool = True,
    need_test: bool = True
):
    print('(theoretically) generating all data from raw images')
    if need_train: gen_train_data()
    if need_aux: gen_aux_data()
    if need_test: gen_test_data()
