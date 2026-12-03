# path_config.py
# configuration for relative pathing

from pathlib import Path

# main project directories
PROJECT_ROOT = Path(__file__).resolve().parent

# main data directories
DATA_RAW_DIR = PROJECT_ROOT / "data_raw"
DATA_DIR = PROJECT_ROOT / "data"

# train data directories
TRAIN_RAW_DIR = DATA_RAW_DIR / "train"
TRAIN_DIR = DATA_DIR / "train"

# for me (student), dont touch
# not given in submission zip
AUX_RAW_DIR = DATA_RAW_DIR / "aux_img"
# in sub zip, this what you work with
AUX_DIR = PROJECT_ROOT / "aux_img"

# other miscellaneous directories
TEST_RAW_DIR = DATA_RAW_DIR / "test"
TEST_DIR = DATA_DIR / "test"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

EVAL_RAW_DIR = DATA_RAW_DIR / "eval/fake_test"
EVAL_DIR = DATA_DIR / "fake_test"
