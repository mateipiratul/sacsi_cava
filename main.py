# main.py

from path_config import (
    TRAIN_RAW_DIR, TRAIN_DIR,
    EVAL_RAW_DIR, EVAL_DIR,
    TEST_RAW_DIR, TEST_DIR,
    OUTPUT_DIR, PROJECT_ROOT
)
from task_runner import run_pipeline


# --------------------------------------------------------------- #
# RAW_DIR = PROJECT_ROOT / '<se_pune_nume>'
# RECT_DIR = PROJECT_ROOT / '<si_aici_la_fel>'
RAW_DIR = TEST_RAW_DIR # varianta
RECT_DIR = TEST_DIR # alternativa

# SUBMISSION_DIR = OUTPUT_DIR / 'train_for_me'
SUBMISSION_DIR = OUTPUT_DIR / '352_Cocu_Matei-Iulian'

RUN_PREP = True
PREP_AUX = False
# --------------------------------------------------------------- #


if __name__ == '__main__':
    run_pipeline(
        raw_dir=RAW_DIR,
        rect_dir=RECT_DIR,
        output_dir=SUBMISSION_DIR,
        run_prep=RUN_PREP,
        prep_aux=PREP_AUX
    )
