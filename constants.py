# constants.py
# contains various constants used throughout the project

import numpy as np

# other misc constants used throughout implementations
LUM_THRESH = 100.0
RADIUS = 16
CONST_RECT_SIZE = (20, 15)
CORNER_SYMBOLS = {0: 'r', 5: 'g', 40: 'p', 50: 'b', 85: 'y', 90: 'o'}
ORDERED_COLORS = ('r', 'g', 'o', 'b', 'y', 'p')

# game board constants
SIZE_BOARD_GAME = (950, 950)
SIZE_HEXAGON = 29
V_INC_GAME = 3 / 2 * SIZE_HEXAGON
H_INC_GAME = np.sqrt(3) * SIZE_HEXAGON
START_POINT_GAME = (350, 255)

# https://www.redblobgames.com/grids/hexagons/
# axial coordinate step deltas (dq, dr)
HEX_DIR_AX_DELT = {
    'NE': (1, -1), 'NW': (0, -1),
    'W': (-1, 0), 'SW': (-1, 1),
    'SE': (0, 1), 'E': (1, 0)
}

# adjacency list for game board
def _build_directional_adjacency():
    # initialize layout
    cresc = np.arange(6, 11)
    row_counts = np.concatenate((cresc, [11], cresc[::-1])).tolist()

    # map each cell label to its (q, r) ax coord
    # and vice versa, for
    label_to_qr, qr_to_label = {}, {}
    i = 0 # all hexagonal cells (0 - 90)
    k = 1 # numeric hexagonal cells (1 - 85)

    for row_idx, count in enumerate(row_counts):
        r = row_idx - 5  # center row is r = 0
        q_start = max(-5, -5 - r)

        for col_idx in range(count):
            q = q_start + col_idx

            # label either colored corner or number (1 - 85)
            if i in CORNER_SYMBOLS:
                label = CORNER_SYMBOLS[i]
            else:
                label = str(k)
                k += 1

            label_to_qr[label] = (q, r)
            qr_to_label[(q, r)] = label
            i += 1

    # build fixed-size vector meant for each of the 6 directions
    return {
        label: {
            # this can be None
            direction: qr_to_label.get((q + dq, r + dr))
            for direction, (dq, dr) in HEX_DIR_AX_DELT.items()
        }
        for label, (q, r) in label_to_qr.items()
    }

HEX_ADJ_TABLE = _build_directional_adjacency()

# manual annotation according to auxiliary imgs
RED_CELLS_1 = ['2', '12', '13', '15', '18', '40', '61']
GRN_CELLS_1 = ['3', '35']
BLU_CELLS_1 = ['16', '74']
YEL_CELLS_1 = ['19', '67']
ORG_CELLS_1 = ['41', '84']
PRP_CELLS_1 = ['34', '54', '55', '62', '68', '73', '83']

RED_CELLS_2 = []
GRN_CELLS_2 = ['16', '33', '58', '59', '61']
BLU_CELLS_2 = ['13', '30', '62', '64', '65']
YEL_CELLS_2 = ['19', '29', '32', '35', '36']
ORG_CELLS_2 = ['2', '3', '12', '15', '18']
PRP_CELLS_2 = []

# score board constants observed with my own little eyes
SIZE_BOARD_SCORES = (450, 1080)
LIL_SHIFT = 0.33
H_INC_SCORE = 58.75
V_INC_SCORE = 51.2
START_POINT_SCORE = (88, 973)
NUM_MOVES_PER_GAME = 20
