# board_maker.py
# board extraction logic for both game and score boards (0th task)

import cv2 as cv
import numpy as np
from pathlib import Path

from utils import show_image

# generate binarized image by applying otsu threshold over raw image
def _generate_threshold(img_bgr, show_thresh=False):
    # first, convert to LAB color space
    img_lab = cv.cvtColor(img_bgr, cv.COLOR_BGR2LAB)

    # and fetch the 'blue-to-yellow' channel
    bty_ch = img_lab[:, :, 2]
    # the board is dark, so invert the threshold
    thr_t = cv.THRESH_BINARY_INV + cv.THRESH_OTSU
    _, thresh = cv.threshold(bty_ch, 0, 255, thr_t)

    if show_thresh:
        show_image('best', thresh)
    return thresh


# helper function that insures the points are ordered clockwise
def _ord_pts(pts):
    pts = np.array(pts, dtype=np.float32).reshape(4, 2)
    # centroid point of given polygon
    cx, cy = pts.mean(axis=0)

    angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    cw_pts = pts[np.argsort(angles)]

    # select leftmost, uppermost point
    tl_idx = int(np.argmin(cw_pts[:, 0] + cw_pts[:, 1]))
    # rotate cyclic order so top-left corner is at index 0
    return np.roll(cw_pts, -tl_idx, axis=0) # safety measure


# extracts and rectifies square game boards from raw images
class BoardMaker:
    def __init__(self, src_dir: Path | str, dst_dir: Path | str, bsize: tuple[int, int]):
        src_path = Path(src_dir)
        if not src_path.is_dir():
            raise NotADirectoryError(f'src_dir {src_path} is not a directory or does not exist')

        self.src_dir = src_path
        self.dst_dir = Path(dst_dir)
        self.bsize = bsize
        self.raw_img_files = sorted(self.src_dir.glob('*.jpg'))

    def _extract_board(self, img_path: Path | str):
        img_bgr = cv.imread(str(img_path))
        if img_bgr is None:
            raise FileNotFoundError(f'image {img_path} not found')

        # https://pyimagesearch.com/2021/10/06/opencv-contour-approximation/
        thresh = _generate_threshold(img_bgr)
        cnts, _ = cv.findContours(thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        if not cnts:
            raise ValueError(f'no contours detected in {img_path}')

        # get the largest contour by area
        cnt_max = max(cnts, key=cv.contourArea)
        # get the convex hull of the contour
        hull = cv.convexHull(cnt_max)

        # get closed perimeter of the convex hull
        perim = cv.arcLength(hull, True)
        # 2% is fair since the board is already pretty rectangular
        approx = cv.approxPolyDP(hull, 0.02 * perim, True)

        # fallback to min-area bound box if not a rectangle
        if len(approx) != 4:
            rect = cv.minAreaRect(hull)
            approx = cv.boxPoints(rect)

        board = _ord_pts(approx)
        w, h = self.bsize
        dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        perspective = cv.getPerspectiveTransform(board, dst)

        return cv.warpPerspective(img_bgr, perspective, (w, h))


    def _make_boards(self):
        len_dir = len(self.raw_img_files)
        if len_dir == 0:
            print(f'    warning: no .jpg files found in {self.src_dir}')
            return

        # dont print every step, but at least once in a while
        step = max(1, int(len_dir ** 0.5))
        for i, img_path in enumerate(self.raw_img_files):
            if i == 0 or i % step == 0 or i == len_dir - 1:
                print(f'    processing {i + 1}/{len_dir}: {img_path.name}')

            board = self._extract_board(img_path)
            dst_path = self.dst_dir / img_path.name
            cv.imwrite(str(dst_path), board)

    # final runner
    def run(self):
        print(f'generating boards in {self.dst_dir}')
        self.dst_dir.mkdir(parents=True, exist_ok=True)
        self._make_boards()
