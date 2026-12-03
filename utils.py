# utils.py
# wrappers for visualization and small repetitive functions

import cv2 as cv
import numpy as np
from pathlib import Path

# a simple wrapper for displaying images effectively
def show_image(title, img, big=False):
    scale = 0.3 if big else 0.67
    img = cv.resize(img, (0, 0), fx=scale, fy=scale)
    cv.imshow(title, img)
    cv.waitKey(0)
    cv.destroyAllWindows()


def show_images(titles, *imgs, big=False):
    scale = 0.3 if big else 0.67
    for title, img in zip(titles, imgs):
        img = cv.resize(img, (0, 0), fx=scale, fy=scale)
        cv.imshow(title, img)

    cv.waitKey(0)
    cv.destroyAllWindows()


def compute_lab_diff(img_lab_1, img_lab_2):
    # safely modify input images with deep copy
    img1 = img_lab_1.copy()

    # make sure the two images have the same lightness intensity
    glob_lum_diff = float(np.median(img1[:, :, 0] - img_lab_2[:, :, 0]))
    img1[:, :, 0] -= glob_lum_diff
    # only then compute absolute values across all 3 channels (normalize)
    return np.abs(img1 - img_lab_2)


def load_img_lab(img_path: Path | str) -> np.ndarray:
    img_path = str(img_path)
    img_bgr = cv.imread(img_path)
    if img_bgr is None:
        raise FileNotFoundError(f'file {img_path} not found')

    return cv.cvtColor(img_bgr, cv.COLOR_BGR2LAB).astype(np.float32)
