""" utility classes """
import time
from collections import defaultdict, deque
from datetime import datetime
from logging import getLogger

import cv2
import numpy as np

logger = getLogger("pynvr")

class RollingAverage:
    """ Class to compute rolling average """
    def __init__(self, window_size=20):
        self.window = deque(maxlen=window_size)
        self.sum = 0.0

    def update(self, value):
        """ update """
        # If full, remove oldest from sum
        if len(self.window) == self.window.maxlen:
            self.sum -= self.window[0]

        self.window.append(value)
        self.sum += value

        return self.sum / len(self.window)

    def value(self):
        """ get value """
        if not self.window:
            return 0.0
        return self.sum / len(self.window)

    def as_int(self):
        """ get integer value """
        return int(self.value())


def make_ts_string(epoch=None):
    """ return YYYYMMDD_HHMMSS """
    if epoch is None:
        epoch = time.time()
    return datetime.fromtimestamp(epoch).strftime("%Y%m%d_%H%M%S")

def make_ts_string_precise(epoch=None):
    """ return YYYYMMDD_HHMMSS_mmm """
    if epoch is None:
        epoch = time.time()
    return datetime.fromtimestamp(epoch).strftime("%Y%m%d_%H%M%S_%f")

def make_readable_ts(epoch=None):
    """ return YYYY/MM/DD HH:MM:SS """
    if epoch is None:
        epoch = time.time()
    return datetime.fromtimestamp(epoch).strftime("%Y/%m/%d %H:%M:%S")

def make_readable_hms(epoch=None):
    """ return HH:MM:SS """
    if epoch is None:
        epoch = time.time()
    return datetime.fromtimestamp(epoch).strftime("%H:%M:%S")

def tags_to_str(tags: defaultdict[set]):
    """ Flattens tags to string """
    if not tags:
        return ""

    parts = []
    for obj, colors in tags.items():
        object_str = obj
        color_str = "-".join(colors)
        parts.append(f"{object_str}-{color_str}")
    return "_".join(parts)

def detect_object_color(roi_bgr, is_night: bool):
    """
    Adaptive color classifier.
    Uses day classifier (LAB + kmeans) or night classifier (brightness-based)
    depending on lighting conditions.
    """

    if roi_bgr is None or roi_bgr.size == 0:
        return "unknown"

    if is_night:
        return detect_object_color_night(roi_bgr)

    return detect_object_color_day(roi_bgr)


def detect_object_color_day(
    roi_bgr: np.ndarray, k: int = 3, crop: bool = True
) -> str:
    """Detect dominant color of a vehicle/object in daylight."""
    if roi_bgr is None or roi_bgr.size == 0:
        return "unknown"

    h, w = roi_bgr.shape[:2]
    if crop and h > 15 and w > 15:
        roi_bgr = roi_bgr[
            int(h * 0.30): int(h * 0.85), int(w * 0.15): int(w * 0.85)
        ]

    # Downsample large ROIs so k-means runs in <1ms
    if roi_bgr.shape[0] > 64 or roi_bgr.shape[1] > 64:
        roi_bgr = cv2.resize(roi_bgr, (64, 64), interpolation=cv2.INTER_AREA)

    roi = cv2.GaussianBlur(roi_bgr, (5, 5), 0)

    # Convert to True CIE LAB and normalize to [0, 1] / [-1, 1] for balanced k-means
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 0] *= 100.0 / 255.0
    lab[:, :, 1] -= 128.0
    lab[:, :, 2] -= 128.0

    lab_norm = np.empty_like(lab)
    lab_norm[:, :, 0] = lab[:, :, 0] / 100.0
    lab_norm[:, :, 1] = lab[:, :, 1] / 128.0
    lab_norm[:, :, 2] = lab[:, :, 2] / 128.0

    pixels = lab_norm.reshape((-1, 3))
    _, labels, centers = cv2.kmeans(
        pixels,
        k,
        None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.01),
        3,
        cv2.KMEANS_PP_CENTERS,
    )

    counts = np.bincount(labels.flatten())
    total = counts.sum()

    for idx in np.argsort(-counts):
        if counts[idx] < 0.10 * total:
            continue

        lab_color = np.array(
            [
                centers[idx][0] * 100.0,
                centers[idx][1] * 128.0,
                centers[idx][2] * 128.0,
            ],
            dtype=np.float32,
        )

        # Skip pure blown-out sun glare
        if lab_color[0] > 96.0 and abs(lab_color[1]) < 5.0 and abs(lab_color[2]) < 5.0:
            continue

        name = classify_color_lab(lab_color)
        if name != "unknown":
            return name

    return "unknown"


#pylint: disable=too-many-return-statements
def detect_object_color_night(roi_bgr: np.ndarray) -> str:
    """Detect vehicle brightness/color at night using outlier-resistant percentiles."""
    if roi_bgr is None or roi_bgr.size == 0:
        return "unknown"

    h, w = roi_bgr.shape[:2]
    if h > 15 and w > 15:
        cropped = roi_bgr[
            int(h * 0.35): int(h * 0.80), int(w * 0.20): int(w * 0.80)
        ]
    else:
        cropped = roi_bgr

    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)

    # Filter out blown-out glare (headlights, retroreflective plates, IR hotspots)
    valid_pixels = gray[gray < 235]
    if valid_pixels.size == 0:
        return "white"

    median_lum = float(np.median(valid_pixels))

    # Check if camera captures visible color under streetlights
    b, g, r = cv2.split(cropped.astype(np.float32))
    chroma = float(np.mean(np.abs(r - g) + np.abs(g - b)))

    if chroma > 22.0 and median_lum > 45.0:
        return detect_object_color_day(cropped, k=3, crop=False)

    # Monochrome / IR Brightness Classification
    if median_lum < 45.0:
        return "black"
    if median_lum < 115.0:
        return "gray"
    if median_lum < 165.0:
        return "silver"
    return "white"


#pylint: disable=too-many-return-statements
#pylint: disable=too-many-branches
# Module-level constant: calibrated to realistic outdoor automotive paint in CIE LAB
REF_COLORS = {
    "red": np.array([48.0, 62.0, 45.0], dtype=np.float32),
    "blue": np.array([42.0, 10.0, -52.0], dtype=np.float32),
    "green": np.array([55.0, -45.0, 38.0], dtype=np.float32),
    "yellow": np.array([85.0, -8.0, 75.0], dtype=np.float32),
    "orange": np.array([62.0, 42.0, 58.0], dtype=np.float32),
    "purple": np.array([45.0, 48.0, -38.0], dtype=np.float32),
    "pink": np.array([72.0, 32.0, -5.0], dtype=np.float32),
    "cyan": np.array([75.0, -35.0, -18.0], dtype=np.float32),
    "lime": np.array([78.0, -48.0, 62.0], dtype=np.float32),
    "teal": np.array([52.0, -32.0, -12.0], dtype=np.float32),
}

def classify_color_lab(lab_color: np.ndarray) -> str:
    """Classify a CIE LAB color [L: 0..100, a: -128..127, b: -128..127]."""
    lightness, a, b = float(lab_color[0]), float(
        lab_color[1]), float(lab_color[2])
    chroma = float(np.hypot(a, b))

    # 1. Very dark colors
    if lightness < 35.0:
        return "black"

    # 2. Achromatic neutrals (low chroma)
    if chroma < 10.0:
        if lightness > 80.0:
            return "white"
        if lightness > 45.0:
            return "light_gray"
        return "gray"

    # 3. Dark/mid blues (prevents dark blue from drifting into brown/gray)
    if lightness < 55.0 and b < -8.0:
        return "blue"

    # 4. Metallics (silver sits below bright white; gold has warm yellow-brown chroma)
    if 55.0 <= lightness <= 82.0 and chroma < 18.0:
        return "silver"

    if 55.0 <= lightness <= 85.0 and 22.0 <= chroma < 45.0 and b > 18.0:
        return "gold"

    # 5. Earth tones (low-to-moderate chroma warm hues)
    if 35.0 <= lightness <= 82.0 and 10.0 <= chroma < 40.0 and b >= 0.0:
        if a > 0.0 and b <= 15.0:
            return "brown"
        if lightness > 68.0 and b <= 25.0:
            return "beige"
        if b > 15.0:
            return "tan"

    # 6. Vivid / chromatic automotive hues (nearest neighbor in LAB)
    best_name = "unknown"
    best_dist = float("inf")

    for name, ref in REF_COLORS.items():
        dist = float(np.linalg.norm(lab_color - ref))
        if dist < best_dist:
            best_dist = dist
            best_name = name

    return best_name


def tlbr_to_tlwh(box):
    """
    Convert [x1,y1,x2,y2] → [x,y,w,h].
    """
    x1, y1, x2, y2 = box
    return np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float32)


def tlwh_to_xyah(tlwh):
    """
    Convert [x,y,w,h] → [cx,cy,area,ratio].
    """
    x, y, w, h = tlwh
    cx = x + w / 2
    cy = y + h / 2
    area = w * h
    ratio = w / max(1e-6, h)
    return np.array([cx, cy, area, ratio], dtype=np.float32)
