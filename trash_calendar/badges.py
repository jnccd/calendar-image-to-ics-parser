"""
Trash type badge detection.

Recognizes trash type badges in calendar cells by color thresholding.
"""
import cv2
import numpy as np

# Trash types with BGR color ranges for badge detection.
# 'thres': minimum number of matching pixels for the badge to count as present.
# 'right_frac': optional; restrict detection to the right fraction of the cell,
#   where badges are placed. Keeps dark text (day numbers, weekday names)
#   from triggering near-black color ranges like the one for Restmuell.
TRASH_COLORS = {
    'G':  {'name': 'Gelber Sack Müll', 'desc': 'Gelber Sack Müll', 'lower': (50, 150, 200), 'upper': (120, 230, 255), 'thres': 100},
    'B':  {'name': 'Biomüll',          'desc': 'Biomüll',          'lower': (20, 50, 120),  'upper': (90, 150, 210),  'thres': 100},
    'R2': {'name': 'Restmüll',         'desc': 'Restmüll',         'lower': (0, 0, 0),      'upper': (50, 50, 50),    'thres': 70, 'right_frac': 0.5},
    'P':  {'name': 'Papiermüll',       'desc': 'Papiermüll',       'lower': (120, 70, 30),  'upper': (255, 130, 100), 'thres': 100},
    'S':  {'name': 'Sondermüll',       'desc': 'Sondermüll',       'lower': (60, 70, 190),  'upper': (100, 120, 255), 'thres': 100},
    'GA': {'name': 'Gartenabfälle',    'desc': 'Gartenabfälle',    'lower': (50, 160, 60),  'upper': (110, 255, 140), 'thres': 100},
}


def detect_badges_in_cell(cell_img):
    """Detect which trash types have a badge in a single cell."""
    if cell_img.size == 0:
        return []
    detected = []
    for trash_id, config in TRASH_COLORS.items():
        region = cell_img
        if 'right_frac' in config:
            region = cell_img[:, int(cell_img.shape[1] * config['right_frac']):]
        mask = cv2.inRange(region, np.array(config['lower']), np.array(config['upper']))
        if cv2.countNonZero(mask) > config['thres']:
            detected.append(trash_id)
    return detected