"""
Calendar grid detection.

Detects the calendar's 12x31 cell grid from an image using thresholding,
contour filtering and a Hough line transform.
"""
import os

import cv2
import numpy as np

# Grid detection parameters
HOUGH_THRESHOLD = 30
HOUGH_MIN_LINE_LENGTH = 50
HOUGH_MAX_LINE_GAP = 10
ANGLE_TOLERANCE = 7.0          # degrees; strict filtering of grid lines
GRID_INFLATE_X = 1             # expand cell rectangles by this many pixels
GRID_INFLATE_Y = 5
MIN_RECT_SIZE = 5              # ignore rectangles smaller than this

DEBUG_DIR = "debug_output"


def separate_lines(raw_lines, image_w, image_h):
    """Split raw Hough segments into horizontal and vertical groups."""
    h_lines, v_lines = [], []
    for x1, y1, x2, y2 in raw_lines:
        length = np.hypot(x2 - x1, y2 - y1)
        # Short segments are almost certainly text characters.
        if length < image_w * 0.2 and length < image_h * 0.2:
            continue

        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if angle < -90:
            angle += 180
        if angle > 90:
            angle -= 180

        if abs(angle) < ANGLE_TOLERANCE:
            h_lines.append((x1, y1, x2, y2))
        elif abs(abs(angle) - 90) < ANGLE_TOLERANCE:
            v_lines.append((x1, y1, x2, y2))
    return h_lines, v_lines


def cluster_coords(coords):
    """Merge nearby line coordinates into single grid line positions."""
    coords = np.sort(coords)
    if len(coords) == 0:
        return []
    if len(coords) == 1:
        return [int(coords[0])]

    avg_spacing = np.median(np.diff(coords))
    min_cluster_dist = avg_spacing * 0.5

    clusters = []
    current = [coords[0]]
    for c in coords[1:]:
        if c - current[-1] < min_cluster_dist:
            current.append(c)
        else:
            clusters.append(int(np.mean(current)))
            current = [c]
    clusters.append(int(np.mean(current)))
    return clusters


def clean_coords(coords):
    """Drop outlier grid lines whose spacing deviates from the median."""
    if len(coords) < 3:
        return coords

    avg_cell_size = np.median(np.diff(coords))
    cleaned = []
    for i, coord in enumerate(coords):
        if i == 0:
            if coords[1] - coord < avg_cell_size * 1.8:  # edge line needs a cell after it
                cleaned.append(coord)
        elif i == len(coords) - 1:
            if coord - coords[-2] < avg_cell_size * 1.8:  # edge line needs a cell before it
                cleaned.append(coord)
        else:
            prev_gap = coord - coords[i - 1]
            next_gap = coords[i + 1] - coord
            if prev_gap > avg_cell_size * 0.5 and next_gap > avg_cell_size * 0.5:
                cleaned.append(coord)
    return cleaned


def build_cell_rectangles(x_coords, y_coords):
    """Generate one rectangle per grid cell from the detected line positions."""
    rectangles = []
    for y1, y2 in zip(y_coords[:-1], y_coords[1:]):
        for x1, x2 in zip(x_coords[:-1], x_coords[1:]):
            if abs(x2 - x1) < MIN_RECT_SIZE or abs(y2 - y1) < MIN_RECT_SIZE:
                continue
            x = min(x1, x2) - GRID_INFLATE_X
            y = min(y1, y2) - GRID_INFLATE_Y
            w = abs(x2 - x1) + GRID_INFLATE_X * 2
            h = abs(y2 - y1) + GRID_INFLATE_Y * 2
            rectangles.append((x, y, w, h))
    return rectangles


def merge_hough_lines_to_grid(morph_edges):
    """Detect grid lines in the morphed edge image and return cell rectangles."""
    image_h, image_w = morph_edges.shape[:2]

    lines = cv2.HoughLinesP(
        morph_edges, 1, np.pi / 180,
        threshold=HOUGH_THRESHOLD,
        minLineLength=HOUGH_MIN_LINE_LENGTH,
        maxLineGap=HOUGH_MAX_LINE_GAP,
    )
    if lines is None:
        print("Warning: No Hough lines found!")
        return []

    h_lines, v_lines = separate_lines(lines.reshape(-1, 4).tolist(), image_w, image_h)

    y_coords = clean_coords(cluster_coords([(l[1] + l[3]) // 2 for l in h_lines]))
    x_coords = clean_coords(cluster_coords([(l[0] + l[2]) // 2 for l in v_lines]))

    rectangles = build_cell_rectangles(x_coords, y_coords)
    print(f"Successfully merged lines into {len(rectangles)} grid cells.")
    return rectangles


def _morph_edges_from_contours(gray):
    """Large-contour extraction -> morphological gradient edge image."""
    height, width = gray.shape[:2]
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)
    contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    large_contours = [c for c in contours if cv2.contourArea(c) > min(height, width) / 3]

    # Hough detection needs a single-channel image: contours on white background
    contour_only_img = np.full_like(gray, 255)
    cv2.drawContours(contour_only_img, large_contours, -1, (0, 0, 255), 1)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    return cv2.morphologyEx(contour_only_img, cv2.MORPH_GRADIENT, kernel), thresh, contours, large_contours


def save_debug_images(image, output_dir=DEBUG_DIR):
    """Write intermediate grid-detection images for troubleshooting."""
    os.makedirs(output_dir, exist_ok=True)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    cv2.imwrite(f"{output_dir}/01_original.jpg", image)
    cv2.imwrite(f"{output_dir}/02_grayscale.jpg", gray)

    morph_edges, thresh, contours, large_contours = _morph_edges_from_contours(gray)

    cv2.imwrite(f"{output_dir}/03_adaptive_threshold.jpg", thresh)

    contour_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(contour_img, contours, -1, (0, 0, 255), 1)
    cv2.imwrite(f"{output_dir}/13_all_contours.jpg", contour_img)

    large_contour_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(large_contour_img, large_contours, -1, (0, 0, 255), 1)
    cv2.imwrite(f"{output_dir}/14_large_contours.jpg", large_contour_img)

    cv2.imwrite(f"{output_dir}/112_morph_edges.jpg", morph_edges)
    return morph_edges


def visualize_grid(image, rectangles, output_dir=DEBUG_DIR):
    """Draw the detected cell rectangles over the original image."""
    os.makedirs(output_dir, exist_ok=True)
    debug_img = image.copy()
    n = max(len(rectangles), 1)
    for i, (x, y, w, h) in enumerate(rectangles):
        color = (i * 255 / n, 255, (i % 12) / 11 * 255)
        cv2.rectangle(debug_img, (x, y), (x + w, y + h), color, 2)
    cv2.imwrite(f"{output_dir}/116_final_grid_cells.jpg", debug_img)


def find_grid_cell_rectangles(image, debug=False):
    """Detect the calendar grid; optionally write debug images."""
    if debug:
        morph_edges = save_debug_images(image)
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        morph_edges, _, _, _ = _morph_edges_from_contours(gray)

    rectangles = merge_hough_lines_to_grid(morph_edges)
    if debug:
        visualize_grid(image, rectangles)
    print(f"Found {len(rectangles)} grid cells.")
    return rectangles