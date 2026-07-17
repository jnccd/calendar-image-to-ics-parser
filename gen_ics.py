#!/usr/bin/env python3
"""
Trash Calendar to ICS - Forced 12x31 Grid Version
Uses badge positions to define a 12-column (months) x 31-row (days) grid.
Usage: python trash_calendar_forced.py your_calendar.jpg --save-cells --debug
"""
import cv2
import numpy as np
from datetime import datetime
import uuid
import argparse
import os

# --- Grid ---

def find_grid_cell_rectangles_in_image(image, output_dir="debug_output"):
    """Save all intermediate detection results as images."""
    os.makedirs(output_dir, exist_ok=True)
    height, width = image.shape[:2]
    min_image_dim = min(height, width)

    # 1. Original image
    cv2.imwrite(f"{output_dir}/01_original.jpg", image)

    # 2. Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(f"{output_dir}/02_grayscale.jpg", gray)

    # 3. Adaptive Thresholding
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, 11, 2)
    cv2.imwrite(f"{output_dir}/03_adaptive_threshold.jpg", thresh)

    # 13. Contours (all)
    contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contour_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(contour_img, contours, -1, (0, 0, 255), 1)
    cv2.imwrite(f"{output_dir}/13_all_contours.jpg", contour_img)

    # 14. Large Contours Only
    large_contours = [c for c in contours if cv2.contourArea(c) > min_image_dim / 3]
    # print(f"Found {len(large_contours)} contours")
    # print(large_contours)
    white_img = np.full_like(gray, 255)
    large_contour_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    large_contour_only_img = white_img.copy()
    cv2.drawContours(large_contour_img, large_contours, -1, (0, 0, 255), 1)
    cv2.drawContours(large_contour_only_img, large_contours, -1, (0, 0, 255), 1)
    cv2.imwrite(f"{output_dir}/14_large_contours.jpg", large_contour_img)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    morph_edges = cv2.morphologyEx(large_contour_only_img, cv2.MORPH_GRADIENT, kernel)  # <-- FIXED: Added kernel
    cv2.imwrite(f"{output_dir}/112_morph_edges.jpg", morph_edges)

    rectangles = merge_hough_lines_to_grid(image, morph_edges, output_dir)
    print(f"Found {len(rectangles)} grid cells.")
    return rectangles

def merge_hough_lines_to_grid(image, morph_edges, output_dir):
    # 1. EXTRACT RAW LINES
    raw_lines = []
    image_h, image_w = morph_edges.shape
    
    inflate_rect_x = 1
    inflate_rect_y = 5
    
    # We use a stricter min_line_length to ignore text characters
    for threshold, min_length, max_gap in [(30, 50, 10)]:
        lines = cv2.HoughLinesP(morph_edges, 1, np.pi/180, threshold=threshold, minLineLength=min_length, maxLineGap=max_gap)
        if lines is not None:
            raw_lines.extend(lines.reshape(-1, 4).tolist())

    if not raw_lines:
        print("Warning: No Hough lines found!")
        return []

    # 2. STRICT SEPARATION INTO HORIZONTAL & VERTICAL
    h_lines = []
    v_lines = []
    angle_tol = 7.0 # CRITICAL: Extremely strict angle. Drop from 15 to 2 degrees.

    for x1, y1, x2, y2 in raw_lines:
        # Calculate length of the line
        length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
        
        # CRITICAL: Ignore short lines. They are almost certainly text characters.
        if length < image_w * 0.2 and length < image_h * 0.2: 
            continue

        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if angle < -90: angle += 180
        if angle > 90: angle -= 180

        if abs(angle) < angle_tol:
            h_lines.append((x1, y1, x2, y2))
        elif abs(abs(angle) - 90) < angle_tol:
            v_lines.append((x1, y1, x2, y2))

    # 3. CLUSTER COORDINATES
    def cluster_and_sort(lines, is_horizontal, max_dim):
        if not lines: return []
        
        coords = []
        for l in lines:
            if is_horizontal:
                coords.append((l[1] + l[3]) // 2) # Average Y
            else:
                coords.append((l[0] + l[2]) // 2) # Average X
        
        coords = np.sort(coords)
        
        # Calculate spacing
        if len(coords) > 1:
            diffs = np.diff(coords)
            # Use median to ignore outliers
            avg_spacing = np.median(diffs) if len(diffs) > 0 else 20
            min_cluster_dist = avg_spacing * 0.5 # Merge lines that are closer than 50% of cell size
        else:
            min_cluster_dist = 20

        clusters = []
        if len(coords) > 0:
            current_cluster = [coords[0]]
            for c in coords[1:]:
                if c - current_cluster[-1] < min_cluster_dist:
                    current_cluster.append(c)
                else:
                    clusters.append(int(np.mean(current_cluster)))
                    current_cluster = [c]
            clusters.append(int(np.mean(current_cluster)))
        return clusters

    y_coords = cluster_and_sort(h_lines, True, image_h)
    x_coords = cluster_and_sort(v_lines, False, image_w)

    # 4. AGGRESSIVE OUTLIER REMOVAL USING SPACING
    def clean_grid_coords(coords):
        if len(coords) < 3: return coords
        
        # Get the gaps between lines
        diffs = [coords[i+1] - coords[i] for i in range(len(coords)-1)]
        if not diffs: return coords
        
        # Find the most common spacing (Mode/Median)
        avg_cell_size = np.median(diffs)
        
        # Keep lines where the gap to the next/prev line is roughly the average
        clean_coords = []
        for i, coord in enumerate(coords):
            if i == 0:
                if coords[1] - coord < avg_cell_size * 1.8: # Edge line must have a cell after it
                    clean_coords.append(coord)
            elif i == len(coords) - 1:
                if coord - coords[-2] < avg_cell_size * 1.8: # Edge line must have a cell before it
                    clean_coords.append(coord)
            else:
                # Interior line must be a reasonable distance from both neighbors
                prev_gap = coord - coords[i-1]
                next_gap = coords[i+1] - coord
                if prev_gap > avg_cell_size * 0.5 and next_gap > avg_cell_size * 0.5:
                    clean_coords.append(coord)
                    
        return clean_coords

    y_coords = clean_grid_coords(y_coords)
    x_coords = clean_grid_coords(x_coords)

    # 5. GENERATE RECTANGLES
    rectangles = []
    for i in range(len(y_coords) - 1):
        for j in range(len(x_coords) - 1):
            x1, y1 = x_coords[j], y_coords[i]
            x2, y2 = x_coords[j+1], y_coords[i+1]
            
            # Sanity check: If a rectangle is weirdly small, skip it (usually noise)
            w = abs(x2-x1)
            h = abs(y2-y1)
            if w < 5 or h < 5:
                continue
            
            # ----- INFLATION LOGIC START -----
            x1_new = min(x1, x2) - inflate_rect_x
            y1_new = min(y1, y2) - inflate_rect_y
            w_new = w + (inflate_rect_x * 2) # Subtract the borders from width
            h_new = h + (inflate_rect_y * 2) # Subtract the borders from height
                
            rectangles.append((x1_new, y1_new, w_new, h_new))

    # 6. VISUALIZE
    debug_img = image.copy()
    for i, (x, y, w, h) in enumerate(rectangles):
        cv2.rectangle(debug_img, (x, y), (x+w, y+h), (i * 255 / len(rectangles), 255, (i % 12)/11 * 255), 2) # Green rectangles
    
    os.makedirs(output_dir, exist_ok=True)
    cv2.imwrite(f"{output_dir}/116_final_grid_cells.jpg", debug_img)

    print(f"Successfully merged lines into {len(rectangles)} grid cells.")
    return rectangles

# --- Badge ---

# Trash types with HSV color ranges (ADJUST THESE IF NEEDED)
TRASH_COLORS = {
    'G':  {'name': 'Gelber Sack Müll','desc': 'Gelber Sack Müll','lower': (50, 150, 200),   'upper': (120, 230, 255),   'thres': 100},
    'B':  {'name': 'Biomüll',        'desc': 'Biomüll',         'lower': (20, 50, 120),     'upper': (90, 150, 210),    'thres': 100},
    'R2': {'name': 'Restmüll',       'desc': 'Restmüll',        'lower': (0, 0, 0),         'upper': (50, 50, 50),      'thres': 80},
    'P':  {'name': 'Papiermüll',     'desc': 'Papiermüll',      'lower': (120, 70, 30),     'upper': (255, 130, 100),   'thres': 100},
    'S':  {'name': 'Sondermüll',     'desc': 'Sondermüll',      'lower': (60, 70, 190),     'upper': (100, 120, 255),   'thres': 100},
    'GA': {'name': 'Gartenabfälle',  'desc': 'Gartenabfälle',   'lower': (50, 160, 60),     'upper': (110, 255, 140),   'thres': 100},
}

def detect_badges(image):
    """Detect all trash badges using HSV color thresholding."""
    all_contours = {}
    for trash_id, config in TRASH_COLORS.items():
        mask = cv2.inRange(image, np.array(config['lower']), np.array(config['upper']))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # Filter small contours (noise)
        contours = [c for c in contours if 30 < cv2.contourArea(c) < 5000]
        all_contours[trash_id] = contours
    return all_contours

def detect_badges_in_cell(cell_img):
    """Detect trash types in a single cell."""
    if cell_img.size == 0:
        return []
    detected = []
    for trash_id, config in TRASH_COLORS.items():
        mask = cv2.inRange(cell_img, np.array(config['lower']), np.array(config['upper']))
        
        if cv2.countNonZero(mask) > config['thres']:  # Threshold for badge presence
            detected.append(trash_id)
    return detected

# --- .ics ---

def generate_ics(trash_ids_per_day, output_path, year=2026, timezone='Europe/Berlin'):
    """Generate ICS file from grid cells."""

    ics = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//TrashCalendar//EN", f"X-WR-TIMEZONE:{timezone}"]

    for day, month, trash_ids in trash_ids_per_day:
        if not trash_ids:
            continue
        try:
            date = datetime(year, month, day)
            uid = f"trash-{date.strftime('%Y%m%d')}-{uuid.uuid4()}@local"
            start = date.replace(hour=6).strftime("%Y%m%dT060000")
            end = date.replace(hour=7).strftime("%Y%m%dT070000")
            names = [TRASH_COLORS[t]['name'] for t in trash_ids if t in TRASH_COLORS]
            summary = f"{' und '.join(names)}"
            desc = ", ".join([TRASH_COLORS[t]['desc'] for t in trash_ids if t in TRASH_COLORS])
            
            ics.extend([
                "BEGIN:VEVENT", 
                f"UID:{uid}", 
                f"DTSTAMP:{datetime.now().strftime('%Y%m%dT%H%M%S')}Z",
                f"DTSTART:{start}", 
                f"DTEND:{end}", 
                f"SUMMARY:{summary}", 
                f"DESCRIPTION:{desc}",
                "TRANSP:OPAQUE",
            ])
            
            # Add reminder/alarm
            ics.extend([
                "BEGIN:VALARM",
                "ACTION:DISPLAY",
                f"DESCRIPTION:Reminder (1 day before): {summary}",
                "TRIGGER:-P1D",  # 1 day before the event
                "END:VALARM"
            ])
            
            ics.append("END:VEVENT")
            
        except ValueError:
            print(f"Warning: Invalid data on {day}/{month}/{year}. Skipping.")
            continue
            
    ics.append("END:VCALENDAR")
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(ics))
    print(f"✅ Generated: {output_path}")
    
# --- Main() ---

def main():
    global image  # Needed for fallback in create_forced_grid
    parser = argparse.ArgumentParser(description='Convert trash calendar to ICS with forced 12x31 grid')
    parser.add_argument('image', help='Path to calendar image')
    parser.add_argument('--year', type=int, default=2026, help='Calendar year')
    parser.add_argument('--output', default='trash_calendar.ics', help='Output ICS file')
    parser.add_argument('--save-cells', action='store_true', help='Save cell images')
    parser.add_argument('--debug', action='store_true', help='Show debug visualization')
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        print(f"❌ Error: Could not load image: {args.image}")
        return
    
    cell_rectangles = find_grid_cell_rectangles_in_image(image)
    
    trash_ids_per_day = []
    for idx, (x, y, w, h) in enumerate(cell_rectangles):
        month = (idx % 12) + 1
        day = (idx // 12)
        
        if day == 0:
            continue  # Skip day 0 (invalid)
        
        # Crop the image using NumPy slicing (Y first, X second)
        cell_img = image[y : y+h, x : x+w]
        
        #print(f"🎨 Detecting trash badges in cell {idx} of {len(cell_rectangles)}...")
        trash_ids = detect_badges_in_cell(cell_img)
        for trash_id in trash_ids:
            print(f"On {day}/{month}/{args.year}: {trash_id}")
            
        if args.save_cells:
            os.makedirs("cells", exist_ok=True)
            cv2.imwrite(f"cells/cell_{args.year}_month{month}_day{day}_{" ".join(trash_ids)}.jpg", cell_img)
            
        trash_ids_per_day.append((day, month, trash_ids))

    generate_ics(trash_ids_per_day, args.output, args.year)

if __name__ == '__main__':
    main()