#!/usr/bin/env python3
"""
Feature Detection Diagnostic Tool (Fixed)
Saves Canny edges, Hough lines, Harris corners, and Shi-Tomasi corners as separate images.
Usage: python debug_feature_detection.py your_calendar.jpg
"""
import random
import cv2
import numpy as np
import argparse
import os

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

def save_debug_images(image, output_dir="debug_output"):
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

    # 4. Canny Edge Detection (multiple thresholds)
    canny_edges = []
    for i, (low, high) in enumerate([(70, 200), (30, 100), (50, 150), (min_image_dim / 15, min_image_dim / 2)]):
        edges = cv2.Canny(gray, low, high, apertureSize=3)
        canny_edges.append(edges)
        cv2.imwrite(f"{output_dir}/04_canny_{low}_{high}.jpg", edges)

    # 5. Hough Lines (multiple parameter sets)
    edges = canny_edges[0]
    for threshold, min_length, max_gap in [(10, 100, 10), (20, 50, 20), (5, 30, 30)]:
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=threshold,
                              minLineLength=min_length, maxLineGap=max_gap)
        hough_img = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line.flatten()
                cv2.line(hough_img, (x1, y1), (x2, y2), (0, 0, 255), 1)
        cv2.imwrite(f"{output_dir}/05_hough_th{threshold}_ml{min_length}_mg{max_gap}.jpg", hough_img)

    # 6. Hough Lines - Vertical Only (red)
    hough_vert = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hough_vert = cv2.cvtColor(hough_vert, cv2.COLOR_GRAY2BGR)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=10, minLineLength=height//2, maxLineGap=20)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line.flatten()
            if abs(x1 - x2) < 10:  # Vertical
                cv2.line(hough_vert, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.imwrite(f"{output_dir}/06_hough_vertical.jpg", hough_vert)

    # 7. Hough Lines - Horizontal Only (red)
    hough_horiz = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hough_horiz = cv2.cvtColor(hough_horiz, cv2.COLOR_GRAY2BGR)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=10, minLineLength=width//2, maxLineGap=20)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line.flatten()
            if abs(y1 - y2) < 10:  # Horizontal
                cv2.line(hough_horiz, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.imwrite(f"{output_dir}/07_hough_horizontal.jpg", hough_horiz)

    # 8. Harris Corner Detection
    gray_float = np.float32(gray)
    harris = cv2.cornerHarris(gray_float, blockSize=2, ksize=3, k=0.08)
    harris_dilated = cv2.dilate(harris, None)
    harris_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    harris_img[harris_dilated > 0.01 * harris_dilated.max()] = [0, 0, 255]
    cv2.imwrite(f"{output_dir}/08_harris_corners.jpg", harris_img)

    # 9. Shi-Tomasi Corner Detection
    corners = cv2.goodFeaturesToTrack(gray_float, maxCorners=500, qualityLevel=0.01, minDistance=10)
    shi_tomasi_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if corners is not None:
        for corner in corners:
            x, y = corner.ravel()
            cv2.circle(shi_tomasi_img, (int(x), int(y)), 3, (0, 0, 255), -1)
    cv2.imwrite(f"{output_dir}/09_shi_tomasi_corners.jpg", shi_tomasi_img)

    # 10. Sobel Edge Detection
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
    sobelx = np.uint8(np.absolute(sobelx))
    sobely = np.uint8(np.absolute(sobely))
    sobel_combined = cv2.bitwise_or(sobelx, sobely)
    cv2.imwrite(f"{output_dir}/10_sobel_edges.jpg", sobel_combined)

    # 11. Laplacian Edge Detection
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    laplacian = np.uint8(np.absolute(laplacian))
    cv2.imwrite(f"{output_dir}/11_laplacian_edges.jpg", laplacian)

    # 12. Morphological Edge Detection
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    morph_edges = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel)  # <-- FIXED: Added kernel
    cv2.imwrite(f"{output_dir}/12_morph_edges.jpg", morph_edges)
    
    # for threshold, min_length, max_gap in [(10, 100, 10)]:
    #     lines = cv2.HoughLinesP(morph_edges, 1, np.pi/180, threshold=threshold,
    #                           minLineLength=min_length, maxLineGap=max_gap)
    #     hough_img = cv2.cvtColor(morph_edges, cv2.COLOR_GRAY2BGR)
    #     if lines is not None:
    #         for line in lines:
    #             x1, y1, x2, y2 = line.flatten()
    #             cv2.line(hough_img, (x1, y1), (x2, y2), (0, 0, 255), 1)
    #     cv2.imwrite(f"{output_dir}/05_morph_hough_th{threshold}_ml{min_length}_mg{max_gap}.jpg", hough_img)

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
    
    (low, high) = (70, 200)
    edges = cv2.Canny(large_contour_only_img, low, high, apertureSize=3)
    canny_edges.append(edges)
    cv2.imwrite(f"{output_dir}/104_canny_{low}_{high}.jpg", edges)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    morph_edges = cv2.morphologyEx(large_contour_only_img, cv2.MORPH_GRADIENT, kernel)  # <-- FIXED: Added kernel
    cv2.imwrite(f"{output_dir}/112_morph_edges.jpg", morph_edges)

    # 15. Grid Lines Overlay (best attempt)
    white_img = np.full_like(gray, 255)
    final_grid = image.copy()
    for threshold, min_length, max_gap in [(10, 100, 10), (20, 50, 20), (5, 30, 30)]:
        lines = cv2.HoughLinesP(morph_edges, 1, np.pi/180, threshold=threshold, minLineLength=min_length, maxLineGap=max_gap)
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line.flatten()
                length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
                if length > min_image_dim / 4:  # Long lines only
                    cv2.line(final_grid, (x1, y1), (x2, y2), (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)), 1)
                    cv2.line(white_img, (x1, y1), (x2, y2), (0), 2)
        cv2.imwrite(f"{output_dir}/115_grid_lines_overlay_th{threshold}_ml{min_length}_mg{max_gap}.jpg", final_grid)
        cv2.imwrite(f"{output_dir}/115_grid_lines_th{threshold}_ml{min_length}_mg{max_gap}.jpg", white_img)
        
    rectangles = merge_hough_lines_to_grid(image, morph_edges, output_dir)
    print(f"Found {len(rectangles)} grid cells.")

    print(f"✅ Debug images saved to: {os.path.abspath(output_dir)}")
    print("   Files:")
    for i, f in enumerate(sorted(os.listdir(output_dir)), 1):
        print(f"   {i}. {f}")

def main():
    parser = argparse.ArgumentParser(description='Generate feature detection debug images')
    parser.add_argument('image', help='Path to calendar image')
    parser.add_argument('--output', default='debug_output', help='Output directory')
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        print(f"❌ Error: Could not load image: {args.image}")
        return

    save_debug_images(image, args.output)

if __name__ == '__main__':
    main()