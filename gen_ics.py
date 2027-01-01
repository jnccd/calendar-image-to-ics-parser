#!/usr/bin/env python3
"""
Trash Calendar to ICS Parser

Detects the calendar grid, recognizes trash type badges by color, and writes
an ICS file importable into any calendar application.

Modules (in the trash_calendar/ package):
    grid.py        - calendar grid detection (Hough lines -> cell rectangles)
    badges.py      - trash type badge detection (color thresholding)
    ics_writer.py  - ICS calendar file generation

Usage:
    python gen_ics.py calendar.png [--year 2026] [--output out.ics]
                                   [--save-cells] [--debug]
"""
import argparse
import os

import cv2

from trash_calendar.grid import find_grid_cell_rectangles
from trash_calendar.badges import detect_badges_in_cell
from trash_calendar.ics_writer import generate_ics

CELLS_DIR = "cells"


def main():
    parser = argparse.ArgumentParser(
        description='Convert trash calendar image to ICS using a 12x31 grid')
    parser.add_argument('image', help='Path to calendar image')
    parser.add_argument('--year', type=int, default=2026, help='Calendar year')
    parser.add_argument('--output', default='trash_calendar.ics', help='Output ICS file')
    parser.add_argument('--save-cells', action='store_true',
                        help=f'Save individual cell images to {CELLS_DIR}/')
    parser.add_argument('--debug', action='store_true',
                        help='Save detection debug images to debug_output/')
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        print(f"Error: Could not load image: {args.image}")
        return

    cell_rectangles = find_grid_cell_rectangles(image, debug=args.debug)

    trash_ids_per_day = []
    for idx, (x, y, w, h) in enumerate(cell_rectangles):
        month = (idx % 12) + 1
        day = idx // 12
        if day == 0:
            continue  # row 0 is the month header row, not a day

        cell_img = image[y:y + h, x:x + w]
        trash_ids = detect_badges_in_cell(cell_img)

        for trash_id in trash_ids:
            print(f"On {day}/{month}/{args.year}: {trash_id}")

        if args.save_cells:
            os.makedirs(CELLS_DIR, exist_ok=True)
            labels = "_".join(trash_ids) if trash_ids else "empty"
            cv2.imwrite(f"{CELLS_DIR}/cell_{args.year}_month{month}_day{day}_{labels}.jpg",
                        cell_img)

        trash_ids_per_day.append((day, month, trash_ids))

    generate_ics(trash_ids_per_day, args.output, args.year)


if __name__ == '__main__':
    main()