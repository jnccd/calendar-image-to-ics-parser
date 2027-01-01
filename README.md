# Calendar Image to ICS Parser

Convert trash collection calendar images into ICS calendar format that can be imported into any calendar application.

This tool automatically detects grid cells in a calendar image, identifies colored trash type badges, and generates an ICS file with calendar events for scheduled trash collection days.

## Features

- **Automatic Grid Detection**: Uses Hough line detection to identify the 12×31 calendar grid
- **Color-Based Badge Recognition**: Detects 6 trash types by HSV color ranges
- **ICS Generation**: Creates calendar events with reminders (1 day before)
- **Debug Output**: Optional intermediate image exports for troubleshooting
- **Cell Export**: Optionally saves individual cell images for inspection

## Supported Trash Types

| Code | Type                    | German           |
| ---- | ----------------------- | ---------------- |
| G    | Yellow Sack (Packaging) | Gelber Sack Müll |
| B    | Organic Waste           | Biomüll          |
| R2   | Residual Waste          | Restmüll         |
| P    | Paper                   | Papiermüll       |
| S    | Special Waste           | Sondermüll       |
| GA   | Garden Waste            | Gartenabfälle    |

## Project Structure

| File                        | Purpose                                            |
| --------------------------- | -------------------------------------------------- |
| `gen_ics.py`                | CLI entry point: parses args, iterates cells       |
| `trash_calendar/grid.py`    | Calendar grid detection (Hough lines → cell rects) |
| `trash_calendar/badges.py`  | Trash type colors and badge detection              |
| `trash_calendar/ics_writer.py` | ICS calendar file generation                    |
| `debug.py`                  | Standalone diagnostic tool for feature detection   |

## Installation

### Requirements

- Python 3.7+
- OpenCV (`cv2`)
- NumPy

### Setup

```bash
pip install opencv-python numpy
```

## Usage

### Basic Usage

```bash
python gen_ics.py your_calendar.jpg
```

This creates `trash_calendar.ics` in the current directory.

### Advanced Options

```bash
python gen_ics.py calendar.jpg \
  --year 2026 \
  --output my_calendar.ics \
  --save-cells \
  --debug
```

#### Arguments

- `image` (required): Path to the trash calendar image
- `--year` (optional): Calendar year (default: 2026)
- `--output` (optional): Output ICS filename (default: `trash_calendar.ics`)
- `--save-cells`: Export individual cell images to `cells/` directory
- `--debug`: Show intermediate detection results in `debug_output/`

## How It Works

### 1. Grid Detection

The tool uses the following process to detect the calendar grid:

1. Convert image to grayscale
2. Apply adaptive thresholding to isolate grid lines
3. Use morphological operations to clean up the result
4. Detect lines using Hough Line Transform
5. Separate lines into horizontal and vertical groups
6. Cluster coordinates to identify grid intersections
7. Generate rectangles for each cell

**Key Parameters:**

- `angle_tol`: 7° tolerance for line angle (strict filtering)
- `min_cluster_dist`: 50% of average cell size
- Minimum line length: 20% of image dimension

### 2. Badge Detection

For each detected grid cell:

1. Extract the cell region from the original image
2. Apply HSV color masking for each trash type
3. Count pixels matching each color threshold
4. Identify trash types present in the cell

**Color Ranges (HSV):**

- **Yellow Sack (G)**: H: 50-120, S: 150-230, V: 200-255
- **Organic (B)**: H: 20-90, S: 50-150, V: 120-210
- **Residual (R2)**: H: 0-50, S: 0-50, V: 0-50
- **Paper (P)**: H: 120-255, S: 70-130, V: 30-100
- **Special (S)**: H: 60-100, S: 70-120, V: 190-255
- **Garden (GA)**: H: 50-110, S: 160-255, V: 60-140

### 3. ICS Generation

Creates calendar events with:

- **Event Time**: 6:00 AM - 7:00 AM on collection day
- **Summary**: German trash type names (e.g., "Biomüll und Papiermüll")
- **Alarm**: 1-day reminder before event
- **Timezone**: Europe/Berlin (configurable)

## Output

### trash_calendar.ics

A standard ICS file that can be imported into:

- Google Calendar
- Outlook
- Apple Calendar
- Nextcloud
- Any calendar application supporting iCal format

### Debug Output

When using `--debug`, creates `debug_output/` with:

- `01_original.jpg` - Original image
- `02_grayscale.jpg` - Grayscale conversion
- `03_adaptive_threshold.jpg` - Binary threshold
- `13_all_contours.jpg` - All detected contours
- `14_large_contours.jpg` - Filtered large contours
- `112_morph_edges.jpg` - Morphological edges
- `116_final_grid_cells.jpg` - Final detected grid with colored rectangles

### Cell Export

When using `--save-cells`, individual cells are saved to `cells/`:

```
cells/cell_2026_month1_day5_G_P.jpg
cells/cell_2026_month2_day10_B.jpg
```

## Troubleshooting

### No Grid Detected

- Ensure the image has clear grid lines
- Try adjusting color ranges if using a different calendar style
- Enable `--debug` to see intermediate results

### Incorrect Badge Detection

The color ranges may need adjustment for your calendar. Edit `TRASH_COLORS` in `gen_ics.py`:

```python
TRASH_COLORS = {
    'G':  {'name': 'Gelber Sack Müll', 'lower': (50, 150, 200), 'upper': (120, 230, 255), 'thres': 100},
    # ... adjust lower/upper HSV ranges
}
```

Use OpenCV's color picker or debug output to determine correct ranges.

### Some Days Missing Events

Check the debug output to verify:

1. All grid cells were detected
2. Badge colors are correctly matched
3. No cells have area < 5 pixels

## Example Workflow

```bash
# First run with debug to verify grid detection
python gen_ics.py my_calendar.jpg --debug

# Review debug_output/116_final_grid_cells.jpg

# If satisfied, generate the calendar
python gen_ics.py my_calendar.jpg --save-cells --output my_trash_calendar.ics

# Import the ICS file into your calendar application
```

## License

MIT

## Author

[jnccd](https://github.com/jnccd)

## Repository

[calendar-image-to-ics-parser](https://github.com/jnccd/calendar-image-to-ics-parser)
