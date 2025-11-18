# Qwen-VL Dataset Labeler

Automatic fabric defect detection and YOLO dataset generation using Alibaba Cloud's Qwen3-VL vision-language model.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![OpenAI](https://img.shields.io/badge/API-OpenAI_Compatible-green)
![YOLO](https://img.shields.io/badge/Format-YOLO_v11-orange)

## Features

- **Automatic Defect Detection**: Leverages Qwen3-VL for intelligent fabric defect detection
- **YOLO Dataset Generation**: Creates production-ready YOLO format datasets
- **Interactive Review**: OpenCV-based dataset visualization and quality control
- **Comprehensive Logging**: Detailed tracking of all processing steps
- **Configurable Pipeline**: Flexible configuration for prompts, thresholds, and classes

## Detected Defect Types

1. **Manchas** (Stains): Dark or light areas contrasting with fabric
2. **Hilos Cortados** (Cut Threads): Interruptions in weaving pattern
3. **Variación de Color** (Color Variation): Abnormal tone changes
4. **Imperfecciones** (Imperfections): Irregularities in fabric structure

---

## Table of Contents

- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Workflow](#workflow)
- [Troubleshooting](#troubleshooting)
- [Technical Details](#technical-details)

---

## Installation

### Prerequisites

- Python 3.9 or higher
- Alibaba Cloud DashScope API key
- Windows/Linux/macOS

### Step 1: Clone or Download

```bash
git clone <repository-url>
cd qwen-vl-dataset-labeler
```

### Step 2: Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure API Key

1. Copy the example environment file:
   ```bash
   copy .env.example .env   # Windows
   cp .env.example .env     # Linux/Mac
   ```

2. Edit `.env` and add your API key:
   ```bash
   DASHSCOPE_API_KEY=sk-your-actual-api-key-here
   DASHSCOPE_REGION=singapore
   QWEN_MODEL=qwen3-vl-plus
   ```

3. Get your API key from [Alibaba Cloud Model Studio](https://www.alibabacloud.com/help/en/model-studio)

---

## Configuration

### Environment Variables (`.env`)

```bash
# Required
DASHSCOPE_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

# Optional (defaults shown)
DASHSCOPE_REGION=singapore        # or "beijing"
QWEN_MODEL=qwen3-vl-plus         # or "qwen3-vl-flash" (cheaper)
```

### Configuration Files

- **`config/prompts.yaml`**: Detection prompts for Qwen-VL (customizable)
- **`config/visualization.yaml`**: Colors and display settings for review tool
- **`src/config.py`**: Main configuration (thresholds, paths, class mappings)

### Key Settings in `src/config.py`

```python
CONFIDENCE_THRESHOLD = 0.6   # Minimum confidence to include detection
TRAIN_VAL_SPLIT = 0.8        # 80% train, 20% validation
MIN_BOX_SIZE = 0.001         # Minimum normalized box area
MAX_BOX_SIZE = 0.9           # Maximum normalized box area
RATE_LIMIT_DELAY = 1.0       # Seconds between API calls
```

---

## Usage

### Complete Workflow

```bash
# Step 1: Place your images in images_raw/

# Step 2: Run the labeling pipeline
python src/main.py

# Step 3: Review the dataset interactively
python src/review_dataset.py

# Step 4 (optional): Train YOLO model
yolo detect train data=dataset_labeled/dataset.yaml model=yolo11n.pt epochs=100
```

### Main Pipeline (`main.py`)

Basic usage:
```bash
python src/main.py
```

Advanced options:
```bash
# Process with custom confidence threshold
python src/main.py --confidence 0.7

# Use longer delay to avoid rate limits
python src/main.py --delay 2.0

# Test with limited images
python src/main.py --limit 5 --dry-run

# Verbose logging for debugging
python src/main.py --verbose

# Custom input/output directories
python src/main.py --input path/to/images --output path/to/output
```

**Command-line Arguments:**

| Argument | Short | Default | Description |
|----------|-------|---------|-------------|
| `--input` | `-i` | `images_raw` | Input directory with images |
| `--output` | `-o` | `dataset_labeled` | Output directory for dataset |
| `--confidence` | `-c` | `0.6` | Minimum confidence threshold |
| `--delay` | `-d` | `1.0` | Delay between API calls (seconds) |
| `--verbose` | `-v` | - | Enable verbose logging |
| `--dry-run` | - | - | Run without creating dataset |
| `--limit` | - | - | Limit number of images to process |

### Dataset Reviewer (`review_dataset.py`)

Interactive mode:
```bash
python src/review_dataset.py
```

**Keyboard Controls:**
- `→` / `←` : Next/Previous image
- `↑` / `↓` : Increase/Decrease brightness
- `0-9` : Filter by class ID
- `A` : Show all classes (remove filter)
- `S` : Save current annotated image
- `T` : Switch to train split
- `V` : Switch to validation split
- `ESC` / `Q` : Quit

Export mode:
```bash
# Export all annotated images
python src/review_dataset.py --export-only

# Show statistics only
python src/review_dataset.py --stats-only

# Custom output directory
python src/review_dataset.py --export-only --output my_review/
```

---

## Project Structure

```
qwen-vl-dataset-labeler/
│
├── images_raw/                 # INPUT: Your raw images
│   ├── cam1__xxx.jpg
│   └── ...
│
├── dataset_labeled/            # OUTPUT: YOLO dataset
│   ├── images/
│   │   ├── train/             # 80% of images
│   │   └── val/               # 20% of images
│   ├── labels/
│   │   ├── train/             # YOLO format labels
│   │   └── val/
│   ├── dataset.yaml           # YOLO configuration
│   └── annotations_log.json   # Processing log
│
├── dataset_review/             # OUTPUT: Review materials
│   ├── annotated_images/      # Exported annotated images
│   └── review_log.json
│
├── src/                        # Source code
│   ├── main.py                # Main pipeline
│   ├── qwen_detector.py       # Qwen-VL API integration
│   ├── dataset_builder.py     # YOLO dataset builder
│   ├── coordinate_utils.py    # Coordinate conversion
│   ├── visualizer.py          # Visualization utilities
│   ├── review_dataset.py      # Interactive reviewer
│   └── config.py              # Configuration
│
├── config/                     # Configuration files
│   ├── prompts.yaml           # Detection prompts
│   └── visualization.yaml     # Display settings
│
├── logs/                       # Execution logs
│   └── labeling_*.log
│
├── requirements.txt            # Python dependencies
├── .env                        # API keys (DO NOT COMMIT)
├── .env.example               # Template
├── .gitignore
├── README.md                  # This file
└── CLAUDE.md                  # Technical specification
```

---

## Workflow

### 1. Detection Phase

The pipeline processes each image:

1. **Load Image**: Read from `images_raw/`
2. **Detect Defects**: Send to Qwen3-VL API with detection prompt
3. **Parse Response**: Extract defects in JSON format
4. **Filter Confidence**: Keep only detections above threshold
5. **Convert Coordinates**: Transform from Qwen format [0,1000] to YOLO [0,1]
6. **Validate Boxes**: Check size limits and ranges

### 2. Dataset Building Phase

For each image with valid detections:

1. **Assign Split**: Randomly assign to train (80%) or val (20%)
2. **Copy Image**: Copy to appropriate split directory
3. **Generate Label**: Create YOLO format `.txt` file
4. **Update Log**: Record processing details

### 3. Finalization

1. **Generate `dataset.yaml`**: YOLO configuration file
2. **Save Log**: Create `annotations_log.json` with statistics
3. **Print Summary**: Display class distribution and metrics

### 4. Review (Optional)

Use the interactive reviewer to:
- Visually inspect annotations
- Verify bounding box accuracy
- Check for false positives/negatives
- Export annotated images for documentation

---

## Output Format

### YOLO Label Format

Each `.txt` file contains one line per object:

```
class_id x_center y_center width height
```

All values are normalized to [0, 1]. Example:

```
0 0.524 0.376 0.284 0.418
2 0.735 0.298 0.193 0.337
```

### `dataset.yaml` Format

```yaml
path: C:/path/to/qwen-vl-dataset-labeler/dataset_labeled
train: images/train
val: images/val

nc: 4
names:
  0: mancha
  1: hilo_cortado
  2: variacion_color
  3: imperfeccion
```

### `annotations_log.json`

Comprehensive JSON log with:
- Metadata (model, timestamp, configuration)
- Statistics (total images, class distribution, average confidence)
- Per-image details (detections, coordinates, processing time)
- Errors encountered

---

## Troubleshooting

### Common Issues

#### "Invalid API key"

**Solution**: Check your `.env` file:
```bash
# Verify the API key is set correctly
cat .env

# Should show:
# DASHSCOPE_API_KEY=sk-actual-key-here (not sk-xxx...)
```

Get a new key from: https://www.alibabacloud.com/help/en/model-studio

#### "Rate limit exceeded"

**Solution**: Increase the delay between API calls:
```bash
python src/main.py --delay 2.0
```

Or edit `src/config.py`:
```python
RATE_LIMIT_DELAY = 2.0  # Increase from 1.0 to 2.0
```

#### "No images found"

**Solution**:
1. Verify images are in `images_raw/` directory
2. Check file extensions (must be `.jpg`, `.jpeg`, `.png`, or `.bmp`)
3. Ensure files are not corrupted

#### Bounding boxes look incorrect

**Solution**: This could be due to:
1. Coordinate conversion issues - check `src/coordinate_utils.py`
2. Image aspect ratio - ensure original images aren't distorted
3. Model confusion - try adjusting the prompt in `config/prompts.yaml`

#### Too many false positives

**Solution**: Increase confidence threshold:
```bash
python src/main.py --confidence 0.75
```

Or edit `src/config.py`:
```python
CONFIDENCE_THRESHOLD = 0.75  # Increase from 0.6
```

#### Not detecting small defects

**Solution**: Use the sensitive prompt variant in `config/prompts.yaml`:
```python
# In src/qwen_detector.py, change:
prompts.get("detection_prompt_sensitive", "")
```

### Viewing Logs

```bash
# View latest log
tail -f logs/labeling_*.log    # Linux/Mac
type logs\labeling_*.log       # Windows

# Search for errors
grep ERROR logs/*.log           # Linux/Mac
findstr ERROR logs\*.log        # Windows
```

---

## Technical Details

### Qwen-VL API Integration

- **Endpoint**: OpenAI-compatible interface at DashScope
- **Input Format**: Base64-encoded images with text prompt
- **Output Format**: JSON with bounding boxes in [0, 1000] range
- **Authentication**: Bearer token (API key)

### Coordinate Conversion

```
Qwen-VL:  [x_min, y_min, x_max, y_max] in range [0, 1000]
                        ↓ CONVERSION
YOLO:     class x_center y_center width height in range [0, 1]
```

**Conversion formulas:**
```python
x_center = ((x_min + x_max) / 2) / 1000
y_center = ((y_min + y_max) / 2) / 1000
width = (x_max - x_min) / 1000
height = (y_max - y_min) / 1000
```

### Quality Filters

1. **Confidence threshold**: Filters detections by model confidence
2. **Box size filters**: Removes boxes that are too small or too large
3. **Coordinate validation**: Ensures all coordinates are within valid ranges

---

## Training YOLO Model

After generating the dataset, train a YOLO model:

```bash
# Install ultralytics if not already installed
pip install ultralytics

# Train with default parameters
yolo detect train data=dataset_labeled/dataset.yaml model=yolo11n.pt epochs=100

# Train with custom parameters
yolo detect train \
    data=dataset_labeled/dataset.yaml \
    model=yolo11n.pt \
    epochs=100 \
    imgsz=640 \
    batch=16 \
    name=fabric_defects_v1
```

**Model size options:**
- `yolo11n.pt`: Nano (fastest, least accurate)
- `yolo11s.pt`: Small
- `yolo11m.pt`: Medium
- `yolo11l.pt`: Large
- `yolo11x.pt`: Extra Large (slowest, most accurate)

---

## Cost Estimation

**Qwen3-VL-Plus pricing** (approximate):
- ~$0.015 per 1000 tokens (input)
- Image processing: ~1000-2000 tokens per image
- **Estimated cost**: $0.015-$0.03 per image

**Cost reduction tips:**
1. Use `qwen3-vl-flash` model (cheaper, faster)
2. Process images in batches
3. Use `--limit` flag for testing
4. Implement caching for repeated runs

---

## Contributing

For technical details and architecture, see `CLAUDE.md`.

---

## License

This project uses:
- **Qwen-VL**: Alibaba Cloud (via API)
- **Ultralytics YOLO**: AGPL-3.0 License
- **OpenCV**: Apache License 2.0

---

## Support

For issues or questions:
1. Check this README
2. Review `CLAUDE.md` for technical details
3. Check logs in `logs/` directory
4. Verify configuration in `.env` and `config/`

---

**Version**: 1.0.0
**Last Updated**: 2025-11-18
**Author**: Claude Code Assistant
