# License Plate Detection using Ultralytics YOLO11

This project implements Automatic Number Plate Recognition (ANPR) using Ultralytics YOLO11 for detecting and recognizing license plates in images and videos.

## Features

- **Vehicle Detection**: Uses YOLO11 to detect vehicles in images/videos
- **License Plate Recognition**: Extracts license plate regions and uses OCR to read plate text
- **Real-time Processing**: Supports both image and video processing
- **EasyOCR Integration**: Automatic text recognition from detected plates

## Installation

1. Install the required dependencies:

```bash
pip install -r requirements.txt
```

2. The script will automatically download YOLO11n model on first run.

## Usage

### Basic Image Processing

```bash
python license_plate_detector.py --input path/to/image.jpg --output output.jpg
```

### Video Processing

```bash
python license_plate_detector.py --input path/to/video.mp4 --output output.mp4 --preview
```

### Using a Custom Trained Model

If you have a custom-trained YOLO model specifically for license plate detection:

```bash
python license_plate_detector.py --input image.jpg --model path/to/custom_model.pt --output output.jpg
```

### Disable OCR (Detection Only)

```bash
python license_plate_detector.py --input image.jpg --no-ocr --output output.jpg
```

## Command Line Arguments

- `--input`: Path to input image or video (required)
- `--output`: Path to save annotated output (optional)
- `--model`: Path to custom YOLO model file (optional)
- `--no-ocr`: Disable OCR text recognition
- `--preview`: Show real-time preview window (video only)

## How It Works

1. **Vehicle Detection**: The YOLO11 model detects vehicles (cars, trucks, buses, motorcycles) in the input
2. **Plate Region Extraction**: The system extracts the lower portion of detected vehicles where license plates are typically located
3. **OCR Processing**: EasyOCR reads the text from the extracted plate regions
4. **Visualization**: Results are drawn on the image/video with bounding boxes and detected text

## Custom Training for License Plate Detection

For better accuracy, you can train a custom YOLO11 model specifically for license plate detection:

1. **Prepare Dataset**: Collect images with license plates and annotate them using tools like:
   - LabelImg
   - Roboflow
   - Ultralytics HUB

2. **Train Model**:
```python
from ultralytics import YOLO

# Load a base model
model = YOLO('yolo11n.pt')

# Train on your dataset
model.train(data='path/to/dataset.yaml', epochs=100, imgsz=640)
```

3. **Use Custom Model**:
```bash
python license_plate_detector.py --input image.jpg --model runs/detect/train/weights/best.pt
```

## Example Output

The script will:
- Detect vehicles in the image/video
- Extract license plate regions
- Read plate text using OCR
- Display results with bounding boxes and text labels

## Notes

- The default model (YOLO11n) detects vehicles, not license plates directly. For production use, train a custom model on license plate datasets.
- OCR accuracy depends on image quality, lighting, and plate visibility.
- Processing speed depends on hardware (GPU recommended for faster processing).

## Resources

- [Ultralytics YOLO11 Documentation](https://docs.ultralytics.com/)
- [EasyOCR Documentation](https://github.com/JaidedAI/EasyOCR)
- [YOLO Vision 2024](https://ultralytics.com/)

## License

This project uses Ultralytics YOLO11, which is licensed under AGPL-3.0.

