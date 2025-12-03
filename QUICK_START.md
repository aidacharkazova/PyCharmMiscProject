# Quick Start Guide - License Plate Detection

## Step 1: Install Dependencies

Open your terminal in the project directory and run:

```bash
pip install -r requirements.txt
```

**Note:** This will install:
- Ultralytics YOLO11
- OpenCV
- EasyOCR
- PyTorch
- Other dependencies

The first time you run it, YOLO will automatically download the model (~6MB).

## Step 2: Run the Test Script

To verify everything is working:

```bash
python test_detection.py
```

This will:
- ✓ Check if all packages are installed
- ✓ Test YOLO model loading
- ✓ Create a test image and run detection
- ✓ Show you the results

## Step 3: Test with Your Own Image

Once the test passes, try with your own image:

```bash
python license_plate_detector.py --input path/to/your/image.jpg --output result.jpg
```

**Example:**
```bash
python license_plate_detector.py --input car_photo.jpg --output detected.jpg
```

## Step 4: Test with Video (Optional)

```bash
python license_plate_detector.py --input video.mp4 --output output.mp4 --preview
```

The `--preview` flag shows a real-time window (press 'q' to quit).

## Common Issues & Solutions

### Issue: "Module not found"
**Solution:** Make sure you're in the project directory and have installed requirements:
```bash
pip install -r requirements.txt
```

### Issue: "CUDA out of memory" or slow processing
**Solution:** The script uses CPU by default. If you have a GPU, EasyOCR will use it automatically. For YOLO, you can specify device:
- Edit `license_plate_detector.py` and change device in model initialization
- Or use a smaller model: `YOLO('yolo11n.pt')` (nano - smallest)

### Issue: OCR is slow on first run
**Solution:** EasyOCR downloads language models on first run. This is normal and only happens once.

### Issue: No vehicles detected
**Solution:** 
- Make sure your image contains vehicles (cars, trucks, buses, motorcycles)
- Try adjusting confidence threshold in the code (default is 0.25)
- The default model detects vehicles, not license plates directly

## Quick Test Commands

```bash
# 1. Test installation
python test_detection.py

# 2. Test with image (no OCR - faster)
python license_plate_detector.py --input image.jpg --output result.jpg --no-ocr

# 3. Test with image (with OCR - slower but reads text)
python license_plate_detector.py --input image.jpg --output result.jpg

# 4. Test with video
python license_plate_detector.py --input video.mp4 --output output.mp4
```

## What to Expect

1. **First run:** Downloads will happen (YOLO model, EasyOCR models)
2. **Processing time:** 
   - Image: 2-5 seconds (without OCR), 5-15 seconds (with OCR)
   - Video: Depends on length and FPS
3. **Output:** An image/video with green bounding boxes around detected vehicles

## Next Steps

For better accuracy with license plates specifically:
1. Train a custom model using `train_license_plate_model.py`
2. Use a license plate dataset (available on Roboflow, Kaggle, etc.)
3. See `README.md` for detailed training instructions
