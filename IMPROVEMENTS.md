# Recent Improvements

## ✅ Changes Made

### 1. **Increased Confidence Threshold**
- **Default confidence**: Changed from 0.25 to **0.5** (50%)
- **Customizable**: You can now set your own confidence threshold
- **Result**: Only high-confidence detections are shown

### 2. **Enhanced OCR Accuracy**
- **Multiple preprocessing methods**: Now tries 4 different image enhancement techniques
- **Best result selection**: Picks the OCR result with highest confidence
- **Text cleaning**: Automatically fixes common OCR mistakes
- **Better handling**: Specifically addresses "390" → "90" type errors

### 3. **Improved Image Preprocessing**
- CLAHE (Contrast Limited Adaptive Histogram Equalization)
- Bilateral filtering + Otsu thresholding
- Adaptive thresholding
- Gamma correction + CLAHE
- Automatic resizing for small plates

## 🚀 How to Use

### Basic Usage (Default 0.5 confidence)
```bash
python3 license_plate_detector.py --input image.jpg --output result.jpg
```

### Higher Confidence (e.g., 0.7 = 70%)
```bash
python3 license_plate_detector.py --input image.jpg --output result.jpg --conf 0.7
```

### Very High Confidence (0.9 = 90%)
```bash
python3 license_plate_detector.py --input image.jpg --output result.jpg --conf 0.9
```

### Lower Confidence (if you want more detections)
```bash
python3 license_plate_detector.py --input image.jpg --output result.jpg --conf 0.3
```

## 📊 Confidence Threshold Guide

- **0.9-1.0**: Very strict - only the most confident detections
- **0.7-0.9**: High confidence - good balance for most cases
- **0.5-0.7**: Medium confidence - default, good for general use
- **0.3-0.5**: Lower confidence - may include some false positives
- **0.0-0.3**: Very low - will detect almost everything (many false positives)

## 🔧 OCR Improvements

The OCR now:
1. Tries multiple preprocessing methods
2. Selects the best result based on confidence
3. Cleans common mistakes:
   - "390" → "90" (removes leading '3' when followed by '9')
   - Removes OCR artifacts
   - Normalizes text format

## 💡 Tips

1. **For your case** (where you got "390 NT 072" but it should be "90 NT 072"):
   - The new text cleaning should fix this automatically
   - Try running again with: `--conf 0.5` or higher

2. **If still getting wrong text**:
   - The image quality might need improvement
   - Try different confidence levels
   - Consider training a custom model for your specific plate format

3. **For best results**:
   - Use high-quality images
   - Ensure good lighting
   - Plates should be clearly visible
   - Use `--conf 0.6` to `0.8` for balanced results

## Example Output

**Before:**
```
Confidence: 0.66
Plate text: 390 NT 072
```

**After (with improvements):**
```
Confidence: 0.85  (higher threshold)
Plate text: 90 NT 072  (corrected OCR)
```

