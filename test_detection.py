"""
Quick test script to verify license plate detection is working.
This script will test the installation and run a simple detection.
"""

import sys
from pathlib import Path

def test_imports():
    """Test if all required packages are installed."""
    print("Testing imports...")
    try:
        import cv2
        print("✓ OpenCV installed")
    except ImportError:
        print("✗ OpenCV not installed. Run: pip install opencv-python")
        return False
    
    try:
        import numpy as np
        print("✓ NumPy installed")
    except ImportError:
        print("✗ NumPy not installed. Run: pip install numpy")
        return False
    
    try:
        from ultralytics import YOLO
        print("✓ Ultralytics YOLO installed")
    except ImportError:
        print("✗ Ultralytics not installed. Run: pip install ultralytics")
        return False
    
    try:
        import easyocr
        print("✓ EasyOCR installed")
    except ImportError:
        print("✗ EasyOCR not installed. Run: pip install easyocr")
        return False
    
    return True

def test_yolo_model():
    """Test if YOLO model can be loaded."""
    print("\nTesting YOLO model loading...")
    try:
        from ultralytics import YOLO
        print("Loading YOLO11n model (this may take a moment on first run)...")
        model = YOLO('yolo11n.pt')
        print("✓ YOLO model loaded successfully")
        return True
    except Exception as e:
        print(f"✗ Error loading YOLO model: {e}")
        return False

def create_test_image():
    """Create a simple test image with a colored rectangle (simulating a vehicle)."""
    import cv2
    import numpy as np
    
    # Create a simple test image (640x480)
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img.fill(200)  # Light gray background
    
    # Draw a rectangle (simulating a vehicle)
    cv2.rectangle(img, (100, 150), (500, 350), (100, 100, 100), -1)
    
    # Draw a smaller rectangle (simulating a license plate)
    cv2.rectangle(img, (200, 300), (400, 330), (255, 255, 255), -1)
    cv2.putText(img, "ABC-123", (220, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    test_image_path = "test_image.jpg"
    cv2.imwrite(test_image_path, img)
    print(f"\n✓ Created test image: {test_image_path}")
    return test_image_path

def run_detection_test():
    """Run a simple detection test."""
    print("\n" + "="*50)
    print("Running detection test...")
    print("="*50)
    
    try:
        from license_plate_detector import LicensePlateDetector
        
        # Create test image
        test_image = create_test_image()
        
        # Initialize detector (without OCR for faster testing)
        print("\nInitializing detector (without OCR for quick test)...")
        detector = LicensePlateDetector(use_ocr=False)
        
        # Run detection
        print(f"\nProcessing test image: {test_image}")
        results = detector.process_image(test_image, output_path="test_output.jpg")
        
        print(f"\n✓ Detection completed!")
        print(f"  Vehicles detected: {results['vehicles_detected']}")
        print(f"  Output saved to: test_output.jpg")
        
        if Path("test_output.jpg").exists():
            print("\n✓ Test successful! Check 'test_output.jpg' to see the results.")
            return True
        else:
            print("\n✗ Output file not created")
            return False
            
    except Exception as e:
        print(f"\n✗ Error during detection: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    print("="*50)
    print("License Plate Detection - Installation Test")
    print("="*50)
    
    # Test 1: Check imports
    if not test_imports():
        print("\n❌ Import test failed. Please install missing packages:")
        print("   pip install -r requirements.txt")
        return
    
    # Test 2: Test YOLO model
    if not test_yolo_model():
        print("\n❌ YOLO model test failed.")
        return
    
    # Test 3: Run detection
    if run_detection_test():
        print("\n" + "="*50)
        print("✅ All tests passed! Your installation is working.")
        print("="*50)
        print("\nNext steps:")
        print("1. Try with your own image:")
        print("   python license_plate_detector.py --input your_image.jpg --output result.jpg")
        print("\n2. Try with OCR enabled:")
        print("   python license_plate_detector.py --input your_image.jpg --output result.jpg")
        print("   (OCR is enabled by default)")
    else:
        print("\n" + "="*50)
        print("❌ Detection test failed. Please check the error messages above.")
        print("="*50)

if __name__ == '__main__':
    main()

