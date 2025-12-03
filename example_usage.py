"""
Example usage of the License Plate Detector
This script demonstrates how to use the LicensePlateDetector class programmatically.
"""

from license_plate_detector import LicensePlateDetector
from pathlib import Path


def example_image_detection():
    """Example: Detect license plates in an image."""
    print("=" * 50)
    print("Example 1: Image Detection")
    print("=" * 50)
    
    # Initialize detector
    detector = LicensePlateDetector(use_ocr=True)
    
    # Process an image (replace with your image path)
    image_path = "path/to/your/image.jpg"
    
    if Path(image_path).exists():
        results = detector.process_image(image_path, output_path="output_detected.jpg")
        
        print(f"\nDetection Results:")
        print(f"Vehicles detected: {results['vehicles_detected']}")
        for i, plate in enumerate(results['license_plates']):
            print(f"\nVehicle {i+1}:")
            print(f"  Confidence: {plate['confidence']:.2%}")
            if plate['plate_text']:
                print(f"  License Plate: {plate['plate_text']}")
    else:
        print(f"Image not found: {image_path}")
        print("Please update the image_path variable with a valid image path.")


def example_video_detection():
    """Example: Detect license plates in a video."""
    print("\n" + "=" * 50)
    print("Example 2: Video Detection")
    print("=" * 50)
    
    # Initialize detector
    detector = LicensePlateDetector(use_ocr=True)
    
    # Process a video (replace with your video path)
    video_path = "path/to/your/video.mp4"
    
    if Path(video_path).exists():
        detector.process_video(
            video_path,
            output_path="output_detected.mp4",
            show_preview=False  # Set to True to see real-time preview
        )
        print("\nVideo processing completed!")
    else:
        print(f"Video not found: {video_path}")
        print("Please update the video_path variable with a valid video path.")


def example_custom_model():
    """Example: Using a custom-trained model."""
    print("\n" + "=" * 50)
    print("Example 3: Custom Model")
    print("=" * 50)
    
    # Initialize detector with custom model
    custom_model_path = "runs/detect/license_plate_detection/weights/best.pt"
    
    if Path(custom_model_path).exists():
        detector = LicensePlateDetector(model_path=custom_model_path, use_ocr=True)
        
        image_path = "path/to/your/image.jpg"
        if Path(image_path).exists():
            results = detector.process_image(image_path)
            print(f"Processed with custom model: {len(results['license_plates'])} plates detected")
        else:
            print(f"Image not found: {image_path}")
    else:
        print(f"Custom model not found: {custom_model_path}")
        print("Train a custom model first using train_license_plate_model.py")


def example_batch_processing():
    """Example: Process multiple images in a directory."""
    print("\n" + "=" * 50)
    print("Example 4: Batch Processing")
    print("=" * 50)
    
    detector = LicensePlateDetector(use_ocr=True)
    
    # Directory containing images
    image_dir = Path("path/to/images/directory")
    
    if image_dir.exists():
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = [f for f in image_dir.iterdir() 
                      if f.suffix.lower() in image_extensions]
        
        print(f"Found {len(image_files)} images to process")
        
        for image_file in image_files:
            print(f"\nProcessing: {image_file.name}")
            output_path = image_dir / f"detected_{image_file.name}"
            results = detector.process_image(str(image_file), str(output_path))
            print(f"  Vehicles: {results['vehicles_detected']}, "
                  f"Plates with text: {sum(1 for p in results['license_plates'] if p['plate_text'])}")
    else:
        print(f"Directory not found: {image_dir}")
        print("Please update the image_dir variable with a valid directory path.")


if __name__ == '__main__':
    print("License Plate Detection - Example Usage")
    print("=" * 50)
    print("\nNote: Update the file paths in this script with your actual image/video paths.")
    print("\nUncomment the example you want to run:\n")
    
    # Uncomment the example you want to run:
    
    # example_image_detection()
    # example_video_detection()
    # example_custom_model()
    # example_batch_processing()
    
    print("\n" + "=" * 50)
    print("To run examples, uncomment the function calls above.")
    print("=" * 50)
