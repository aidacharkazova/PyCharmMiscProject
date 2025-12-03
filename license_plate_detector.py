"""
License Plate Detection using Ultralytics YOLO11
This script detects license plates in images and videos using YOLO11.
"""

import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path
import argparse
import easyocr
from typing import List, Tuple, Optional


class LicensePlateDetector:
    """
    A class for detecting and recognizing license plates using YOLO11.
    """
    
    def __init__(self, model_path: Optional[str] = None, use_ocr: bool = True):
        """
        Initialize the License Plate Detector.
        
        Args:
            model_path: Path to custom YOLO model. If None, uses YOLO11n (nano) for vehicle detection.
            use_ocr: Whether to use OCR for reading plate text.
        """
        # Load YOLO model
        if model_path and Path(model_path).exists():
            print(f"Loading custom model from {model_path}")
            self.model = YOLO(model_path)
        else:
            print("Loading YOLO11n (nano) model for vehicle detection...")
            # Using YOLO11n for vehicle detection
            # Note: For license plate detection, you'll need a custom-trained model
            # This example uses vehicle detection as a starting point
            self.model = YOLO('yolo11n.pt')
        
        # Initialize OCR reader if needed
        self.use_ocr = use_ocr
        if use_ocr:
            print("Initializing OCR reader...")
            self.reader = easyocr.Reader(['en'], gpu=False)  # Add more languages if needed
        else:
            self.reader = None
    
    def detect_vehicles(self, image: np.ndarray) -> List[dict]:
        """
        Detect vehicles in the image using YOLO.
        
        Args:
            image: Input image as numpy array
            
        Returns:
            List of detected vehicles with bounding boxes
        """
        results = self.model(image, conf=0.25, verbose=False)
        detections = []
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # COCO classes: 2=car, 3=motorcycle, 5=bus, 7=truck
                class_id = int(box.cls[0])
                if class_id in [2, 3, 5, 7]:  # Vehicle classes
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = float(box.conf[0])
                    detections.append({
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': confidence,
                        'class': class_id
                    })
        
        return detections
    
    def extract_license_plate_region(self, image: np.ndarray, vehicle_bbox: List[int]) -> Optional[np.ndarray]:
        """
        Extract the license plate region from a vehicle bounding box.
        This is a simplified approach - in production, use a custom-trained license plate model.
        
        Args:
            image: Full image
            vehicle_bbox: [x1, y1, x2, y2] bounding box of vehicle
            
        Returns:
            Cropped license plate region or None
        """
        x1, y1, x2, y2 = vehicle_bbox
        vehicle_roi = image[y1:y2, x1:x2]
        
        if vehicle_roi.size == 0:
            return None
        
        # License plates are typically in the lower portion of the vehicle
        height, width = vehicle_roi.shape[:2]
        # Focus on lower 40% of the vehicle
        plate_region = vehicle_roi[int(height * 0.6):, :]
        
        return plate_region
    
    def read_plate_text(self, plate_image: np.ndarray) -> str:
        """
        Read text from license plate using OCR.
        
        Args:
            plate_image: Cropped license plate image
            
        Returns:
            Detected text string
        """
        if not self.use_ocr or self.reader is None:
            return ""
        
        try:
            # Preprocess image for better OCR
            gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY) if len(plate_image.shape) == 3 else plate_image
            # Enhance contrast
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            
            # Perform OCR
            results = self.reader.readtext(enhanced)
            
            if results:
                # Combine all detected text
                text = ' '.join([result[1] for result in results])
                return text.strip()
            return ""
        except Exception as e:
            print(f"OCR error: {e}")
            return ""
    
    def process_image(self, image_path: str, output_path: Optional[str] = None) -> dict:
        """
        Process a single image to detect license plates.
        
        Args:
            image_path: Path to input image
            output_path: Optional path to save annotated image
            
        Returns:
            Dictionary with detection results
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        # Detect vehicles
        vehicles = self.detect_vehicles(image)
        
        results = {
            'image_path': image_path,
            'vehicles_detected': len(vehicles),
            'license_plates': []
        }
        
        # Process each detected vehicle
        for i, vehicle in enumerate(vehicles):
            # Extract license plate region
            plate_region = self.extract_license_plate_region(image, vehicle['bbox'])
            
            if plate_region is not None:
                # Read plate text
                plate_text = self.read_plate_text(plate_region) if self.use_ocr else ""
                
                results['license_plates'].append({
                    'vehicle_bbox': vehicle['bbox'],
                    'confidence': vehicle['confidence'],
                    'plate_text': plate_text,
                    'plate_region': plate_region
                })
                
                # Draw bounding box and text on image
                x1, y1, x2, y2 = vehicle['bbox']
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                if plate_text:
                    label = f"Vehicle {i+1}: {plate_text}"
                    cv2.putText(image, label, (x1, y1 - 10), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Save annotated image if output path provided
        if output_path:
            cv2.imwrite(output_path, image)
            results['output_path'] = output_path
        
        return results
    
    def process_video(self, video_path: str, output_path: Optional[str] = None, 
                     show_preview: bool = False):
        """
        Process a video file to detect license plates.
        
        Args:
            video_path: Path to input video
            output_path: Optional path to save output video
            show_preview: Whether to show real-time preview
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Setup video writer if output path provided
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            print(f"Processing frame {frame_count}...")
            
            # Detect vehicles
            vehicles = self.detect_vehicles(frame)
            
            # Process each vehicle
            for vehicle in vehicles:
                x1, y1, x2, y2 = vehicle['bbox']
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Extract and read plate if OCR enabled
                if self.use_ocr:
                    plate_region = self.extract_license_plate_region(frame, vehicle['bbox'])
                    if plate_region is not None:
                        plate_text = self.read_plate_text(plate_region)
                        if plate_text:
                            label = f"Plate: {plate_text}"
                            cv2.putText(frame, label, (x1, y1 - 10),
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Write frame if writer is set
            if writer:
                writer.write(frame)
            
            # Show preview if requested
            if show_preview:
                cv2.imshow('License Plate Detection', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        cap.release()
        if writer:
            writer.release()
        if show_preview:
            cv2.destroyAllWindows()
        
        print(f"Processed {frame_count} frames")


def main():
    parser = argparse.ArgumentParser(description='License Plate Detection using YOLO11')
    parser.add_argument('--input', type=str, required=True, help='Input image or video path')
    parser.add_argument('--output', type=str, help='Output path for annotated image/video')
    parser.add_argument('--model', type=str, help='Path to custom YOLO model (optional)')
    parser.add_argument('--no-ocr', action='store_true', help='Disable OCR text recognition')
    parser.add_argument('--preview', action='store_true', help='Show real-time preview (video only)')
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = LicensePlateDetector(model_path=args.model, use_ocr=not args.no_ocr)
    
    # Check if input is image or video
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {args.input}")
        return
    
    if input_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
        # Process image
        print(f"Processing image: {args.input}")
        results = detector.process_image(str(input_path), args.output)
        
        print(f"\nResults:")
        print(f"Vehicles detected: {results['vehicles_detected']}")
        for i, plate in enumerate(results['license_plates']):
            print(f"  Vehicle {i+1}:")
            print(f"    Confidence: {plate['confidence']:.2f}")
            if plate['plate_text']:
                print(f"    Plate text: {plate['plate_text']}")
        
        if args.output:
            print(f"\nAnnotated image saved to: {args.output}")
    
    elif input_path.suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv']:
        # Process video
        print(f"Processing video: {args.input}")
        detector.process_video(str(input_path), args.output, args.preview)
        
        if args.output:
            print(f"\nAnnotated video saved to: {args.output}")
    else:
        print(f"Error: Unsupported file format: {input_path.suffix}")


if __name__ == '__main__':
    main()
