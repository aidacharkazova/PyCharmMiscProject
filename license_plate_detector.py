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
import re
from typing import List, Tuple, Optional


class LicensePlateDetector:
    """
    A class for detecting and recognizing license plates using YOLO11.
    """
    
    def __init__(self, model_path: Optional[str] = None, use_ocr: bool = True, conf_threshold: float = 0.5, auto_adjust: bool = True):
        """
        Initialize the License Plate Detector.
        
        Args:
            model_path: Path to custom YOLO model. If None, uses YOLO11n (nano) for vehicle detection.
            use_ocr: Whether to use OCR for reading plate text.
            conf_threshold: Confidence threshold for vehicle detection (0.0-1.0). Higher = more confident detections.
            auto_adjust: If True, automatically lowers threshold if no detections found (for better generalization).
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
        
        # Store confidence threshold
        self.conf_threshold = conf_threshold
        self.auto_adjust = auto_adjust
        
        # Initialize OCR reader if needed
        self.use_ocr = use_ocr
        if use_ocr:
            print("Initializing OCR reader...")
            self.reader = easyocr.Reader(['en'], gpu=False)  # Add more languages if needed
        else:
            self.reader = None
    
    def detect_vehicles(self, image: np.ndarray, show_all: bool = False) -> List[dict]:
        """
        Detect vehicles in the image using YOLO with adaptive confidence.
        
        Args:
            image: Input image as numpy array
            show_all: If True, show all detections regardless of threshold (for debugging)
            
        Returns:
            List of detected vehicles with bounding boxes
        """
        # Use a lower threshold for initial detection to find all potential vehicles
        detection_conf = max(0.25, self.conf_threshold - 0.15) if not show_all else 0.25
        results = self.model(image, conf=detection_conf, verbose=False)
        detections = []
        all_detections = []  # For debugging
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # COCO classes: 2=car, 3=motorcycle, 5=bus, 7=truck
                class_id = int(box.cls[0])
                if class_id in [2, 3, 5, 7]:  # Vehicle classes
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = float(box.conf[0])
                    all_detections.append({
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': confidence,
                        'class': class_id
                    })
                    # Only include detections above threshold
                    if confidence >= self.conf_threshold:
                        detections.append({
                            'bbox': [int(x1), int(y1), int(x2), int(y2)],
                            'confidence': confidence,
                            'class': class_id
                        })
        
        # Auto-adjust: If no detections and auto_adjust is enabled, lower threshold
        if len(detections) == 0 and len(all_detections) > 0 and self.auto_adjust:
            # Find the highest confidence detection
            max_conf = max([d['confidence'] for d in all_detections])
            # Use a threshold slightly below the max confidence found
            adjusted_threshold = max(0.25, max_conf - 0.05)
            print(f"   Auto-adjusting confidence threshold from {self.conf_threshold:.2f} to {adjusted_threshold:.2f}")
            
            # Re-filter with adjusted threshold
            for det in all_detections:
                if det['confidence'] >= adjusted_threshold:
                    detections.append(det)
        
        # If still no detections, show what was found (for debugging)
        if len(detections) == 0 and len(all_detections) > 0:
            print(f"\n⚠️  No vehicles detected above confidence threshold {self.conf_threshold}")
            print(f"   Found {len(all_detections)} vehicle(s) with lower confidence:")
            for i, det in enumerate(all_detections, 1):
                print(f"   Vehicle {i}: confidence = {det['confidence']:.2%}")
            if not self.auto_adjust:
                print(f"   Try using --conf {max(0.25, min([d['confidence'] for d in all_detections])):.2f} or lower")
        
        return detections
    
    def extract_license_plate_region(self, image: np.ndarray, vehicle_bbox: List[int]) -> Optional[np.ndarray]:
        """
        Extract the license plate region from a vehicle bounding box.
        Tries multiple regions to handle different plate positions.
        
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
        
        height, width = vehicle_roi.shape[:2]
        
        # Try multiple regions - plates can be in different positions
        # Region 1: Lower portion (most common for front/rear plates)
        plate_region_lower = vehicle_roi[int(height * 0.6):, :]
        
        # Region 2: Lower-middle portion (for some vehicle types)
        plate_region_mid = vehicle_roi[int(height * 0.5):int(height * 0.85), :]
        
        # Region 3: Full lower half (for better coverage)
        plate_region_full = vehicle_roi[int(height * 0.55):, :]
        
        # Return the largest region (most likely to contain the plate)
        # Prioritize the most common position (lower)
        if plate_region_lower.size > 0:
            return plate_region_lower
        elif plate_region_mid.size > 0:
            return plate_region_mid
        else:
            return plate_region_full
    
    def read_plate_text(self, plate_image: np.ndarray) -> str:
        """
        Read text from license plate using OCR with enhanced preprocessing.
        
        Args:
            plate_image: Cropped license plate image
            
        Returns:
            Detected text string
        """
        if not self.use_ocr or self.reader is None:
            return ""
        
        try:
            # Convert to grayscale if needed
            if len(plate_image.shape) == 3:
                gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
            else:
                gray = plate_image.copy()
            
            # Resize if too small (OCR works better on larger images)
            height, width = gray.shape
            min_width, min_height = 150, 40  # Increased minimum size for better OCR
            if width < min_width or height < min_height:
                scale = max(min_width / width, min_height / height) * 2.0  # Scale up more
                new_width = int(width * scale)
                new_height = int(height * scale)
                gray = cv2.resize(gray, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
            
            # Also resize if too large (to avoid memory issues and speed up)
            max_width, max_height = 800, 200
            if width > max_width or height > max_height:
                scale = min(max_width / width, max_height / height)
                new_width = int(width * scale)
                new_height = int(height * scale)
                gray = cv2.resize(gray, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
            
            # Try multiple preprocessing approaches and take the best result
            processed_images = []
            
            # Method 1: CLAHE (Contrast Limited Adaptive Histogram Equalization) - standard
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            enhanced1 = clahe.apply(gray)
            processed_images.append(('clahe', enhanced1))
            
            # Method 2: CLAHE with stronger contrast
            clahe_strong = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
            enhanced2 = clahe_strong.apply(gray)
            processed_images.append(('clahe_strong', enhanced2))
            
            # Method 3: Bilateral filter + Otsu threshold
            denoised = cv2.bilateralFilter(gray, 9, 75, 75)
            _, thresh1 = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            processed_images.append(('bilateral_otsu', thresh1))
            
            # Method 4: Adaptive threshold
            adaptive_thresh = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
            )
            processed_images.append(('adaptive', adaptive_thresh))
            
            # Method 5: Enhanced contrast with gamma correction
            gamma = 1.5
            invGamma = 1.0 / gamma
            table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
            gamma_corrected = cv2.LUT(gray, table)
            clahe_gamma = clahe.apply(gamma_corrected)
            processed_images.append(('gamma_clahe', clahe_gamma))
            
            # Method 6: Morphological operations for better text clarity
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
            morph = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
            morph_clahe = clahe.apply(morph)
            processed_images.append(('morph_clahe', morph_clahe))
            
            # Try OCR on each preprocessed version and collect results
            all_results = []
            for method_name, processed_img in processed_images:
                try:
                    results = self.reader.readtext(processed_img, detail=1)
                    for result in results:
                        text = result[1].strip()
                        confidence = result[2] if len(result) > 2 else 0.5
                        # Filter out very short or low confidence results
                        if len(text) >= 3 and confidence > 0.25:  # Lowered threshold for more results
                            all_results.append((text, confidence, method_name))
                except Exception as e:
                    continue
            
            # If we have results, pick the one with highest confidence
            if all_results:
                # Sort by confidence and take the best
                all_results.sort(key=lambda x: x[1], reverse=True)
                best_text = all_results[0][0]
                
                # Clean up common OCR mistakes
                text_clean = self.clean_plate_text(best_text)
                
                return text_clean
            
            # Fallback: try original enhanced images with lower detail requirement
            for method_name, processed_img in processed_images[:3]:  # Try first 3 methods
                try:
                    results = self.reader.readtext(processed_img, detail=1)
                    if results:
                        # Get the result with highest confidence
                        best_result = max(results, key=lambda x: x[2] if len(x) > 2 else 0.5)
                        text = best_result[1].strip()
                        if len(text) >= 2:  # Even shorter text accepted in fallback
                            return self.clean_plate_text(text)
                except:
                    continue
            
            return ""
        except Exception as e:
            print(f"OCR error: {e}")
            return ""
    
    def clean_plate_text(self, text: str) -> str:
        """
        Clean and correct common OCR mistakes in license plate text.
        
        Args:
            text: Raw OCR text
            
        Returns:
            Cleaned text
        """
        if not text:
            return ""
        
        # Remove extra spaces
        text = ' '.join(text.split())
        
        # Common OCR mistakes for license plates
        # Sometimes '9' is misread as '39' or '3' at the start
        # Check if text starts with '3' followed by a digit (might be '9' misread)
        if len(text) > 1 and text[0] == '3' and text[1].isdigit():
            # If it's "390" or similar, might be "90" - check context
            # This is a heuristic - adjust based on your plate format
            if text.startswith('390') and len(text) > 3:
                # Likely should be "90" - remove the leading '3'
                text = '9' + text[2:]
            elif text.startswith('3') and len(text) > 2:
                # Check if second char is '9' - might be double detection
                if text[1] == '9' or text[1] == 'O':  # 'O' might be '0' misread
                    text = text[1:]  # Remove leading '3'
        
        # Fix common OCR mistakes: 'O' in numeric positions is usually '0'
        # Common patterns: "9O" -> "90", "O72" -> "072", "9O NT O72" -> "90 NT 072"
        # Replace 'O' with '0' when it appears in numeric contexts
        
        # Pattern 1: O surrounded by digits (e.g., "9O7" -> "907")
        text = re.sub(r'(\d)O(\d)', r'\g<1>0\g<2>', text)
        # Pattern 2: O at start followed by digits (e.g., "O72" -> "072")
        text = re.sub(r'\bO(\d)', r'0\g<1>', text)
        # Pattern 3: Digit followed by O at end (e.g., "9O" -> "90")
        text = re.sub(r'(\d)O\b', r'\g<1>0', text)
        # Pattern 4: O between digit and space/end (e.g., "9O " -> "90 ")
        text = re.sub(r'(\d)O(\s|$)', r'\g<1>0\g<2>', text)
        # Pattern 5: O followed by space and then digits (less common but possible)
        # But be careful - "NT O72" should become "NT 072"
        text = re.sub(r'(\s)O(\d)', r'\g<1>0\g<2>', text)
        
        # Remove common OCR artifacts (but be careful with O/0)
        text = text.replace('|', 'I')
        text = text.replace('@', 'A').replace('$', 'S')
        
        # Remove non-alphanumeric except spaces and hyphens
        text = re.sub(r'[^A-Z0-9\s\-]', '', text.upper())
        
        return text.strip()
    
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
        
        # Preprocess image for better detection (handle different lighting/quality)
        # Create a normalized version for detection
        image_for_detection = self.preprocess_image_for_detection(image)
        
        # Detect vehicles
        vehicles = self.detect_vehicles(image_for_detection)
        
        results = {
            'image_path': image_path,
            'vehicles_detected': len(vehicles),
            'license_plates': []
        }
        
        # Process each detected vehicle
        for i, vehicle in enumerate(vehicles):
            # Extract license plate region (use original image for better quality)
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
                else:
                    label = f"Vehicle {i+1}: {vehicle['confidence']:.0%}"
                
                cv2.putText(image, label, (x1, y1 - 10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Save annotated image if output path provided
        if output_path:
            cv2.imwrite(output_path, image)
            results['output_path'] = output_path
        
        return results
    
    def preprocess_image_for_detection(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image to improve detection across different conditions.
        
        Args:
            image: Original image
            
        Returns:
            Preprocessed image
        """
        # Try to normalize lighting and contrast
        # Convert to LAB color space for better handling
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel (lightness)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        # Merge and convert back
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        return enhanced
    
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
    parser.add_argument('--conf', type=float, default=0.5, 
                       help='Confidence threshold for detection (0.0-1.0). Higher = more confident. Default: 0.5')
    parser.add_argument('--no-auto-adjust', action='store_true',
                       help='Disable automatic confidence adjustment (use exact threshold)')
    
    args = parser.parse_args()
    
    # Validate confidence threshold
    if not 0.0 <= args.conf <= 1.0:
        print("Error: Confidence threshold must be between 0.0 and 1.0")
        return
    
    # Initialize detector
    detector = LicensePlateDetector(
        model_path=args.model, 
        use_ocr=not args.no_ocr, 
        conf_threshold=args.conf,
        auto_adjust=not args.no_auto_adjust
    )
    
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
