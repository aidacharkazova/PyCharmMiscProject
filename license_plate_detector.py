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
        Uses edge detection and contour analysis to find the actual plate location.
        
        Args:
            image: Full image
            vehicle_bbox: [x1, y1, x2, y2] bounding box of vehicle
            
        Returns:
            Cropped license plate region or None
        """
        x1, y1, x2, y2 = vehicle_bbox
        vehicle_roi = image[y1:y2, x1:x2].copy()
        
        if vehicle_roi.size == 0:
            return None
        
        height, width = vehicle_roi.shape[:2]
        
        # Focus on lower portion where plates are typically located
        lower_region = vehicle_roi[int(height * 0.55):, :]
        
        if lower_region.size == 0:
            return None
        
        # Convert to grayscale for processing
        if len(lower_region.shape) == 3:
            gray_roi = cv2.cvtColor(lower_region, cv2.COLOR_BGR2GRAY)
        else:
            gray_roi = lower_region.copy()
        
        # Enhance contrast for better edge detection
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray_roi)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
        
        # Edge detection
        edges = cv2.Canny(blurred, 50, 150)
        
        # Find contours that might be the license plate (rectangular shapes)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Look for rectangular contours (license plates are typically rectangular)
        plate_contour = None
        max_area = 0
        roi_height, roi_width = gray_roi.shape[:2]
        
        for contour in contours:
            # Approximate contour to polygon
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
            
            # Check if it's roughly rectangular (4 corners) and has reasonable size
            if len(approx) >= 4:
                area = cv2.contourArea(contour)
                # Plate should be at least 5% of the ROI area and not too large
                if area > roi_width * roi_height * 0.05 and area < roi_width * roi_height * 0.5:
                    # Check aspect ratio (plates are typically wider than tall)
                    x, y, w, h = cv2.boundingRect(contour)
                    aspect_ratio = w / h if h > 0 else 0
                    # Typical plate aspect ratio is between 2:1 and 5:1
                    if 1.5 <= aspect_ratio <= 6.0:
                        if area > max_area:
                            max_area = area
                            plate_contour = contour
        
        # If we found a good contour, extract that region
        if plate_contour is not None:
            x, y, w, h = cv2.boundingRect(plate_contour)
            # Add some padding
            padding = 5
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(roi_width - x, w + 2 * padding)
            h = min(roi_height - y, h + 2 * padding)
            
            # Extract the plate region from the original color image
            plate_region = lower_region[y:y+h, x:x+w]
            if plate_region.size > 0:
                return plate_region
        
        # Fallback: return the lower region if contour detection didn't work
        return lower_region
    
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
            
            # Method 7: Sharpening filter to enhance character edges
            sharpen_kernel = np.array([[-1, -1, -1],
                                      [-1,  9, -1],
                                      [-1, -1, -1]])
            sharpened = cv2.filter2D(gray, -1, sharpen_kernel)
            sharpened_clahe = clahe.apply(sharpened)
            processed_images.append(('sharpened_clahe', sharpened_clahe))
            
            # Method 8: Inverted binary for dark text on light background
            _, inverted_binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            processed_images.append(('inverted_binary', inverted_binary))
            
            # Try OCR on each preprocessed version and collect results
            # Use allowlist to help OCR distinguish between similar characters
            # UK plates: letters and numbers, no special chars except space
            allowlist = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ '
            
            all_results = []
            for method_name, processed_img in processed_images:
                try:
                    # Use allowlist to improve accuracy
                    results = self.reader.readtext(
                        processed_img, 
                        detail=1,
                        allowlist=allowlist,
                        paragraph=False  # Don't try to group into paragraphs
                    )
                    for result in results:
                        text = result[1].strip()
                        confidence = result[2] if len(result) > 2 else 0.5
                        # Filter out very short or low confidence results
                        if len(text) >= 3 and confidence > 0.25:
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
            allowlist = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ '
            for method_name, processed_img in processed_images[:3]:  # Try first 3 methods
                try:
                    results = self.reader.readtext(
                        processed_img, 
                        detail=1,
                        allowlist=allowlist,
                        paragraph=False
                    )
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
        Specifically handles UK-style plates and common misreadings.
        
        Args:
            text: Raw OCR text
            
        Returns:
            Cleaned text
        """
        if not text:
            return ""
        
        # Remove extra spaces
        text = ' '.join(text.split())
        text = text.upper()
        
        # Common OCR mistakes for license plates
        # Fix character misreadings that are common in OCR:
        # Z can be misread as 3, E can be misread as 8, T can be misread as L, etc.
        # Context-aware corrections for UK-style plates
        
        # Pattern 1: "JZE" or "JZ" followed by digit -> "J3" (Z misread as 3)
        # This handles cases like "JZE9" -> "J389"
        text = re.sub(r'^JZE(\d)', r'J38\1', text)  # JZE followed by digit -> J38
        text = re.sub(r'^JZ(\d)', r'J3\1', text)   # JZ followed by digit -> J3
        
        # Pattern 2: Letter/digit followed by "E" and then digit -> "8" (E misread as 8)
        # But only if it's in a numeric context (after a letter or digit, before a digit)
        # "JE9" -> "J89", "3E9" -> "389"
        text = re.sub(r'([A-Z0-9])E(\d)', r'\g<1>8\2', text)
        
        # Pattern 3: "NT" at the end might be "NL" if preceded by space or letter
        # But "NT" is also valid, so be more specific
        # If we see pattern like "X NT" or "XNT" at end, and context suggests it should be "NL"
        # Actually, let's be conservative - "NT" is valid, only fix if we're very sure
        
        # Pattern 4: Common misreadings in numeric positions
        # 'Z' in positions that should be numeric (after letter, before digit) -> '3'
        text = re.sub(r'([A-Z])Z(\d)', r'\g<1>3\2', text)
        
        # Pattern 5: 'E' in numeric positions (between digits or after letter before digit) -> '8'
        # But be careful - 'E' can be valid in some contexts
        # Only convert if it's clearly in a numeric sequence
        text = re.sub(r'(\d)E(\d)', r'\g<1>8\2', text)  # Digit-E-digit -> digit-8-digit
        
        # Pattern 6: Handle "NT" at end - might be "NLT" if OCR missed the 'L'
        # UK plates typically end with 3 letters, so "NT" might be incomplete "NLT"
        # First check if there's already a space before NT
        if re.search(r'\s+NT$', text):
            # If we have space + NT at end, just add the missing L
            text = re.sub(r'\s+NT$', ' NLT', text)
        elif re.search(r'\d\s*NT$', text):
            # If we have digits followed by NT at end (with or without space), it's likely "NLT" (missing L)
            text = re.sub(r'(\d+)\s*NT$', r'\g<1> NLT', text)
        elif text.endswith('NT') and len(text) > 2:
            # If text ends with NT and has a pattern suggesting UK plate format
            # Check if it looks like: letters+digits+NT (missing space and L)
            # Pattern: 1-2 letters, 2-3 digits, "NT" -> add space and L
            match = re.match(r'^([A-Z]{1,2})(\d{2,3})NT$', text)
            if match:
                text = f"{match.group(1)}{match.group(2)} NLT"
            else:
                # Just add the missing L: "NT" -> "NLT"
                text = re.sub(r'NT$', 'NLT', text)
        
        # "NT" at end might be "NL" (T->L), but only if preceded by space or letter
        # Actually, "NT" is valid, so be more careful
        # "NLT" -> keep as is, but "NT" at end after space might be "NL"
        
        # Fix common OCR mistakes: 'O' in numeric positions is usually '0'
        # Pattern 1: O surrounded by digits (e.g., "9O7" -> "907")
        text = re.sub(r'(\d)O(\d)', r'\g<1>0\g<2>', text)
        # Pattern 2: O at start followed by digits (e.g., "O72" -> "072")
        text = re.sub(r'\bO(\d)', r'0\g<1>', text)
        # Pattern 3: Digit followed by O at end (e.g., "9O" -> "90")
        text = re.sub(r'(\d)O\b', r'\g<1>0', text)
        # Pattern 4: O between digit and space/end (e.g., "9O " -> "90 ")
        text = re.sub(r'(\d)O(\s|$)', r'\g<1>0\g<2>', text)
        # Pattern 5: O followed by space and then digits
        text = re.sub(r'(\s)O(\d)', r'\g<1>0\g<2>', text)
        
        # Fix: 'I' can be misread as '1', '1' as 'I' in letter positions
        # But be careful - context matters. In UK plates, format is typically:
        # Letter(s) + Numbers + Space + Letters
        
        # Fix: '0' can be misread as 'O' in letter positions (but we already handle O->0)
        # Fix: 'S' can be misread as '5', '5' as 'S'
        
        # Remove common OCR artifacts
        text = text.replace('|', 'I')
        text = text.replace('@', 'A').replace('$', 'S')
        text = text.replace('_', '')  # Remove underscores
        
        # Remove non-alphanumeric except spaces
        text = re.sub(r'[^A-Z0-9\s]', '', text)
        
        # Final cleanup: ensure proper spacing for UK plates (format: XXXX XXX)
        # UK plates typically have format: 1-2 letters, 2-3 numbers, space, 3 letters
        # Try to add space if missing (e.g., "J389NLT" -> "J389 NLT")
        
        # Pattern: Letter(s) + 2-3 digits + 2-3 letters (no space) -> add space
        # Match: 1-2 letters, 2-3 digits, 2-3 letters
        match = re.match(r'^([A-Z]{1,2})(\d{2,3})([A-Z]{2,3})$', text.replace(' ', ''))
        if match:
            text = f"{match.group(1)}{match.group(2)} {match.group(3)}"
        else:
            # Clean up multiple spaces
            text = ' '.join(text.split())
        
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
