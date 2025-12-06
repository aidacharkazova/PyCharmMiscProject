"""
Batch process multiple images for license plate detection.
This script processes all images in a directory.
"""

import sys
from pathlib import Path
from license_plate_detector import LicensePlateDetector
import argparse


def batch_process_images(input_dir: str, output_dir: str = None, conf: float = 0.5, use_ocr: bool = True):
    """
    Process all images in a directory.
    
    Args:
        input_dir: Directory containing input images
        output_dir: Directory to save results (default: input_dir/results)
        conf: Confidence threshold
        use_ocr: Whether to use OCR
    """
    input_path = Path(input_dir)
    if not input_path.exists():
        print(f"Error: Input directory not found: {input_dir}")
        return
    
    # Setup output directory
    if output_dir:
        output_path = Path(output_dir)
    else:
        output_path = input_path / "results"
    
    output_path.mkdir(exist_ok=True)
    
    # Find all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP']
    image_files = [f for f in input_path.iterdir() 
                   if f.is_file() and f.suffix in image_extensions]
    
    if not image_files:
        print(f"No image files found in {input_dir}")
        return
    
    print(f"Found {len(image_files)} image(s) to process")
    print(f"Output directory: {output_path}")
    print(f"Confidence threshold: {conf}")
    print("-" * 60)
    
    # Initialize detector once
    detector = LicensePlateDetector(use_ocr=use_ocr, conf_threshold=conf, auto_adjust=True)
    
    # Process each image
    results_summary = []
    for i, image_file in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] Processing: {image_file.name}")
        
        try:
            output_file = output_path / f"detected_{image_file.name}"
            result = detector.process_image(str(image_file), str(output_file))
            
            vehicles = result['vehicles_detected']
            plates_with_text = sum(1 for p in result['license_plates'] if p['plate_text'])
            
            print(f"  ✓ Vehicles: {vehicles}, Plates with text: {plates_with_text}")
            
            results_summary.append({
                'file': image_file.name,
                'vehicles': vehicles,
                'plates': plates_with_text,
                'plate_texts': [p['plate_text'] for p in result['license_plates'] if p['plate_text']]
            })
            
        except Exception as e:
            print(f"  ✗ Error: {e}")
            results_summary.append({
                'file': image_file.name,
                'vehicles': 0,
                'plates': 0,
                'error': str(e)
            })
    
    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    total_vehicles = sum(r['vehicles'] for r in results_summary)
    total_plates = sum(r['plates'] for r in results_summary)
    successful = sum(1 for r in results_summary if r['vehicles'] > 0)
    
    print(f"Total images processed: {len(image_files)}")
    print(f"Successful detections: {successful}/{len(image_files)}")
    print(f"Total vehicles detected: {total_vehicles}")
    print(f"Total plates with text: {total_plates}")
    print(f"\nResults saved to: {output_path}")
    
    # Show detailed results
    print("\nDetailed Results:")
    for result in results_summary:
        if result['vehicles'] > 0:
            print(f"  {result['file']}: {result['vehicles']} vehicle(s)")
            for text in result['plate_texts']:
                print(f"    - {text}")
        elif 'error' in result:
            print(f"  {result['file']}: ERROR - {result['error']}")
        else:
            print(f"  {result['file']}: No vehicles detected")


def main():
    parser = argparse.ArgumentParser(description='Batch process images for license plate detection')
    parser.add_argument('--input', type=str, required=True, help='Input directory with images')
    parser.add_argument('--output', type=str, help='Output directory (default: input/results)')
    parser.add_argument('--conf', type=float, default=0.5, help='Confidence threshold (default: 0.5)')
    parser.add_argument('--no-ocr', action='store_true', help='Disable OCR')
    
    args = parser.parse_args()
    
    batch_process_images(args.input, args.output, args.conf, not args.no_ocr)


if __name__ == '__main__':
    main()

