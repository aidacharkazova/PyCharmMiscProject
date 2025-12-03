"""
Script to train a custom YOLO11 model for license plate detection.
This script helps you train a model specifically for detecting license plates.
"""

from ultralytics import YOLO
from pathlib import Path
import argparse


def train_license_plate_model(
    data_yaml: str,
    model_size: str = 'n',
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 16,
    device: str = 'cpu'
):
    """
    Train a custom YOLO11 model for license plate detection.
    
    Args:
        data_yaml: Path to dataset YAML file (should contain train/val/test paths and class names)
        model_size: Model size - 'n' (nano), 's' (small), 'm' (medium), 'l' (large), 'x' (xlarge)
        epochs: Number of training epochs
        imgsz: Image size for training
        batch: Batch size
        device: Device to use ('cpu', 'cuda', 'mps', or '0' for GPU 0)
    """
    
    # Load base model
    model_name = f'yolo11{model_size}.pt'
    print(f"Loading base model: {model_name}")
    model = YOLO(model_name)
    
    # Verify dataset YAML exists
    if not Path(data_yaml).exists():
        raise FileNotFoundError(f"Dataset YAML file not found: {data_yaml}")
    
    print(f"\nStarting training with:")
    print(f"  Dataset: {data_yaml}")
    print(f"  Model size: {model_size}")
    print(f"  Epochs: {epochs}")
    print(f"  Image size: {imgsz}")
    print(f"  Batch size: {batch}")
    print(f"  Device: {device}")
    print()
    
    # Train the model
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        name='license_plate_detection',
        project='runs/detect',
        save=True,
        plots=True
    )
    
    print("\nTraining completed!")
    print(f"Best model saved at: runs/detect/license_plate_detection/weights/best.pt")
    print(f"Last model saved at: runs/detect/license_plate_detection/weights/last.pt")
    
    return results


def create_dataset_yaml_template(output_path: str = 'dataset.yaml'):
    """
    Create a template dataset YAML file for license plate detection.
    
    Args:
        output_path: Path to save the template YAML file
    """
    template = """# License Plate Detection Dataset Configuration

# Path to dataset root directory
path: ./license_plate_dataset  # dataset root dir

# Train, validation, and test image paths (relative to 'path')
train: images/train  # train images (relative to 'path')
val: images/val  # val images (relative to 'path')
test: images/test  # test images (optional, relative to 'path')

# Number of classes
nc: 1

# Class names
names:
  0: license_plate

# Example directory structure:
# license_plate_dataset/
#   ├── images/
#   │   ├── train/
#   │   ├── val/
#   │   └── test/
#   └── labels/
#       ├── train/
#       ├── val/
#       └── test/
"""
    
    with open(output_path, 'w') as f:
        f.write(template)
    
    print(f"Dataset YAML template created at: {output_path}")
    print("\nPlease update the paths and class names according to your dataset structure.")


def main():
    parser = argparse.ArgumentParser(description='Train YOLO11 model for license plate detection')
    parser.add_argument('--data', type=str, help='Path to dataset YAML file')
    parser.add_argument('--model-size', type=str, default='n', choices=['n', 's', 'm', 'l', 'x'],
                       help='Model size: n (nano), s (small), m (medium), l (large), x (xlarge)')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--imgsz', type=int, default=640, help='Image size for training')
    parser.add_argument('--batch', type=int, default=16, help='Batch size')
    parser.add_argument('--device', type=str, default='cpu', help='Device (cpu, cuda, mps, or 0)')
    parser.add_argument('--create-template', action='store_true',
                       help='Create a dataset YAML template file')
    
    args = parser.parse_args()
    
    if args.create_template:
        create_dataset_yaml_template()
        return
    
    if not args.data:
        print("Error: --data argument is required (or use --create-template to create a template)")
        parser.print_help()
        return
    
    train_license_plate_model(
        data_yaml=args.data,
        model_size=args.model_size,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device
    )


if __name__ == '__main__':
    main()
