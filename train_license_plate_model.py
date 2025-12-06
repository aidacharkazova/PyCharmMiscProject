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
    epochs: int = 200,
    imgsz: int = 640,
    batch: int = 16,
    device: str = 'cpu',
    patience: int = 50,
    lr0: float = 0.01,
    lrf: float = 0.01,
    momentum: float = 0.937,
    weight_decay: float = 0.0005,
    warmup_epochs: int = 3,
    warmup_momentum: float = 0.8,
    warmup_bias_lr: float = 0.1,
    box: float = 7.5,
    cls: float = 0.5,
    dfl: float = 1.5,
    hsv_h: float = 0.015,
    hsv_s: float = 0.7,
    hsv_v: float = 0.4,
    degrees: float = 0.0,
    translate: float = 0.1,
    scale: float = 0.5,
    shear: float = 0.0,
    perspective: float = 0.0,
    flipud: float = 0.0,
    fliplr: float = 0.5,
    mosaic: float = 1.0,
    mixup: float = 0.0,
    copy_paste: float = 0.0
):
    """
    Train a custom YOLO11 model for license plate detection with optimized parameters.
    
    Args:
        data_yaml: Path to dataset YAML file
        model_size: Model size - 'n' (nano), 's' (small), 'm' (medium), 'l' (large), 'x' (xlarge)
        epochs: Number of training epochs (default: 200 for better convergence)
        imgsz: Image size for training (default: 640, can use 1280 for better small object detection)
        batch: Batch size
        device: Device to use ('cpu', 'cuda', 'mps', or '0' for GPU 0)
        patience: Early stopping patience (epochs to wait before stopping)
        lr0: Initial learning rate
        lrf: Final learning rate (lr0 * lrf)
        momentum: SGD momentum/Adam beta1
        weight_decay: Optimizer weight decay
        warmup_epochs: Warmup epochs
        warmup_momentum: Warmup initial momentum
        warmup_bias_lr: Warmup initial bias lr
        box: Box loss gain
        cls: Class loss gain
        dfl: DFL loss gain
        hsv_h: Image HSV-Hue augmentation (fraction)
        hsv_s: Image HSV-Saturation augmentation (fraction)
        hsv_v: Image HSV-Value augmentation (fraction)
        degrees: Image rotation (+/- deg)
        translate: Image translation (+/- fraction)
        scale: Image scale (+/- gain)
        shear: Image shear (+/- deg)
        perspective: Image perspective (+/- fraction), range 0-0.001
        flipud: Image flip up-down (probability)
        fliplr: Image flip left-right (probability)
        mosaic: Image mosaic (probability)
        mixup: Image mixup (probability)
        copy_paste: Segment copy-paste (probability)
    """
    
    # Load base model
    model_name = f'yolo11{model_size}.pt'
    print(f"Loading base model: {model_name}")
    model = YOLO(model_name)
    
    # Verify dataset YAML exists
    if not Path(data_yaml).exists():
        raise FileNotFoundError(f"Dataset YAML file not found: {data_yaml}")
    
    print(f"\n{'='*60}")
    print("License Plate Detection Training Configuration")
    print(f"{'='*60}")
    print(f"Dataset: {data_yaml}")
    print(f"Model size: {model_size}")
    print(f"Epochs: {epochs}")
    print(f"Image size: {imgsz}")
    print(f"Batch size: {batch}")
    print(f"Device: {device}")
    print(f"\nOptimization:")
    print(f"  Initial LR: {lr0}")
    print(f"  Final LR: {lr0 * lrf}")
    print(f"  Momentum: {momentum}")
    print(f"  Weight decay: {weight_decay}")
    print(f"  Warmup epochs: {warmup_epochs}")
    print(f"\nLoss weights:")
    print(f"  Box: {box}")
    print(f"  Class: {cls}")
    print(f"  DFL: {dfl}")
    print(f"\nAugmentation:")
    print(f"  Mosaic: {mosaic}")
    print(f"  Mixup: {mixup}")
    print(f"  Copy-paste: {copy_paste}")
    print(f"  Flip LR: {fliplr}")
    print(f"  HSV augmentation: H={hsv_h}, S={hsv_s}, V={hsv_v}")
    print(f"  Translation: {translate}, Scale: {scale}")
    print(f"\nEarly stopping patience: {patience} epochs")
    print(f"{'='*60}\n")
    
    # Train the model with optimized parameters for license plate detection
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        name='license_plate_detection',
        project='runs/detect',
        save=True,
        plots=True,
        val=True,  # Validate during training
        patience=patience,  # Early stopping
        save_period=10,  # Save checkpoint every 10 epochs
        
        # Optimizer settings
        lr0=lr0,
        lrf=lrf,
        momentum=momentum,
        weight_decay=weight_decay,
        warmup_epochs=warmup_epochs,
        warmup_momentum=warmup_momentum,
        warmup_bias_lr=warmup_bias_lr,
        
        # Loss weights (optimized for small object detection)
        box=box,
        cls=cls,
        dfl=dfl,
        
        # Augmentation settings (optimized for license plates)
        hsv_h=hsv_h,
        hsv_s=hsv_s,
        hsv_v=hsv_v,
        degrees=degrees,
        translate=translate,
        scale=scale,
        shear=shear,
        perspective=perspective,
        flipud=flipud,
        fliplr=fliplr,
        mosaic=mosaic,
        mixup=mixup,
        copy_paste=copy_paste,
        
        # Additional settings for better small object detection
        close_mosaic=10,  # Disable mosaic augmentation in last 10 epochs
        amp=True,  # Automatic Mixed Precision (faster training)
        fraction=1.0,  # Dataset fraction to use
        profile=False,  # Profile ONNX and TensorRT speeds
        freeze=None,  # Freeze layers: backbone=10, first3=0 1 2
        multi_scale=False,  # Multi-scale training (can enable for better results but slower)
        overlap_mask=True,  # Masks should overlap during training
        mask_ratio=4,  # Mask downsample ratio
        dropout=0.0,  # Use dropout regularization
        verbose=True,  # Verbose output
        seed=0,  # Random seed for reproducibility
        deterministic=True,  # Deterministic mode
        single_cls=False,  # Train as single-class dataset
        rect=False,  # Rectangular training
        cos_lr=False,  # Cosine LR scheduler
        resume=False,  # Resume training from last checkpoint
        workers=8,  # Dataloader workers
        exist_ok=False,  # Overwrite existing project/name
        pretrained=True,  # Use pretrained weights
        optimizer='auto',  # Optimizer: SGD, Adam, AdamW, NAdam, RAdam, RMSProp
    )
    
    print("\n" + "="*60)
    print("Training completed!")
    print("="*60)
    print(f"Best model saved at: runs/detect/license_plate_detection/weights/best.pt")
    print(f"Last model saved at: runs/detect/license_plate_detection/weights/last.pt")
    print(f"\nTo use the trained model:")
    print(f"  python license_plate_detector.py --input image.jpg --model runs/detect/license_plate_detection/weights/best.pt")
    print("="*60)
    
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
    parser = argparse.ArgumentParser(
        description='Train YOLO11 model for license plate detection with optimized parameters',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic training with defaults
  python train_license_plate_model.py --data dataset.yaml
  
  # Training with custom parameters
  python train_license_plate_model.py --data dataset.yaml --epochs 300 --imgsz 1280 --batch 8
  
  # Training for small plates (higher resolution)
  python train_license_plate_model.py --data dataset.yaml --imgsz 1280 --model-size s
  
  # Create dataset template
  python train_license_plate_model.py --create-template
        """
    )
    parser.add_argument('--data', type=str, help='Path to dataset YAML file')
    parser.add_argument('--model-size', type=str, default='n', choices=['n', 's', 'm', 'l', 'x'],
                       help='Model size: n (nano), s (small), m (medium), l (large), x (xlarge). Default: n')
    parser.add_argument('--epochs', type=int, default=200, 
                       help='Number of training epochs (default: 200 for better convergence)')
    parser.add_argument('--imgsz', type=int, default=640, 
                       help='Image size for training. Use 1280 for better small object detection (default: 640)')
    parser.add_argument('--batch', type=int, default=16, help='Batch size (adjust based on GPU memory)')
    parser.add_argument('--device', type=str, default='cpu', help='Device (cpu, cuda, mps, or 0)')
    parser.add_argument('--patience', type=int, default=50, 
                       help='Early stopping patience - epochs to wait before stopping (default: 50)')
    parser.add_argument('--lr0', type=float, default=0.01, help='Initial learning rate (default: 0.01)')
    parser.add_argument('--lrf', type=float, default=0.01, help='Final learning rate factor (default: 0.01)')
    parser.add_argument('--momentum', type=float, default=0.937, help='SGD momentum/Adam beta1 (default: 0.937)')
    parser.add_argument('--weight-decay', type=float, default=0.0005, help='Weight decay (default: 0.0005)')
    parser.add_argument('--warmup-epochs', type=int, default=3, help='Warmup epochs (default: 3)')
    parser.add_argument('--box', type=float, default=7.5, help='Box loss gain (default: 7.5)')
    parser.add_argument('--cls', type=float, default=0.5, help='Class loss gain (default: 0.5)')
    parser.add_argument('--dfl', type=float, default=1.5, help='DFL loss gain (default: 1.5)')
    parser.add_argument('--mosaic', type=float, default=1.0, help='Mosaic augmentation probability (default: 1.0)')
    parser.add_argument('--mixup', type=float, default=0.0, help='Mixup augmentation probability (default: 0.0)')
    parser.add_argument('--copy-paste', type=float, default=0.0, help='Copy-paste augmentation probability (default: 0.0)')
    parser.add_argument('--fliplr', type=float, default=0.5, help='Horizontal flip probability (default: 0.5)')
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
        device=args.device,
        patience=args.patience,
        lr0=args.lr0,
        lrf=args.lrf,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        box=args.box,
        cls=args.cls,
        dfl=args.dfl,
        mosaic=args.mosaic,
        mixup=args.mixup,
        copy_paste=args.copy_paste,
        fliplr=args.fliplr
    )


if __name__ == '__main__':
    main()

