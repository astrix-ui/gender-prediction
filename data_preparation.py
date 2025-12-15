"""
Data Preparation Utilities for Gender Detection System
=====================================================

This module provides utilities for preparing training data, including
person detection from images, crop extraction, and dataset creation.

Author: Computer Vision Engineer
"""

import cv2
import numpy as np
import json
import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import argparse
from ultralytics import YOLO
from tqdm import tqdm
import shutil


class DatasetCreator:
    """
    Create training dataset from raw images by detecting persons and extracting crops
    """
    
    def __init__(self, yolo_model_path: str = "yolov8n.pt"):
        """
        Initialize dataset creator
        
        Args:
            yolo_model_path: Path to YOLO model for person detection
        """
        self.yolo_model = YOLO(yolo_model_path)
        self.conf_threshold = 0.5
        self.min_crop_size = (64, 128)  # Minimum crop size (width, height)
        
    def detect_persons_in_image(self, image_path: str) -> List[Dict]:
        """
        Detect persons in an image and return bounding boxes
        
        Args:
            image_path: Path to input image
            
        Returns:
            List of person detections with bounding boxes
        """
        image = cv2.imread(image_path)
        if image is None:
            return []
        
        # Run YOLO detection
        results = self.yolo_model(image, conf=self.conf_threshold, classes=[0], verbose=False)
        
        persons = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    if box.cls[0] == 0:  # person class
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        
                        # Filter by minimum size
                        if (x2 - x1) >= self.min_crop_size[0] and (y2 - y1) >= self.min_crop_size[1]:
                            persons.append({
                                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                                'confidence': float(box.conf[0])
                            })
        
        return persons
    
    def extract_person_crop(self, image: np.ndarray, bbox: List[int], 
                           target_size: Tuple[int, int] = (128, 256)) -> np.ndarray:
        """
        Extract person crop from image
        
        Args:
            image: Input image
            bbox: Bounding box [x1, y1, x2, y2]
            target_size: Target size for crop (width, height)
            
        Returns:
            Extracted and resized crop
        """
        x1, y1, x2, y2 = bbox
        h, w = image.shape[:2]
        
        # Add padding (10% on each side)
        pad_x = int((x2 - x1) * 0.1)
        pad_y = int((y2 - y1) * 0.1)
        
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(w, x2 + pad_x)
        y2 = min(h, y2 + pad_y)
        
        # Extract crop
        crop = image[y1:y2, x1:x2]
        
        # Resize to target size
        crop = cv2.resize(crop, target_size)
        
        return crop
    
    def process_directory(self, 
                         input_dir: str,
                         output_dir: str,
                         gender_mapping: Dict[str, str],
                         create_annotations: bool = True) -> Dict:
        """
        Process directory of images to create person crops dataset
        
        Args:
            input_dir: Directory containing input images
            output_dir: Directory to save person crops
            gender_mapping: Mapping from subdirectory names to gender labels
            create_annotations: Whether to create annotations file
            
        Returns:
            Statistics about the created dataset
        """
        
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories for each gender
        for gender in set(gender_mapping.values()):
            (output_path / gender.lower()).mkdir(exist_ok=True)
        
        annotations = []
        stats = {'total_images': 0, 'total_crops': 0, 'crops_per_gender': {}}
        
        # Initialize gender stats
        for gender in set(gender_mapping.values()):
            stats['crops_per_gender'][gender] = 0
        
        # Process each subdirectory
        for subdir_name, gender_label in gender_mapping.items():
            subdir_path = input_path / subdir_name
            if not subdir_path.exists():
                print(f"Warning: {subdir_path} does not exist, skipping...")
                continue
            
            print(f"Processing {subdir_name} -> {gender_label}")
            
            # Get all image files
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
            image_files = []
            for ext in image_extensions:
                image_files.extend(subdir_path.glob(f'*{ext}'))
                image_files.extend(subdir_path.glob(f'*{ext.upper()}'))
            
            # Process each image
            for img_idx, image_file in enumerate(tqdm(image_files, desc=f"Processing {subdir_name}")):
                stats['total_images'] += 1
                
                # Detect persons
                persons = self.detect_persons_in_image(str(image_file))
                
                if not persons:
                    continue
                
                # Load image for crop extraction
                image = cv2.imread(str(image_file))
                if image is None:
                    continue
                
                # Extract crops for each detected person
                for person_idx, person in enumerate(persons):
                    crop = self.extract_person_crop(image, person['bbox'])
                    
                    # Save crop
                    crop_filename = f"{image_file.stem}_{person_idx:02d}.jpg"
                    crop_path = output_path / gender_label.lower() / crop_filename
                    cv2.imwrite(str(crop_path), crop)
                    
                    # Update statistics
                    stats['total_crops'] += 1
                    stats['crops_per_gender'][gender_label] += 1
                    
                    # Add to annotations
                    if create_annotations:
                        annotations.append({
                            'image_path': str(crop_path.relative_to(output_path)),
                            'gender': gender_label,
                            'bbox': person['bbox'],
                            'detection_confidence': person['confidence'],
                            'source_image': str(image_file.name),
                            'attributes': {
                                'source_directory': subdir_name
                            }
                        })
        
        # Save annotations
        if create_annotations and annotations:
            annotations_file = output_path / 'annotations.json'
            with open(annotations_file, 'w') as f:
                json.dump(annotations, f, indent=2)
            print(f"Saved annotations to {annotations_file}")
        
        # Print statistics
        print(f"\nDataset Creation Complete!")
        print(f"Total images processed: {stats['total_images']}")
        print(f"Total crops extracted: {stats['total_crops']}")
        print(f"Crops per gender: {stats['crops_per_gender']}")
        
        return stats


def create_balanced_dataset(input_annotations: str, 
                          output_annotations: str,
                          max_samples_per_class: Optional[int] = None):
    """
    Create a balanced dataset by sampling equal numbers from each class
    
    Args:
        input_annotations: Input annotations file
        output_annotations: Output annotations file
        max_samples_per_class: Maximum samples per class (None for minimum class size)
    """
    
    # Load annotations
    with open(input_annotations, 'r') as f:
        annotations = json.load(f)
    
    # Group by gender
    gender_groups = {'Male': [], 'Female': []}
    for ann in annotations:
        if ann['gender'] in gender_groups:
            gender_groups[ann['gender']].append(ann)
    
    print(f"Original distribution:")
    for gender, samples in gender_groups.items():
        print(f"  {gender}: {len(samples)} samples")
    
    # Determine target size
    if max_samples_per_class is None:
        target_size = min(len(samples) for samples in gender_groups.values())
    else:
        target_size = min(max_samples_per_class, 
                         min(len(samples) for samples in gender_groups.values()))
    
    print(f"\nTarget size per class: {target_size}")
    
    # Sample from each group
    balanced_annotations = []
    for gender, samples in gender_groups.items():
        # Shuffle and sample
        np.random.shuffle(samples)
        sampled = samples[:target_size]
        balanced_annotations.extend(sampled)
        print(f"Sampled {len(sampled)} {gender} samples")
    
    # Shuffle final dataset
    np.random.shuffle(balanced_annotations)
    
    # Save balanced annotations
    with open(output_annotations, 'w') as f:
        json.dump(balanced_annotations, f, indent=2)
    
    print(f"\nSaved balanced dataset to {output_annotations}")
    print(f"Total samples: {len(balanced_annotations)}")


def split_dataset(annotations_file: str, 
                 train_ratio: float = 0.7,
                 val_ratio: float = 0.15,
                 test_ratio: float = 0.15,
                 output_dir: str = "data_splits"):
    """
    Split dataset into train/validation/test sets
    
    Args:
        annotations_file: Input annotations file
        train_ratio: Ratio for training set
        val_ratio: Ratio for validation set
        test_ratio: Ratio for test set
        output_dir: Directory to save split files
    """
    
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"
    
    # Load annotations
    with open(annotations_file, 'r') as f:
        annotations = json.load(f)
    
    # Group by gender for stratified split
    gender_groups = {'Male': [], 'Female': []}
    for ann in annotations:
        if ann['gender'] in gender_groups:
            gender_groups[ann['gender']].append(ann)
    
    # Create splits for each gender
    train_data, val_data, test_data = [], [], []
    
    for gender, samples in gender_groups.items():
        np.random.shuffle(samples)
        
        n_train = int(len(samples) * train_ratio)
        n_val = int(len(samples) * val_ratio)
        
        train_data.extend(samples[:n_train])
        val_data.extend(samples[n_train:n_train+n_val])
        test_data.extend(samples[n_train+n_val:])
    
    # Shuffle final splits
    for split_data in [train_data, val_data, test_data]:
        np.random.shuffle(split_data)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save splits
    splits = {
        'train': train_data,
        'val': val_data,
        'test': test_data
    }
    
    for split_name, split_data in splits.items():
        split_file = output_path / f"{split_name}_annotations.json"
        with open(split_file, 'w') as f:
            json.dump(split_data, f, indent=2)
        print(f"Saved {split_name} split: {len(split_data)} samples -> {split_file}")
    
    # Print statistics
    print(f"\nDataset split statistics:")
    for split_name, split_data in splits.items():
        gender_counts = {'Male': 0, 'Female': 0}
        for sample in split_data:
            gender_counts[sample['gender']] += 1
        print(f"{split_name:5}: {len(split_data):5} total "
              f"(Male: {gender_counts['Male']:4}, Female: {gender_counts['Female']:4})")


def validate_dataset(annotations_file: str, data_dir: str):
    """
    Validate dataset by checking file existence and image properties
    
    Args:
        annotations_file: Annotations file to validate
        data_dir: Directory containing the data
    """
    
    with open(annotations_file, 'r') as f:
        annotations = json.load(f)
    
    data_path = Path(data_dir)
    
    print(f"Validating dataset with {len(annotations)} annotations...")
    
    valid_count = 0
    invalid_files = []
    size_stats = []
    gender_counts = {'Male': 0, 'Female': 0}
    
    for ann in tqdm(annotations, desc="Validating"):
        image_path = data_path / ann['image_path']
        
        # Check file existence
        if not image_path.exists():
            invalid_files.append(str(image_path))
            continue
        
        # Try to load image
        image = cv2.imread(str(image_path))
        if image is None:
            invalid_files.append(str(image_path))
            continue
        
        # Record statistics
        h, w = image.shape[:2]
        size_stats.append((w, h))
        gender_counts[ann['gender']] += 1
        valid_count += 1
    
    # Print validation results
    print(f"\nValidation Results:")
    print(f"Valid samples: {valid_count}/{len(annotations)} ({valid_count/len(annotations)*100:.1f}%)")
    print(f"Invalid files: {len(invalid_files)}")
    
    if invalid_files:
        print("First 10 invalid files:")
        for f in invalid_files[:10]:
            print(f"  {f}")
    
    if size_stats:
        widths, heights = zip(*size_stats)
        print(f"\nImage size statistics:")
        print(f"Width  - Min: {min(widths):3}, Max: {max(widths):3}, Avg: {np.mean(widths):.1f}")
        print(f"Height - Min: {min(heights):3}, Max: {max(heights):3}, Avg: {np.mean(heights):.1f}")
    
    print(f"\nGender distribution:")
    for gender, count in gender_counts.items():
        print(f"  {gender}: {count} samples ({count/valid_count*100:.1f}%)")


def main():
    """
    Main function for data preparation utilities
    """
    parser = argparse.ArgumentParser(description='Data Preparation for Gender Detection')
    parser.add_argument('command', choices=['create', 'balance', 'split', 'validate'],
                       help='Command to execute')
    
    # Arguments for 'create' command
    parser.add_argument('--input_dir', type=str,
                       help='Input directory containing images organized by gender')
    parser.add_argument('--output_dir', type=str,
                       help='Output directory for processed data')
    parser.add_argument('--gender_mapping', type=str,
                       help='JSON file with subdirectory to gender mapping')
    
    # Arguments for 'balance' command
    parser.add_argument('--input_annotations', type=str,
                       help='Input annotations file')
    parser.add_argument('--output_annotations', type=str,
                       help='Output annotations file')
    parser.add_argument('--max_samples', type=int,
                       help='Maximum samples per class')
    
    # Arguments for 'split' command
    parser.add_argument('--train_ratio', type=float, default=0.7,
                       help='Training set ratio')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                       help='Validation set ratio')
    parser.add_argument('--test_ratio', type=float, default=0.15,
                       help='Test set ratio')
    parser.add_argument('--split_output_dir', type=str, default='data_splits',
                       help='Output directory for split files')
    
    # Arguments for 'validate' command
    parser.add_argument('--data_dir', type=str,
                       help='Data directory to validate')
    parser.add_argument('--annotations', type=str,
                       help='Annotations file to validate')
    
    args = parser.parse_args()
    
    if args.command == 'create':
        # Load gender mapping
        if args.gender_mapping:
            with open(args.gender_mapping, 'r') as f:
                gender_mapping = json.load(f)
        else:
            # Default mapping
            gender_mapping = {
                'male': 'Male',
                'female': 'Female',
                'men': 'Male',
                'women': 'Female'
            }
        
        # Create dataset
        creator = DatasetCreator()
        stats = creator.process_directory(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            gender_mapping=gender_mapping
        )
        
    elif args.command == 'balance':
        create_balanced_dataset(
            input_annotations=args.input_annotations,
            output_annotations=args.output_annotations,
            max_samples_per_class=args.max_samples
        )
        
    elif args.command == 'split':
        split_dataset(
            annotations_file=args.input_annotations,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            output_dir=args.split_output_dir
        )
        
    elif args.command == 'validate':
        validate_dataset(
            annotations_file=args.annotations,
            data_dir=args.data_dir
        )


if __name__ == "__main__":
    main()