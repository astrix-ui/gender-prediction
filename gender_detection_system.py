"""
YOLO-Based Gender Detection System
==================================

A complete implementation for detecting people and predicting their gender
using YOLOv8 for person detection and a custom CNN for gender classification.

Author: Computer Vision Engineer
"""

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from ultralytics import YOLO
import time
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path

@dataclass
class PersonDetection:
    """Data class to store person detection results"""
    bbox: List[float]  # [x1, y1, x2, y2]
    gender_label: str  # 'Male' or 'Female'
    gender_confidence: float  # 0.0 - 1.0
    detection_confidence: float  # 0.0 - 1.0
    person_id: Optional[int] = None


class GenderClassifier(nn.Module):
    """
    Lightweight CNN for gender classification from person crops
    Input: RGB image of size (3, 256, 128) - Height > Width for person crops
    Output: Binary classification (Male=0, Female=1)
    """
    
    def __init__(self, input_channels: int = 3, num_classes: int = 2):
        super(GenderClassifier, self).__init__()
        
        # Feature extraction backbone
        self.backbone = nn.Sequential(
            # Conv Block 1: 256x128 -> 128x64
            nn.Conv2d(input_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Conv Block 2: 128x64 -> 64x32
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Conv Block 3: 64x32 -> 32x16
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Conv Block 4: 32x16 -> 16x8
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Global Average Pooling: 16x8 -> 1x1
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )
        
    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits


class YOLOGenderDetectionSystem:
    """
    Complete YOLO-based gender detection system
    Combines YOLOv8 for person detection with custom CNN for gender classification
    """
    
    def __init__(self, 
                 yolo_model_path: str = "yolov8n.pt",
                 gender_model_path: Optional[str] = None,
                 device: str = "auto"):
        """
        Initialize the detection system
        
        Args:
            yolo_model_path: Path to YOLO model weights
            gender_model_path: Path to gender classification model weights
            device: Device to run inference on ('cuda', 'cpu', or 'auto')
        """
        
        # Set device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
            
        print(f"Using device: {self.device}")
        
        # Load YOLO model for person detection
        self.yolo_model = YOLO(yolo_model_path)
        print(f"Loaded YOLO model: {yolo_model_path}")
        
        # Initialize gender classification model
        self.gender_model = GenderClassifier()
        if gender_model_path and Path(gender_model_path).exists():
            self.load_gender_model(gender_model_path)
        else:
            print("Gender model not loaded - will need to train first")
            
        self.gender_model.to(self.device)
        self.gender_model.eval()
        
        # Configuration
        self.yolo_conf_threshold = 0.5
        self.yolo_iou_threshold = 0.4
        self.min_bbox_size = 32
        self.crop_size = (128, 256)  # (width, height)
        
        # ImageNet normalization for gender model
        self.normalize_mean = [0.485, 0.456, 0.406]
        self.normalize_std = [0.229, 0.224, 0.225]
        
    def load_gender_model(self, model_path: str):
        """Load pre-trained gender classification model"""
        checkpoint = torch.load(model_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            self.gender_model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.gender_model.load_state_dict(checkpoint)
        print(f"Loaded gender model: {model_path}")
        
    def save_gender_model(self, model_path: str, optimizer=None, epoch=None, loss=None):
        """Save gender classification model"""
        checkpoint = {
            'model_state_dict': self.gender_model.state_dict(),
            'epoch': epoch,
            'loss': loss
        }
        if optimizer:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
            
        torch.save(checkpoint, model_path)
        print(f"Saved gender model: {model_path}")
        
    def preprocess_frame(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess input frame for YOLO detection
        
        Args:
            image: Input image as numpy array (BGR format)
            
        Returns:
            Preprocessed image
        """
        # Convert BGR to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image
        
    def filter_person_detections(self, results) -> List[Dict]:
        """
        Filter YOLO results to keep only person detections
        
        Args:
            results: YOLO detection results
            
        Returns:
            List of person detection dictionaries
        """
        persons = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Filter for person class (class_id = 0) and confidence
                    if box.cls[0] == 0 and box.conf[0] > self.yolo_conf_threshold:
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        
                        # Filter out very small detections
                        if (x2 - x1) > self.min_bbox_size and (y2 - y1) > self.min_bbox_size:
                            persons.append({
                                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                                'conf': float(box.conf[0])
                            })
        
        return persons
        
    def extract_person_crop(self, image: np.ndarray, bbox: List[int]) -> np.ndarray:
        """
        Extract and preprocess person crop from image
        
        Args:
            image: Input image
            bbox: Bounding box [x1, y1, x2, y2]
            
        Returns:
            Preprocessed crop ready for gender classification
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
        
        # Resize to fixed size
        crop = cv2.resize(crop, self.crop_size)
        
        return crop
        
    def preprocess_crop_for_gender(self, crop: np.ndarray) -> torch.Tensor:
        """
        Preprocess crop for gender classification model
        
        Args:
            crop: Person crop as numpy array
            
        Returns:
            Preprocessed tensor ready for model
        """
        # Convert to float and normalize to [0, 1]
        crop = crop.astype(np.float32) / 255.0
        
        # Apply ImageNet normalization
        for i in range(3):
            crop[:, :, i] = (crop[:, :, i] - self.normalize_mean[i]) / self.normalize_std[i]
        
        # Convert to tensor and add batch dimension
        crop_tensor = torch.FloatTensor(crop).permute(2, 0, 1).unsqueeze(0)
        return crop_tensor.to(self.device)
        
    def predict_gender(self, crop: np.ndarray) -> Dict[str, float]:
        """
        Predict gender from person crop
        
        Args:
            crop: Person crop image
            
        Returns:
            Dictionary with gender label and confidence
        """
        processed_crop = self.preprocess_crop_for_gender(crop)
        
        with torch.no_grad():
            logits = self.gender_model(processed_crop)
            probs = F.softmax(logits, dim=1)
            pred_idx = torch.argmax(probs, dim=1).item()
            confidence = probs[0][pred_idx].item()
        
        label = 'Male' if pred_idx == 0 else 'Female'
        return {'label': label, 'confidence': confidence}
        
    def detect_and_classify(self, image: np.ndarray) -> List[PersonDetection]:
        """
        Complete detection and classification pipeline
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            List of PersonDetection objects
        """
        # Preprocess frame
        processed_frame = self.preprocess_frame(image)
        
        # Detect persons with YOLO
        yolo_results = self.yolo_model(
            processed_frame,
            conf=self.yolo_conf_threshold,
            iou=self.yolo_iou_threshold,
            classes=[0],  # person class only
            verbose=False
        )
        
        persons = self.filter_person_detections(yolo_results)
        
        # Classify gender for each person
        results = []
        for person in persons:
            crop = self.extract_person_crop(image, person['bbox'])
            gender_pred = self.predict_gender(crop)
            
            results.append(PersonDetection(
                bbox=person['bbox'],
                gender_label=gender_pred['label'],
                gender_confidence=gender_pred['confidence'],
                detection_confidence=person['conf']
            ))
        
        return results
        
    def process_video(self, video_path: str, output_path: Optional[str] = None) -> List[Dict]:
        """
        Process entire video file
        
        Args:
            video_path: Path to input video
            output_path: Path to save output video (optional)
            
        Returns:
            List of frame results
        """
        cap = cv2.VideoCapture(video_path)
        
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_results = []
        frame_id = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Process frame
            detections = self.detect_and_classify(frame)
            
            # Store results
            frame_result = {
                'frame_id': frame_id,
                'timestamp': frame_id / cap.get(cv2.CAP_PROP_FPS),
                'total_persons': len(detections),
                'detections': [
                    {
                        'bbox': det.bbox,
                        'gender': det.gender_label,
                        'gender_confidence': det.gender_confidence,
                        'detection_confidence': det.detection_confidence
                    }
                    for det in detections
                ]
            }
            frame_results.append(frame_result)
            
            # Draw results on frame if saving output
            if output_path:
                annotated_frame = self.draw_detections(frame, detections)
                out.write(annotated_frame)
            
            frame_id += 1
            
            if frame_id % 30 == 0:  # Print progress every 30 frames
                print(f"Processed {frame_id} frames...")
        
        cap.release()
        if output_path:
            out.release()
            
        return frame_results
        
    def draw_detections(self, image: np.ndarray, detections: List[PersonDetection]) -> np.ndarray:
        """
        Draw detection results on image
        
        Args:
            image: Input image
            detections: List of detection results
            
        Returns:
            Annotated image
        """
        annotated = image.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            
            # Choose color based on gender
            color = (255, 0, 0) if det.gender_label == 'Male' else (0, 0, 255)  # Blue for Male, Red for Female
            
            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{det.gender_label} {det.gender_confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            cv2.rectangle(annotated, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), color, -1)
            cv2.putText(annotated, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return annotated


def main():
    """
    Example usage of the YOLO Gender Detection System
    """
    # Initialize system
    system = YOLOGenderDetectionSystem()
    
    # Test with a sample image
    sample_image_path = "sample_image.jpg"
    if Path(sample_image_path).exists():
        image = cv2.imread(sample_image_path)
        detections = system.detect_and_classify(image)
        
        print(f"Found {len(detections)} persons:")
        for i, det in enumerate(detections):
            print(f"Person {i+1}: {det.gender_label} "
                  f"(confidence: {det.gender_confidence:.3f})")
        
        # Save annotated image
        annotated = system.draw_detections(image, detections)
        cv2.imwrite("annotated_result.jpg", annotated)
        print("Saved annotated result to annotated_result.jpg")
    else:
        print(f"Sample image {sample_image_path} not found")


if __name__ == "__main__":
    main()