"""
Evaluation Framework for YOLO Gender Detection System
===================================================

This module provides comprehensive evaluation tools including
robustness testing, performance metrics, and visualization.

Author: Computer Vision Engineer
"""

import cv2
import torch
import numpy as np
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from tqdm import tqdm
import time
from gender_detection_system import YOLOGenderDetectionSystem


class SystemEvaluator:
    """
    Comprehensive evaluation framework for the gender detection system
    """
    
    def __init__(self, system: YOLOGenderDetectionSystem):
        """
        Initialize evaluator
        
        Args:
            system: Initialized YOLO gender detection system
        """
        self.system = system
        
    def evaluate_on_dataset(self, test_annotations: str, data_dir: str) -> Dict:
        """
        Evaluate system on annotated test dataset
        
        Args:
            test_annotations: Test annotations file
            data_dir: Directory containing test data
            
        Returns:
            Dictionary with evaluation results
        """
        with open(test_annotations, 'r') as f:
            annotations = json.load(f)
        
        data_path = Path(data_dir)
        
        all_predictions = []
        all_labels = []
        all_confidences = []
        inference_times = []
        
        print(f"Evaluating on {len(annotations)} test samples...")
        
        for ann in tqdm(annotations, desc="Evaluating"):
            image_path = data_path / ann['image_path']
            
            if not image_path.exists():
                continue
                
            # Load image
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            
            # Measure inference time
            start_time = time.time()
            detections = self.system.detect_and_classify(image)
            inference_time = time.time() - start_time
            inference_times.append(inference_time)
            
            # Get ground truth
            true_label = 0 if ann['gender'] == 'Male' else 1
            all_labels.append(true_label)
            
            # Get prediction (assume single person per crop)
            if detections:
                pred_label = 0 if detections[0].gender_label == 'Male' else 1
                confidence = detections[0].gender_confidence
            else:
                pred_label = 0  # Default to Male if no detection
                confidence = 0.5
            
            all_predictions.append(pred_label)
            all_confidences.append(confidence)
        
        # Calculate metrics
        results = self._calculate_metrics(all_labels, all_predictions, all_confidences)
        results['inference_time'] = {
            'mean': np.mean(inference_times),
            'std': np.std(inference_times),
            'median': np.median(inference_times)
        }
        
        return results
    
    def _calculate_metrics(self, y_true: List[int], y_pred: List[int], 
                          y_conf: List[float]) -> Dict:
        """Calculate comprehensive metrics"""
        
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted')
        recall = recall_score(y_true, y_pred, average='weighted')
        f1 = f1_score(y_true, y_pred, average='weighted')
        
        # Per-class metrics
        class_report = classification_report(
            y_true, y_pred,
            target_names=['Male', 'Female'],
            output_dict=True
        )
        
        # Confusion matrix
        conf_matrix = confusion_matrix(y_true, y_pred)
        
        # AUC (if we have confidence scores)
        try:
            # Convert confidences to probabilities for class 1 (Female)
            y_proba = [conf if pred == 1 else 1-conf 
                      for pred, conf in zip(y_pred, y_conf)]
            auc = roc_auc_score(y_true, y_proba)
        except:
            auc = None
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc': auc,
            'classification_report': class_report,
            'confusion_matrix': conf_matrix,
            'total_samples': len(y_true)
        }
    
    def test_crowded_scenes(self, crowded_images_dir: str) -> Dict:
        """
        Test performance on crowded scenes
        
        Args:
            crowded_images_dir: Directory with crowded scene images
            
        Returns:
            Performance metrics for crowded scenes
        """
        crowded_path = Path(crowded_images_dir)
        image_files = list(crowded_path.glob('*.jpg')) + list(crowded_path.glob('*.png'))
        
        total_detections = 0
        detection_counts = []
        inference_times = []
        
        print(f"Testing on {len(image_files)} crowded scenes...")
        
        for img_file in tqdm(image_files, desc="Processing crowded scenes"):
            image = cv2.imread(str(img_file))
            if image is None:
                continue
            
            start_time = time.time()
            detections = self.system.detect_and_classify(image)
            inference_time = time.time() - start_time
            
            inference_times.append(inference_time)
            detection_counts.append(len(detections))
            total_detections += len(detections)
        
        return {
            'total_images': len(image_files),
            'total_detections': total_detections,
            'avg_detections_per_image': np.mean(detection_counts),
            'max_detections_per_image': np.max(detection_counts),
            'avg_inference_time': np.mean(inference_times),
            'detection_distribution': detection_counts
        }
    
    def test_lowlight_robustness(self, test_images_dir: str, 
                               brightness_factors: List[float] = [0.3, 0.5, 0.7]) -> Dict:
        """
        Test robustness to low-light conditions
        
        Args:
            test_images_dir: Directory with test images
            brightness_factors: List of brightness reduction factors
            
        Returns:
            Performance metrics for different lighting conditions
        """
        test_path = Path(test_images_dir)
        image_files = list(test_path.glob('*.jpg')) + list(test_path.glob('*.png'))
        
        results = {}
        
        for factor in brightness_factors:
            print(f"Testing with brightness factor {factor}...")
            
            detections_per_image = []
            inference_times = []
            
            for img_file in tqdm(image_files, desc=f"Brightness {factor}"):
                image = cv2.imread(str(img_file))
                if image is None:
                    continue
                
                # Reduce brightness
                dark_image = (image * factor).astype(np.uint8)
                
                start_time = time.time()
                detections = self.system.detect_and_classify(dark_image)
                inference_time = time.time() - start_time
                
                detections_per_image.append(len(detections))
                inference_times.append(inference_time)
            
            results[f'brightness_{factor}'] = {
                'avg_detections': np.mean(detections_per_image),
                'avg_inference_time': np.mean(inference_times),
                'detection_rates': detections_per_image
            }
        
        return results
    
    def benchmark_performance(self, test_images: List[str], 
                            num_runs: int = 100) -> Dict:
        """
        Benchmark inference performance
        
        Args:
            test_images: List of test image paths
            num_runs: Number of runs for benchmarking
            
        Returns:
            Performance benchmark results
        """
        
        # Load test images
        images = []
        for img_path in test_images[:10]:  # Limit to 10 images
            img = cv2.imread(img_path)
            if img is not None:
                images.append(img)
        
        if not images:
            return {'error': 'No valid test images found'}
        
        print(f"Benchmarking with {len(images)} images, {num_runs} runs each...")
        
        all_times = []
        
        # Warmup
        for _ in range(5):
            _ = self.system.detect_and_classify(images[0])
        
        # Benchmark
        for run in tqdm(range(num_runs), desc="Benchmarking"):
            img = images[run % len(images)]
            
            start_time = time.time()
            detections = self.system.detect_and_classify(img)
            end_time = time.time()
            
            all_times.append(end_time - start_time)
        
        return {
            'mean_time': np.mean(all_times),
            'std_time': np.std(all_times),
            'min_time': np.min(all_times),
            'max_time': np.max(all_times),
            'median_time': np.median(all_times),
            'fps': 1.0 / np.mean(all_times),
            'all_times': all_times
        }


class VisualizationTools:
    """
    Tools for visualizing evaluation results
    """
    
    @staticmethod
    def plot_confusion_matrix(conf_matrix: np.ndarray, 
                            save_path: Optional[str] = None):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            conf_matrix,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['Male', 'Female'],
            yticklabels=['Male', 'Female']
        )
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    @staticmethod
    def plot_performance_comparison(results_dict: Dict[str, Dict],
                                  save_path: Optional[str] = None):
        """Plot performance comparison across different conditions"""
        
        conditions = list(results_dict.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        
        x = np.arange(len(conditions))
        width = 0.2
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for i, metric in enumerate(metrics):
            values = [results_dict[cond].get(metric, 0) for cond in conditions]
            ax.bar(x + i*width, values, width, label=metric)
        
        ax.set_xlabel('Test Conditions')
        ax.set_ylabel('Score')
        ax.set_title('Performance Comparison Across Conditions')
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(conditions)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    @staticmethod
    def plot_inference_time_distribution(times: List[float],
                                       save_path: Optional[str] = None):
        """Plot inference time distribution"""
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Histogram
        ax1.hist(times, bins=30, alpha=0.7, edgecolor='black')
        ax1.set_xlabel('Inference Time (seconds)')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Inference Time Distribution')
        ax1.grid(True, alpha=0.3)
        
        # Box plot
        ax2.boxplot(times)
        ax2.set_ylabel('Inference Time (seconds)')
        ax2.set_title('Inference Time Statistics')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


def main():
    """Example evaluation workflow"""
    
    # Initialize system (you'll need trained models)
    system = YOLOGenderDetectionSystem(
        yolo_model_path="yolov8n.pt",
        gender_model_path="best_gender_model.pth"
    )
    
    # Initialize evaluator
    evaluator = SystemEvaluator(system)
    
    # Example evaluation on test set
    print("Evaluating on test dataset...")
    test_results = evaluator.evaluate_on_dataset(
        test_annotations="data_splits/test_annotations.json",
        data_dir="processed_data"
    )
    
    print(f"Test Accuracy: {test_results['accuracy']:.4f}")
    print(f"Test F1-Score: {test_results['f1_score']:.4f}")
    
    # Visualize results
    viz = VisualizationTools()
    viz.plot_confusion_matrix(test_results['confusion_matrix'])
    
    print("\nEvaluation completed!")


if __name__ == "__main__":
    main()