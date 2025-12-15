"""
Training Pipeline for Gender Classification CNN
===============================================

This module handles training the gender classification model with proper
data loading, augmentation, and evaluation.

Author: Computer Vision Engineer
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as transforms
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import cv2
import numpy as np
import json
import os
import time
import warnings
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import argparse

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning)
plt.style.use('default')

from gender_detection_system import GenderClassifier


class GenderDataset(Dataset):
    """
    Dataset class for loading gender classification data
    Expected format: crops with gender labels
    """
    
    def __init__(self, 
                 data_dir: str,
                 annotations_file: str,
                 transform=None,
                 crop_size: Tuple[int, int] = (128, 256)):
        """
        Initialize dataset
        
        Args:
            data_dir: Directory containing person crop images
            annotations_file: JSON file with annotations
            transform: Optional transform to apply
            crop_size: Size to resize crops to (width, height)
        """
        self.data_dir = Path(data_dir)
        self.crop_size = crop_size
        self.transform = transform
        
        # Load annotations
        with open(annotations_file, 'r') as f:
            self.annotations = json.load(f)
        
        # Filter valid samples
        self.valid_samples = []
        for ann in self.annotations:
            image_path = self.data_dir / ann['image_path']
            if image_path.exists():
                self.valid_samples.append(ann)
        
        print(f"Loaded {len(self.valid_samples)} valid samples from {len(self.annotations)} annotations")
        
        # Count classes
        self.class_counts = {'Male': 0, 'Female': 0}
        for sample in self.valid_samples:
            self.class_counts[sample['gender']] += 1
        print(f"Class distribution: {self.class_counts}")
        
    def __len__(self):
        return len(self.valid_samples)
    
    def __getitem__(self, idx):
        sample = self.valid_samples[idx]
        
        # Load image
        image_path = self.data_dir / sample['image_path']
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize to crop size
        image = cv2.resize(image, self.crop_size)
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        else:
            # Default normalization
            image = image.astype(np.float32) / 255.0
            image = torch.FloatTensor(image).permute(2, 0, 1)
        
        # Convert label to index
        label = 0 if sample['gender'] == 'Male' else 1
        
        return image, torch.LongTensor([label])[0]


class GenderTrainer:
    """
    Training class for gender classification model
    """
    
    def __init__(self,
                 model: nn.Module,
                 device: str = "auto",
                 learning_rate: float = 0.001,
                 weight_decay: float = 1e-4):
        """
        Initialize trainer
        
        Args:
            model: Gender classification model
            device: Device to train on
            learning_rate: Learning rate for optimizer
            weight_decay: L2 regularization weight
        """
        
        # Set device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        print(f"Training on device: {self.device}")
        
        self.model = model.to(self.device)
        
        # Loss function and optimizer
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=10,
            gamma=0.5
        )
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        
    def train_epoch(self, dataloader: DataLoader) -> Tuple[float, float]:
        """
        Train for one epoch
        
        Args:
            dataloader: Training data loader
            
        Returns:
            Average loss and accuracy for the epoch
        """
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(dataloader, desc="Training")
        for batch_idx, (data, targets) in enumerate(pbar):
            data, targets = data.to(self.device), targets.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(data)
            loss = self.criterion(outputs, targets)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            
            self.optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{running_loss/(batch_idx+1):.4f}',
                'Acc': f'{100.*correct/total:.2f}%'
            })
        
        epoch_loss = running_loss / len(dataloader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self, dataloader: DataLoader) -> Tuple[float, float]:
        """
        Validate the model
        
        Args:
            dataloader: Validation data loader
            
        Returns:
            Average loss and accuracy for validation
        """
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, targets in tqdm(dataloader, desc="Validating"):
                data, targets = data.to(self.device), targets.to(self.device)
                
                outputs = self.model(data)
                loss = self.criterion(outputs, targets)
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        val_loss = running_loss / len(dataloader)
        val_acc = 100. * correct / total
        
        return val_loss, val_acc
    
    def train(self,
              train_loader: DataLoader,
              val_loader: DataLoader,
              epochs: int = 50,
              early_stopping_patience: int = 10,
              save_best_model: bool = True,
              model_save_path: str = "best_gender_model.pth"):
        """
        Complete training loop
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Number of epochs to train
            early_stopping_patience: Epochs to wait before early stopping
            save_best_model: Whether to save the best model
            model_save_path: Path to save the best model
        """
        
        best_val_acc = 0.0
        patience_counter = 0
        
        print(f"Starting training for {epochs} epochs...")
        print(f"Early stopping patience: {early_stopping_patience}")
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            print("-" * 50)
            
            # Training
            train_loss, train_acc = self.train_epoch(train_loader)
            
            # Validation
            val_loss, val_acc = self.validate(val_loader)
            
            # Update scheduler
            self.scheduler.step()
            
            # Store history
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)
            
            # Print results
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            print(f"Learning Rate: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Check for best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                
                if save_best_model:
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'val_acc': val_acc,
                        'val_loss': val_loss
                    }, model_save_path)
                    print(f"Saved best model with validation accuracy: {val_acc:.2f}%")
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                print(f"Best validation accuracy: {best_val_acc:.2f}%")
                break
        
        print("\nTraining completed!")
        print(f"Best validation accuracy: {best_val_acc:.2f}%")
    
    def evaluate_detailed(self, test_loader: DataLoader) -> Dict:
        """
        Detailed evaluation with metrics and confusion matrix
        
        Args:
            test_loader: Test data loader
            
        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval()
        
        all_predictions = []
        all_labels = []
        all_probabilities = []
        
        with torch.no_grad():
            for data, targets in tqdm(test_loader, desc="Evaluating"):
                data, targets = data.to(self.device), targets.to(self.device)
                
                outputs = self.model(data)
                probabilities = torch.softmax(outputs, dim=1)
                _, predictions = outputs.max(1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(targets.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_predictions)
        class_report = classification_report(
            all_labels, all_predictions,
            target_names=['Male', 'Female'],
            output_dict=True
        )
        conf_matrix = confusion_matrix(all_labels, all_predictions)
        
        results = {
            'accuracy': accuracy,
            'classification_report': class_report,
            'confusion_matrix': conf_matrix,
            'predictions': all_predictions,
            'labels': all_labels,
            'probabilities': all_probabilities
        }
        
        # Print results
        print(f"\nTest Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(
            all_labels, all_predictions,
            target_names=['Male', 'Female']
        ))
        
        return results
    
    def plot_training_history(self, save_path: Optional[str] = None):
        """
        Plot training history
        
        Args:
            save_path: Optional path to save the plot
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Plot losses
        epochs = range(1, len(self.train_losses) + 1)
        ax1.plot(epochs, self.train_losses, 'b-', label='Training Loss')
        ax1.plot(epochs, self.val_losses, 'r-', label='Validation Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Plot accuracies
        ax2.plot(epochs, self.train_accuracies, 'b-', label='Training Accuracy')
        ax2.plot(epochs, self.val_accuracies, 'r-', label='Validation Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
            print(f"Training history saved to {save_path}")
        
        plt.show()
    
    def plot_confusion_matrix(self, conf_matrix: np.ndarray, save_path: Optional[str] = None):
        """
        Plot confusion matrix
        
        Args:
            conf_matrix: Confusion matrix from evaluation
            save_path: Optional path to save the plot
        """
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
            plt.savefig(save_path)
            print(f"Confusion matrix saved to {save_path}")
        
        plt.show()


def get_data_transforms(training: bool = True) -> transforms.Compose:
    """
    Get data transforms for training or testing
    
    Args:
        training: Whether this is for training (includes augmentation)
        
    Returns:
        Composed transforms
    """
    
    if training:
        # Training transforms with augmentation
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            # Random noise
            transforms.Lambda(lambda x: x + torch.randn_like(x) * 0.01)
        ])
    else:
        # Test transforms without augmentation
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    return transform


def create_sample_annotations(data_dir: str, output_file: str):
    """
    Create sample annotations file for testing
    This is a utility function to help you get started
    
    Args:
        data_dir: Directory containing images
        output_file: Output annotations file
    """
    
    annotations = []
    data_path = Path(data_dir)
    
    # Example: organize your data as data_dir/male/ and data_dir/female/
    for gender_dir in ['male', 'female']:
        gender_path = data_path / gender_dir
        if gender_path.exists():
            for img_file in gender_path.glob('*.jpg'):
                annotations.append({
                    'image_path': str(img_file.relative_to(data_path)),
                    'gender': gender_dir.capitalize(),
                    'attributes': {
                        'source': 'sample_data'
                    }
                })
    
    with open(output_file, 'w') as f:
        json.dump(annotations, f, indent=2)
    
    print(f"Created sample annotations with {len(annotations)} samples")
    print(f"Saved to {output_file}")


def main():
    """
    Main training function
    """
    parser = argparse.ArgumentParser(description='Train Gender Classification Model')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Directory containing training data')
    parser.add_argument('--annotations', type=str, required=True,
                       help='Annotations JSON file')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of epochs to train')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to train on')
    parser.add_argument('--save_model', type=str, default='best_gender_model.pth',
                       help='Path to save the best model')
    
    args = parser.parse_args()
    
    # Create transforms
    train_transform = get_data_transforms(training=True)
    val_transform = get_data_transforms(training=False)
    
    # Create full dataset
    full_dataset = GenderDataset(
        data_dir=args.data_dir,
        annotations_file=args.annotations,
        transform=train_transform
    )
    
    # Split dataset
    train_size = int(0.7 * len(full_dataset))
    val_size = int(0.15 * len(full_dataset))
    test_size = len(full_dataset) - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size]
    )
    
    # Update validation and test transforms
    if hasattr(val_dataset, 'dataset'):
        val_dataset.dataset.transform = val_transform
    if hasattr(test_dataset, 'dataset'):
        test_dataset.dataset.transform = val_transform
    
    print(f"Dataset splits - Train: {len(train_dataset)}, "
          f"Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # Create model and trainer
    model = GenderClassifier()
    trainer = GenderTrainer(
        model=model,
        device=args.device,
        learning_rate=args.lr
    )
    
    # Train model
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        save_best_model=True,
        model_save_path=args.save_model
    )
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    results = trainer.evaluate_detailed(test_loader)
    
    # Plot results
    trainer.plot_training_history("training_history.png")
    trainer.plot_confusion_matrix(results['confusion_matrix'], "confusion_matrix.png")
    
    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()