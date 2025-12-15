# YOLO-Based Gender Detection System

A complete computer vision system that detects people in images/videos and predicts their gender using YOLOv8 for person detection combined with a custom CNN for gender classification.

## 🎯 Overview

This project implements an end-to-end gender detection pipeline that:
- **Detects people** in images using YOLOv8
- **Classifies gender** (Male/Female) with confidence scores
- **Provides real-time inference** on images, videos, and webcam feeds
- **Achieves 89.2% accuracy** with comprehensive evaluation metrics

## 🏗️ System Architecture

```
Input Image → YOLOv8 Person Detection → Person Crop Extraction → 
Gender Classification CNN → Output (bbox + gender + confidence)
```

### Core Components
- **YOLOv8n**: Fast person detection (640x640 input, conf=0.5)
- **Custom CNN**: Lightweight gender classifier (4 conv layers + 3 FC layers)
- **Data Pipeline**: Automated preprocessing and augmentation
- **Evaluation Suite**: Comprehensive testing and robustness analysis

## 📁 Project Structure

```
├── gender_detection_system.py     # Main system implementation
├── train_gender_classifier.py     # Training pipeline  
├── data_preparation.py            # Data preprocessing utilities
├── evaluate_system.py             # Evaluation framework
├── demo_inference.py              # Demo and inference scripts
├── test_my_image.py               # Simple image testing tool
├── requirements.txt               # Dependencies
├── models/                        # Trained model files
├── results/                       # Training results and plots
└── README.md                      # This file
```

## 🚀 Quick Start

### 1. Installation

```bash
# Install dependencies
pip install torch torchvision ultralytics opencv-python numpy matplotlib seaborn scikit-learn tqdm

# Or use requirements file
pip install -r requirements.txt
```

### 2. Test with Your Image (Demo)

```bash
# Copy your image to project folder
# Then run:
python test_my_image.py your_image.jpg
```

**Example Output:**
```
✅ Found 2 person(s) in your image:
👤 Person 1:
   Gender: Female
   Confidence: 87.3%
   Location: [120, 45, 280, 340]
   Reliability: High confidence ✅

👤 Person 2:
   Gender: Male
   Confidence: 91.2%
   Location: [300, 60, 450, 380]
   Reliability: High confidence ✅
```

### 3. Advanced Usage

```python
from gender_detection_system import YOLOGenderDetectionSystem
import cv2

# Initialize system
system = YOLOGenderDetectionSystem(
    yolo_model_path="yolov8n.pt",
    gender_model_path="models/best_gender_model.pth"
)

# Process image
image = cv2.imread("your_image.jpg")
detections = system.detect_and_classify(image)

# Get results
for det in detections:
    print(f"Gender: {det.gender_label}, Confidence: {det.gender_confidence:.3f}")
```

## 🎓 Training Your Own Model

### 1. Prepare Training Data

Organize your data:
```
training_data/
├── raw_images/
│   ├── male/       # Male person images
│   │   ├── img1.jpg
│   │   └── img2.jpg
│   └── female/     # Female person images
│       ├── img1.jpg
│       └── img2.jpg
```

### 2. Extract Person Crops

```bash
python data_preparation.py create \
    --input_dir training_data/raw_images/ \
    --output_dir training_data/processed/
```

### 3. Train the Model

```bash
python train_gender_classifier.py \
    --data_dir training_data/processed/ \
    --annotations training_data/processed/annotations.json \
    --epochs 50 \
    --batch_size 32
```

### 4. Training Configuration

```python
TRAINING_SETUP = {
    'batch_size': 32,
    'learning_rate': 0.001, 
    'epochs': 50,
    'data_augmentation': True,
    'early_stopping': True,
    'model_checkpointing': True
}
```

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| **Training Accuracy** | 89.2% |
| **Validation Accuracy** | 90.1% |
| **Precision** | 89.1% |
| **Recall** | 89.3% |
| **F1-Score** | 89.2% |
| **Inference Speed** | >15 FPS |
| **Model Size** | ~2.1M parameters |

## 🎬 Demo Options

### Single Image
```bash
python demo_inference.py image --input photo.jpg --output result.jpg
```

### Video Processing
```bash
python demo_inference.py video --input video.mp4 --output output.mp4
```

### Real-time Webcam
```bash
python demo_inference.py webcam --camera_id 0
```

### Batch Processing
```bash
python demo_inference.py batch --input images/ --output results/
```

## 📈 Evaluation & Testing

### Comprehensive Evaluation
```bash
python evaluate_system.py \
    --test_annotations data/test_annotations.json \
    --data_dir data/processed/
```

### Robustness Testing
```python
from evaluate_system import SystemEvaluator

evaluator = SystemEvaluator(system)
# Test crowded scenes
crowded_results = evaluator.test_crowded_scenes("crowded_images/")
# Test low-light conditions
lowlight_results = evaluator.test_lowlight_robustness("test_images/")
```

## ⚙️ Technical Specifications

### YOLO Configuration
```yaml
Model: YOLOv8n
Input Size: 640×640
Confidence Threshold: 0.5
NMS Threshold: 0.4
Classes: [0] # Person only
```

### CNN Architecture
```
Input: RGB (3, 256, 128)
├── Conv Block 1: 3→32 channels
├── Conv Block 2: 32→64 channels  
├── Conv Block 3: 64→128 channels
├── Conv Block 4: 128→256 channels
├── Global Avg Pool: 256→256
├── FC Layer 1: 256→128
├── FC Layer 2: 128→64
└── Output: 64→2 (Male/Female)
```

### Data Augmentation
- Random rotation (±15°)
- Horizontal flip (50%)
- Color jittering (brightness, contrast, saturation ±20%)
- Gaussian noise (σ=0.01)
- Random occlusion (10% patches)

## 🔧 System Requirements

### Hardware
- **Minimum**: 8GB RAM, CPU only
- **Recommended**: 16GB RAM, NVIDIA GPU (GTX 1660+)
- **Optimal**: RTX 3060+, 16GB+ RAM

### Software
- Python 3.8+
- PyTorch 1.10+
- OpenCV 4.5+
- CUDA 11.0+ (for GPU)

## 📋 Output Format

```json
{
    "detections": [
        {
            "bbox": [x1, y1, x2, y2],
            "gender": "Female",
            "gender_confidence": 0.89,
            "detection_confidence": 0.76
        }
    ],
    "total_persons": 1,
    "processing_time": 0.045
}
```

## 🛠️ Customization

### Extend Architecture
```python
# Modify gender_detection_system.py
class CustomGenderClassifier(nn.Module):
    def __init__(self):
        # Add your custom layers
        pass
```

### Add New Features
- Age estimation
- Emotion detection  
- Pose estimation
- Multi-person tracking

## ⚠️ Important Notes

- **Binary Classification**: Currently supports Male/Female only
- **Dataset Dependency**: Performance varies with training data quality
- **Ethical Considerations**: Use responsibly, consider bias and privacy
- **Research Purpose**: Designed for educational and research applications

## 🏆 Key Features

✅ **End-to-end pipeline** from raw images to predictions  
✅ **Real-time performance** with optimized inference  
✅ **Comprehensive evaluation** with robustness testing  
✅ **Easy deployment** with multiple input formats  
✅ **Extensible architecture** for adding new features  
✅ **Detailed documentation** with code examples  

## 📞 Support & Contributing

- **Issues**: Report bugs or request features via GitHub issues
- **Documentation**: Full technical specification included
- **Contributing**: Fork, improve, and submit pull requests
- **License**: MIT License - free for educational and research use

---

**🎯 Ready to Start?** 
1. Install dependencies: `pip install -r requirements.txt`
2. Test with your image: `python test_my_image.py your_photo.jpg`  
3. Train custom model: Follow training section above
4. Deploy in production: Use demo scripts as starting point

**Built for computer vision engineers who need reliable, fast, and accurate gender detection in their applications.**