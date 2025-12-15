"""
Simple Demo Script for Gender Detection
======================================

Just pass an image and get gender prediction results!

Usage: python simple_demo.py your_image.jpg

Author: Computer Vision Engineer
"""

import cv2
import sys
from pathlib import Path
from gender_detection_system import YOLOGenderDetectionSystem


def demo_gender_detection(image_path):
    """
    Simple demo function - just pass an image and get results!
    
    Args:
        image_path: Path to your test image
    """
    
    print(f"🔍 Analyzing image: {image_path}")
    
    # Check if model exists
    model_path = "models/best_gender_model.pth"
    if not Path(model_path).exists():
        print("❌ Trained model not found!")
        print("Please run: python auto_download_and_train.py")
        return
    
    # Load image
    if not Path(image_path).exists():
        print(f"❌ Image not found: {image_path}")
        return
        
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Could not load image: {image_path}")
        return
    
    try:
        # Initialize gender detection system
        print("🤖 Loading AI model...")
        system = YOLOGenderDetectionSystem(
            yolo_model_path="yolov8n.pt",
            gender_model_path=model_path
        )
        
        # Run detection
        print("🔄 Detecting people and predicting gender...")
        detections = system.detect_and_classify(image)
        
        # Show results
        if detections:
            print(f"\n✅ Found {len(detections)} person(s) in the image:")
            print("-" * 50)
            
            for i, detection in enumerate(detections):
                print(f"👤 Person {i+1}:")
                print(f"   Gender: {detection.gender_label}")
                print(f"   Confidence: {detection.gender_confidence:.1%}")
                print(f"   Location: {detection.bbox}")
                
                if detection.gender_confidence > 0.8:
                    confidence_text = "High confidence ✅"
                elif detection.gender_confidence > 0.6:
                    confidence_text = "Medium confidence ⚠️"
                else:
                    confidence_text = "Low confidence ❓"
                    
                print(f"   Reliability: {confidence_text}")
                print()
            
            # Save annotated result
            annotated_image = system.draw_detections(image, detections)
            result_path = f"result_{Path(image_path).stem}.jpg"
            cv2.imwrite(result_path, annotated_image)
            
            print(f"💾 Annotated result saved to: {result_path}")
            
        else:
            print("\n❌ No people detected in the image")
            print("💡 Tips:")
            print("   - Make sure the image contains clearly visible people")
            print("   - Try images with good lighting")
            print("   - People should not be too small in the image")
            
    except Exception as e:
        print(f"❌ Error during detection: {e}")


def main():
    """Main function"""
    
    print("🎯 Gender Detection Demo")
    print("=" * 30)
    
    # Check command line arguments
    if len(sys.argv) != 2:
        print("Usage: python simple_demo.py <image_path>")
        print("\nExample:")
        print("   python simple_demo.py photo.jpg")
        print("   python simple_demo.py demo_test_person.jpg")
        
        # Check if demo image exists
        if Path("demo_test_person.jpg").exists():
            print(f"\n🎪 Demo image found! Testing with demo_test_person.jpg...")
            demo_gender_detection("demo_test_person.jpg")
        return
    
    image_path = sys.argv[1]
    demo_gender_detection(image_path)


if __name__ == "__main__":
    main()