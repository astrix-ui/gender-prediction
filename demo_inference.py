"""
Demo Inference Script for YOLO Gender Detection System
=====================================================

This script demonstrates how to use the complete system for real-time
inference on images, videos, and webcam feeds.

Author: Computer Vision Engineer
"""

import cv2
import argparse
import json
from pathlib import Path
from gender_detection_system import YOLOGenderDetectionSystem
import time


def process_image(system, image_path, output_path=None, show_result=True):
    """Process a single image"""
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image {image_path}")
        return
    
    print(f"Processing image: {image_path}")
    
    # Run detection
    start_time = time.time()
    detections = system.detect_and_classify(image)
    inference_time = time.time() - start_time
    
    # Print results
    print(f"Inference time: {inference_time:.3f}s")
    print(f"Found {len(detections)} persons:")
    
    for i, det in enumerate(detections):
        print(f"  Person {i+1}: {det.gender_label} "
              f"(confidence: {det.gender_confidence:.3f}, "
              f"detection: {det.detection_confidence:.3f})")
    
    # Draw results
    annotated_image = system.draw_detections(image, detections)
    
    # Save result
    if output_path:
        cv2.imwrite(output_path, annotated_image)
        print(f"Saved annotated image to {output_path}")
    
    # Show result
    if show_result:
        cv2.imshow('Gender Detection Result', annotated_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def process_video(system, video_path, output_path=None, show_result=True):
    """Process a video file"""
    
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Processing video: {video_path}")
    print(f"Resolution: {width}x{height}, FPS: {fps}, Frames: {total_frames}")
    
    # Setup video writer if output path provided
    out = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_count = 0
    total_inference_time = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run detection
        start_time = time.time()
        detections = system.detect_and_classify(frame)
        inference_time = time.time() - start_time
        total_inference_time += inference_time
        
        # Draw results
        annotated_frame = system.draw_detections(frame, detections)
        
        # Add performance info
        fps_text = f"FPS: {1.0/inference_time:.1f}"
        cv2.putText(annotated_frame, fps_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        detection_text = f"Persons: {len(detections)}"
        cv2.putText(annotated_frame, detection_text, (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Save frame
        if out:
            out.write(annotated_frame)
        
        # Show frame
        if show_result:
            cv2.imshow('Video Gender Detection', annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        frame_count += 1
        
        # Print progress every 30 frames
        if frame_count % 30 == 0:
            avg_fps = frame_count / total_inference_time
            progress = (frame_count / total_frames) * 100
            print(f"Progress: {progress:.1f}% - Avg FPS: {avg_fps:.1f}")
    
    # Cleanup
    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()
    
    # Print final statistics
    avg_fps = frame_count / total_inference_time
    print(f"\nVideo processing completed!")
    print(f"Processed {frame_count} frames")
    print(f"Average inference FPS: {avg_fps:.1f}")
    print(f"Total processing time: {total_inference_time:.1f}s")


def process_webcam(system, camera_id=0):
    """Process webcam feed"""
    
    cap = cv2.VideoCapture(camera_id)
    
    if not cap.isOpened():
        print(f"Error: Could not open camera {camera_id}")
        return
    
    print(f"Starting webcam feed from camera {camera_id}")
    print("Press 'q' to quit, 's' to save screenshot")
    
    frame_count = 0
    screenshot_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run detection
        start_time = time.time()
        detections = system.detect_and_classify(frame)
        inference_time = time.time() - start_time
        
        # Draw results
        annotated_frame = system.draw_detections(frame, detections)
        
        # Add performance info
        fps_text = f"FPS: {1.0/inference_time:.1f}"
        cv2.putText(annotated_frame, fps_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        detection_text = f"Persons: {len(detections)}"
        cv2.putText(annotated_frame, detection_text, (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Show frame
        cv2.imshow('Webcam Gender Detection', annotated_frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            screenshot_path = f"screenshot_{screenshot_count:03d}.jpg"
            cv2.imwrite(screenshot_path, annotated_frame)
            print(f"Saved screenshot: {screenshot_path}")
            screenshot_count += 1
        
        frame_count += 1
        
        # Print stats every 100 frames
        if frame_count % 100 == 0:
            print(f"Processed {frame_count} frames")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print(f"Webcam session ended. Processed {frame_count} frames")


def batch_process_directory(system, input_dir, output_dir, file_extensions=None):
    """Process all images in a directory"""
    
    if file_extensions is None:
        file_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find all image files
    image_files = []
    for ext in file_extensions:
        image_files.extend(input_path.glob(f'*{ext}'))
        image_files.extend(input_path.glob(f'*{ext.upper()}'))
    
    print(f"Found {len(image_files)} images to process")
    
    results = []
    
    for img_file in image_files:
        print(f"Processing {img_file.name}...")
        
        # Load and process image
        image = cv2.imread(str(img_file))
        if image is None:
            continue
        
        start_time = time.time()
        detections = system.detect_and_classify(image)
        inference_time = time.time() - start_time
        
        # Draw results and save
        annotated_image = system.draw_detections(image, detections)
        output_file = output_path / f"annotated_{img_file.name}"
        cv2.imwrite(str(output_file), annotated_image)
        
        # Store results
        result = {
            'filename': img_file.name,
            'inference_time': inference_time,
            'num_detections': len(detections),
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
        results.append(result)
    
    # Save results summary
    results_file = output_path / 'batch_results.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Batch processing completed!")
    print(f"Results saved to {output_path}")
    print(f"Summary saved to {results_file}")


def main():
    parser = argparse.ArgumentParser(description='YOLO Gender Detection Demo')
    parser.add_argument('mode', choices=['image', 'video', 'webcam', 'batch'],
                       help='Processing mode')
    
    # Input/output arguments
    parser.add_argument('--input', type=str,
                       help='Input file/directory path')
    parser.add_argument('--output', type=str,
                       help='Output file/directory path')
    
    # Model arguments
    parser.add_argument('--yolo_model', type=str, default='yolov8n.pt',
                       help='YOLO model path')
    parser.add_argument('--gender_model', type=str,
                       help='Gender classification model path')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (cuda/cpu/auto)')
    
    # Display arguments
    parser.add_argument('--no_display', action='store_true',
                       help='Disable display output')
    parser.add_argument('--camera_id', type=int, default=0,
                       help='Camera ID for webcam mode')
    
    args = parser.parse_args()
    
    # Initialize system
    print("Initializing YOLO Gender Detection System...")
    system = YOLOGenderDetectionSystem(
        yolo_model_path=args.yolo_model,
        gender_model_path=args.gender_model,
        device=args.device
    )
    print("System initialized successfully!")
    
    # Process based on mode
    if args.mode == 'image':
        if not args.input:
            print("Error: --input required for image mode")
            return
        
        process_image(
            system=system,
            image_path=args.input,
            output_path=args.output,
            show_result=not args.no_display
        )
    
    elif args.mode == 'video':
        if not args.input:
            print("Error: --input required for video mode")
            return
        
        process_video(
            system=system,
            video_path=args.input,
            output_path=args.output,
            show_result=not args.no_display
        )
    
    elif args.mode == 'webcam':
        process_webcam(
            system=system,
            camera_id=args.camera_id
        )
    
    elif args.mode == 'batch':
        if not args.input or not args.output:
            print("Error: --input and --output required for batch mode")
            return
        
        batch_process_directory(
            system=system,
            input_dir=args.input,
            output_dir=args.output
        )


if __name__ == "__main__":
    main()