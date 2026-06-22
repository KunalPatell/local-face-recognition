import os
import sys
import cv2
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.person_chair_detector import PersonChairDetector

def main():
    img_path = "test_empty_chairs.jpg"
    if not os.path.exists(img_path):
        print(f"Error: {img_path} not found")
        return

    frame = cv2.imread(img_path)
    print(f"Loaded image: {img_path}")

    print("\nInitializing PersonChairDetector in 'opencv' mode...")
    detector = PersonChairDetector(model_path="opencv")

    print("\nRunning detection...")
    persons, chairs = detector.detect(frame)

    print(f"\nDone! Detected {len(persons)} persons and {len(chairs)} chairs.")
    for idx, p in enumerate(persons):
        print(f"  Person {idx+1}: bbox={p.bbox}, conf={p.conf:.3f}")

if __name__ == "__main__":
    main()
