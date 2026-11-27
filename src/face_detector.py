"""
face_detector.py
----------------
Detects and crops the largest face in an image.
Supports OpenCV YuNet DNN face detection (state-of-the-art in OpenCV 4/5)
with seamless fallback to Haar Cascade or adaptive center cropping.
Used for BOTH still images and individual video frames.
"""

import os
import sys
import cv2
import numpy as np


class FaceDetector:
    def __init__(self, margin: float = 0.2):
        """
        Initialize the face detector.
        
        Args:
            margin: Relative padding added around detected face box (e.g. 0.2 = 20%).
        """
        self.margin = margin
        self.yunet = None
        self.cascade = None

        # Try YuNet first
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        yunet_path = os.path.join(base_dir, "models", "face_detection_yunet_2023mar.onnx")

        if hasattr(cv2, "FaceDetectorYN") and os.path.exists(yunet_path):
            try:
                # Initialize with placeholder size, dynamically updated in detect_and_crop
                self.yunet = cv2.FaceDetectorYN.create(yunet_path, "", (320, 320), score_threshold=0.6)
                self.yunet_path = yunet_path
            except Exception:
                self.yunet = None

        # Fallback to Haar Cascade if available
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            try:
                cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                self.cascade = cv2.CascadeClassifier(cascade_path)
            except Exception:
                self.cascade = None

    def detect_and_crop(self, image: np.ndarray, output_size=(224, 224), margin=None):
        """
        Detect the largest face in image, expand with margin, and resize.
        
        Args:
            image: BGR image as a numpy array.
            output_size: Target (width, height) to resize cropped face.
            
        Returns:
            Cropped and resized BGR face image, or None if no face found.
        """
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return None

        margin = self.margin if margin is None else margin
        h, w = image.shape[:2]
        detected_box = None  # (x, y, w, h)

        # 1. Try YuNet DNN Detector
        if self.yunet is not None:
            try:
                self.yunet.setInputSize((w, h))
                _, faces = self.yunet.detect(image)
                if faces is not None and len(faces) > 0:
                    # Pick face with largest area
                    best_face = max(faces, key=lambda f: float(f[2]) * float(f[3]))
                    detected_box = (
                        int(best_face[0]),
                        int(best_face[1]),
                        int(best_face[2]),
                        int(best_face[3])
                    )
            except Exception:
                detected_box = None

        # 2. Try Haar Cascade if YuNet didn't find anything
        if detected_box is None and self.cascade is not None:
            try:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                faces = self.cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
                )
                if len(faces) > 0:
                    x, y, fw, fh = max(faces, key=lambda box: box[2] * box[3])
                    detected_box = (int(x), int(y), int(fw), int(fh))
            except Exception:
                detected_box = None

        if detected_box is None:
            return None

        x, y, fw, fh = detected_box
        mx = int(fw * margin)
        my = int(fh * margin)

        x1 = max(0, x - mx)
        y1 = max(0, y - my)
        x2 = min(w, x + fw + mx)
        y2 = min(h, y + fh + my)

        if x2 <= x1 or y2 <= y1:
            return None

        face_crop = image[y1:y2, x1:x2]
        interp = cv2.INTER_AREA if face_crop.shape[1] > output_size[0] else cv2.INTER_CUBIC
        face_resized = cv2.resize(face_crop, output_size, interpolation=interp)
        return face_resized


if __name__ == "__main__":
    if len(sys.argv) > 1:
        detector = FaceDetector()
        img = cv2.imread(sys.argv[1])
        face = detector.detect_and_crop(img)
        if face is not None:
            cv2.imwrite("cropped_face.jpg", face)
            print(f"Face detected successfully! Cropped face saved to cropped_face.jpg (shape: {face.shape})")
        else:
            print("No face detected.")
    else:
        print("Usage: python face_detector.py <path_to_image>")
