import cv2
import numpy as np
import os

class FaceDetector:
    def __init__(self):
        # Load cascade classifiers dynamically from cv2.data.haarcascades
        self.face_cascade = cv2.CascadeClassifier(
            os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        )
        self.eye_cascade = cv2.CascadeClassifier(
            os.path.join(cv2.data.haarcascades, "haarcascade_eye.xml")
        )
        self.smile_cascade = cv2.CascadeClassifier(
            os.path.join(cv2.data.haarcascades, "haarcascade_smile.xml")
        )

        if self.face_cascade.empty() or self.eye_cascade.empty() or self.smile_cascade.empty():
            raise RuntimeError("Gagal memuat XML Haar Cascade!")
        
    def normalize_face(self, face: np.ndarray) -> np.ndarray:
        """
        Normalize illumination and contrast.
        """
        return cv2.normalize(
            face,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        ).astype(np.uint8)

    def detect_and_align(self, image: np.ndarray, face_size=(100, 100), padding=20):
        """
        Detects a face in the image, performs eye-based alignment,
        crops the face with padding, and resizes it to face_size.
        
        Returns:
            processed_face (100x100 grayscale image or None)
            bbox (dict: x, y, w, h of detected face in original image)
            alignment_angle (float: rotation angle for alignment)
            eyes_detected (list of dicts containing eye coordinates relative to face)
            smile_detected (bool)
        """
        # Convert to grayscale and equalize histogram
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
            
        gray_eq = cv2.equalizeHist(gray)
        
        # Step 1: Detect face with multi-angle rotation search if standard search fails
        face_box, rotated_gray = self._detect_face_with_rotation(gray_eq)
        if face_box is None:
            return None, None, 0.0, [], False
            
        x, y, w, h = face_box
        
        # Crop raw face for analysis
        face_roi = rotated_gray[y:y+h, x:x+w]
        
        # Step 2: Eye detection for Face Alignment
        # Search eyes only in the upper 60% of the face region
        upper_face = face_roi[0:int(h * 0.6), :]
        eyes = self.eye_cascade.detectMultiScale(
            upper_face,
            scaleFactor=1.05,
            minNeighbors=4,
            minSize=(w // 8, h // 8)
        )
        
        aligned_roi = face_roi.copy()
        angle = 0.0
        eyes_list = []
        
        # If we find at least 2 eyes, perform alignment
        if len(eyes) >= 2:
            # Sort eyes by x-coordinate
            eyes = sorted(eyes, key=lambda e: e[0])
            # Select the two outer eyes (first and last after sorting)
            eye1, eye2 = eyes[0], eyes[-1]
            
            # Eye center points relative to face ROI
            ex1, ey1 = eye1[0] + eye1[2] // 2, eye1[1] + eye1[3] // 2
            ex2, ey2 = eye2[0] + eye2[2] // 2, eye2[1] + eye2[3] // 2
            
            eyes_list = [
                {"x": int(ex1), "y": int(ey1)},
                {"x": int(ex2), "y": int(ey2)}
            ]
            
            # Calculate angle of the line connecting the eye centers
            dy = ey2 - ey1
            dx = ex2 - ex1
            if dx != 0:
                angle = np.arctan2(dy, dx) * 180 / np.pi
                
                # Check for reasonable angle (avoid extreme tilts)
                if abs(angle) < 45.0:
                    eye_center = (int((ex1 + ex2) / 2), int((ey1 + ey2) / 2))
                    M = cv2.getRotationMatrix2D(eye_center, angle, 1.0)
                    aligned_roi = cv2.warpAffine(face_roi, M, (w, h))
        
        # Step 3: Crop with padding
        # Apply padding dynamically while staying within rotated_gray dimensions
        h_rot, w_rot = rotated_gray.shape
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(w_rot, x + w + padding)
        y2 = min(h_rot, y + h + padding)
        
        # Crop from the aligned region if alignment was performed
        if abs(angle) > 0.1:
            # To apply padding to aligned, we warp the padded area
            # A simple alternative is to crop aligned_roi directly and resize
            # (which already represents the face region). Let's use aligned_roi
            # and add a virtual padding by resizing slightly or just resizing the crop.
            # Crop direct face box from aligned ROI:
            aligned_padded = cv2.resize(aligned_roi, face_size)
        else:
            raw_crop = rotated_gray[y1:y2, x1:x2]
            aligned_padded = cv2.resize(raw_crop, face_size)
            
        # Step 4: Expression/Smile Detection
        # Search smiles in the lower 40% of the face ROI
        lower_face = aligned_roi[int(h * 0.55):int(h * 0.95), int(w * 0.15):int(w * 0.85)]
        smiles = self.smile_cascade.detectMultiScale(
            lower_face,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(w // 6, h // 10)
        )
        smile_detected = len(smiles) > 0

        bbox = {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}
        
        """
        print(
            f"Angle={angle:.2f}, "
            f"Eyes={len(eyes_list)}, "
            f"Smile={smile_detected}"
        )
        """
        
        return aligned_padded, bbox, float(angle), eyes_list, smile_detected

    def _detect_face_with_rotation(self, gray: np.ndarray):
        """
        Runs Haar Cascade face detection. If failed, attempts rotating
        the image at several angles to detect profile or tilted faces.
        """
        # Try standard upright detection first
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.05,
            minNeighbors=4,
            minSize=(30, 30)
        )
        
        if len(faces) > 0:
            # Sort by face size (width * height) descending and take the largest
            faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
            return faces[0], gray

        # Multi-angle search if face not found
        angles = [-30, -20, -10, 10, 20, 30]
        h, w = gray.shape
        center = (w // 2, h // 2)

        for angle in angles:
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(gray, M, (w, h))
            
            faces = self.face_cascade.detectMultiScale(
                rotated,
                scaleFactor=1.05,
                minNeighbors=3,
                minSize=(30, 30)
            )
            
            if len(faces) > 0:
                faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
                return faces[0], rotated

        return None, gray
