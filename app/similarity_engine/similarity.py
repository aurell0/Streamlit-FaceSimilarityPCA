import cv2
import numpy as np
from typing import Dict, Tuple

class SimilarityEngine:
    def __init__(self):
        pass

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """
        Calculates cosine similarity between two vectors.
        Formula: (a . b) / (||a|| * ||b||)
        """
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0: 
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    @staticmethod
    def euclidean_similarity(a: np.ndarray, b: np.ndarray, num_components: int = 50) -> float:
        """
        Calculates Euclidean distance and maps it to a similarity score [0, 1].
        Formula:
            d = ||a - b||
            Sim = exp(-d / beta)
        where beta scales the distance depending on the number of components.
        """
        dist = np.linalg.norm(a - b)
        # Empirical beta scaling factor based on components
        beta = 180.0 * np.sqrt(num_components)
        similarity = np.exp(-dist / beta)
        return float(similarity)

    @staticmethod
    def mahalanobis_similarity(a: np.ndarray, b: np.ndarray, variances: np.ndarray, num_components: int = 50) -> float:
        """
        Calculates Mahalanobis distance in PCA space (diagonal covariance assumption)
        and maps it to a similarity score [0, 1].
        Formula:
            d_M = sqrt( sum( (a_i - b_i)^2 / var_i ) )
            Sim = exp(-d_M / gamma)
        where gamma scales the normalized distance.
        """
        # Slice variances to match active components
        active_vars = variances[:num_components]
        
        # Calculate squared differences normalized by coordinate variance
        diff_sq = (a - b) ** 2
        d_M = np.sqrt(np.sum(diff_sq / active_vars))
        
        # Empirical gamma scaling factor based on components
        gamma = 1.3 * np.sqrt(num_components)
        similarity = np.exp(-d_M / gamma)
        return float(similarity)

    def calculate_feature_similarity(self, face_gray1: np.ndarray, face_gray2: np.ndarray, face_bgr1: np.ndarray = None, face_bgr2: np.ndarray = None) -> Dict[str, float]:
        """
        Calculates similarity for specific face features by comparing cropped regions of 100x100 face images.
        Regions are defined in normalized 100x100 coordinate space:
          - Eyes: row 20 to 45, col 15 to 85
          - Nose: row 40 to 70, col 30 to 70
          - Lips/Mouth: row 65 to 90, col 25 to 75
          - Jaw: row 70 to 98, col 15 to 85
          - Face Shape: row 10 to 95, col 10 to 90
          - Skin Color: Histogram correlation of color images (or grayscale if color not available)
        """
        # Ensure correct shapes
        f1 = face_gray1.reshape(100, 100)
        f2 = face_gray2.reshape(100, 100)
        
        # Helper to compute normalized correlation [0, 100]
        def region_sim(r1, r2):
            # Calculate correlation coefficient
            norm_r1 = r1 - np.mean(r1)
            norm_r2 = r2 - np.mean(r2)
            denom = (np.linalg.norm(norm_r1) * np.linalg.norm(norm_r2))
            if denom == 0:
                return 50.0
            r_val = np.dot(norm_r1.flatten(), norm_r2.flatten()) / denom
            # Map [-1, 1] to [0, 1] then convert to percentage
            return float((r_val + 1.0) / 2.0 * 100.0)

        # 1. Eyes Similarity
        eyes1 = f1[20:45, 15:85]
        eyes2 = f2[20:45, 15:85]
        eyes_sim = region_sim(eyes1, eyes2)
        
        # 2. Nose Similarity
        nose1 = f1[40:70, 30:70]
        nose2 = f2[40:70, 30:70]
        nose_sim = region_sim(nose1, nose2)
        
        # 3. Lips Similarity
        lips1 = f1[65:90, 25:75]
        lips2 = f2[65:90, 25:75]
        lips_sim = region_sim(lips1, lips2)
        
        # 4. Jaw Similarity
        jaw1 = f1[70:98, 15:85]
        jaw2 = f2[70:98, 15:85]
        jaw_sim = region_sim(jaw1, jaw2)
        
        # 5. Face Shape Similarity
        shape1 = f1[10:95, 10:90]
        shape2 = f2[10:95, 10:90]
        shape_sim = region_sim(shape1, shape2)

        # 6. Skin Color Similarity
        if face_bgr1 is not None and face_bgr2 is not None:
            # Resize BGR patches to 100x100 to align
            bgr1 = cv2.resize(face_bgr1, (100, 100))
            bgr2 = cv2.resize(face_bgr2, (100, 100))
            
            # Convert to HSV color space
            hsv1 = cv2.cvtColor(bgr1, cv2.COLOR_BGR2HSV)
            hsv2 = cv2.cvtColor(bgr2, cv2.COLOR_BGR2HSV)
            
            # Calculate 2D Hue-Saturation histograms
            hist1 = cv2.calcHist([hsv1], [0, 1], None, [50, 60], [0, 180, 0, 256])
            hist2 = cv2.calcHist([hsv2], [0, 1], None, [50, 60], [0, 180, 0, 256])
            
            # Normalize histograms
            cv2.normalize(hist1, hist1, 0, 1, cv2.NORM_MINMAX)
            cv2.normalize(hist2, hist2, 0, 1, cv2.NORM_MINMAX)
            
            # Compare using correlation coefficient
            skin_corr = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
            # Map [-1, 1] correlation to percentage
            skin_sim = float((skin_corr + 1.0) / 2.0 * 100.0)
        else:
            # Fallback to grayscale histogram comparison
            hist1 = cv2.calcHist([f1], [0], None, [256], [0, 256])
            hist2 = cv2.calcHist([f2], [0], None, [256], [0, 256])
            cv2.normalize(hist1, hist1, 0, 1, cv2.NORM_MINMAX)
            cv2.normalize(hist2, hist2, 0, 1, cv2.NORM_MINMAX)
            skin_corr = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
            skin_sim = float((skin_corr + 1.0) / 2.0 * 100.0)

        # 7. Overall Similarity
        overall_sim = (eyes_sim * 0.25 + nose_sim * 0.15 + lips_sim * 0.20 + jaw_sim * 0.15 + shape_sim * 0.15 + skin_sim * 0.10)

        return {
            "eyes": round(eyes_sim, 1),
            "nose": round(nose_sim, 1),
            "lips": round(lips_sim, 1),
            "jaw": round(jaw_sim, 1),
            "shape": round(shape_sim, 1),
            "skin": round(skin_sim, 1),
            "overall": round(overall_sim, 1)
        }
