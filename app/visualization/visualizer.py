import cv2
import numpy as np
import base64
from typing import Dict, List, Any, Tuple
from app.pca_engine.pca_model import PCAModel
 
class Visualizer:
    def __init__(self):
        pass

    @staticmethod
    def get_explained_variance_data(model: PCAModel, limit: int = 50) -> Dict[str, List[float]]:
        """
        Computes the explained variance ratio and cumulative variance ratio for the model.
        Returns data lists ready for Chart.js.
        """
        # Eigenvalues are proportional to the squares of the singular values
        singular_values = model.singular_values
        eigenvalues = singular_values ** 2
        
        total_eigen = np.sum(eigenvalues)
        if total_eigen == 0:
            return {"individual": [], "cumulative": []}
            
        individual_variance = (eigenvalues / total_eigen) * 100.0
        cumulative_variance = np.cumsum(individual_variance)
        
        # Limit to the requested component count
        limit = min(limit, len(individual_variance))
        
        return {
            "individual": [float(v) for v in individual_variance[:limit]],
            "cumulative": [float(c) for c in cumulative_variance[:limit]]
        }

    @staticmethod
    def get_pca_projection_data(
        model: PCAModel, 
        weight1: np.ndarray, 
        weight2: np.ndarray
    ) -> Dict[str, Any]:
        """
        Extracts PC1 vs PC2 coordinates of all database records and the two compared faces.
        Returns data format suitable for Chart.js scatter plots.
        """
        db_points = []
        labels = model.labels
        weights = model.face_weights
        
        # To avoid overloading Chart.js, we can group or send all. 
        # Sending all 2200 points is actually fine, but we'll pack them efficiently.
        for i in range(len(weights)):
            db_points.append({
                "label": str(labels[i]),
                "x": float(weights[i, 0]),
                "y": float(weights[i, 1])
            })
            
        return {
            "database": db_points,
            "face1": {
                "x": float(weight1[0]),
                "y": float(weight1[1])
            },
            "face2": {
                "x": float(weight2[0]),
                "y": float(weight2[1])
            }
        }

    @staticmethod
    def generate_eigenface_b64(eigenface_vector: np.ndarray) -> str:
        """
        Converts a raw eigenface vector (length 10000) into a normalized BGR image 
        and encodes it as a Base64 string.
        """
        # Reshape to 100x100
        face_img = eigenface_vector.reshape(100, 100)
        
        # Normalize to 0-255
        face_min = face_img.min()
        face_max = face_img.max()
        if face_max - face_min > 0:
            norm_face = ((face_img - face_min) / (face_max - face_min) * 255.0).astype(np.uint8)
        else:
            norm_face = np.zeros((100, 100), dtype=np.uint8)
            
        # Equalize hist for better visibility of eigen features
        norm_face = cv2.equalizeHist(norm_face)
        
        # Encode to PNG base64
        _, buffer = cv2.imencode(".png", norm_face)
        b64_str = base64.b64encode(buffer).decode("utf-8")
        return f"data:image/png;base64,{b64_str}"

    @staticmethod
    def generate_heatmap_b64(face_gray: np.ndarray, face_gray_ref: np.ndarray, alpha: float = 0.45) -> str:
        """
        Generates a face comparison heatmap overlay.
        
        Steps:
            1. Calculate absolute pixel difference between face_gray and face_gray_ref.
            2. Compute similarity per pixel: Sim = 1.0 - (Diff / 255.0)
            3. Apply Gaussian blur to make the heatmap smooth.
            4. Map similarity values to a colormap:
               - High similarity (0.8 - 1.0) -> Red
               - Medium similarity (0.5 - 0.8) -> Green
               - Low similarity (0.0 - 0.5) -> Blue
            5. Blend the colormap overlay with the original grayscale face.
        """
        # Reshape to 100x100
        f1 = face_gray.reshape(100, 100).astype(np.float64)
        f2 = face_gray_ref.reshape(100, 100).astype(np.float64)
        
        # 1. Absolute difference
        diff = np.abs(f1 - f2)
        sim = 1.0 - (diff / 255.0)
        
        # 2. Smooth the similarity values
        sim_blurred = cv2.GaussianBlur(sim, (9, 9), 0)
        
        # Clamp to [0, 1]
        sim_blurred = np.clip(sim_blurred, 0.0, 1.0)
        
        # Create RGB Heatmap image
        h, w = f1.shape
        heatmap_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        
        for y in range(h):
            for x in range(w):
                s = sim_blurred[y, x]
                # Map [0, 1] similarity to Blue-Green-Red colormap
                if s < 0.5:
                    # Scale s to [0, 1] inside [0, 0.5] range
                    # Mix Blue (s=0) to Green (s=0.5)
                    t = s / 0.5
                    r = 0
                    g = int(255 * t)
                    b = int(255 * (1.0 - t))
                else:
                    # Scale s to [0, 1] inside [0.5, 1.0] range
                    # Mix Green (s=0.5) to Red (s=1.0)
                    t = (s - 0.5) / 0.5
                    r = int(255 * t)
                    g = int(255 * (1.0 - t))
                    b = 0
                heatmap_rgb[y, x] = [b, g, r] # OpenCV uses BGR order
                
        # Create background image (grayscale converted to color BGR)
        f1_bgr = cv2.cvtColor(f1.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        
        # Blend the heatmap with the original face
        overlay = cv2.addWeighted(f1_bgr, 1.0 - alpha, heatmap_rgb, alpha, 0)
        
        # Encode to PNG base64
        _, buffer = cv2.imencode(".png", overlay)
        b64_str = base64.b64encode(buffer).decode("utf-8")
        return f"data:image/png;base64,{b64_str}"

    @staticmethod
    def encode_face_to_b64(face_gray: np.ndarray) -> str:
        """
        Encodes a normalized grayscale face vector back to a Base64 image string.
        """
        f = face_gray.reshape(100, 100).astype(np.uint8)
        _, buffer = cv2.imencode(".png", f)
        b64_str = base64.b64encode(buffer).decode("utf-8")
        return f"data:image/png;base64,{b64_str}"
