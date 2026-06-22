import os
import cv2
import numpy as np
import time
import base64
from datetime import datetime
from typing import Dict, Any, List, Tuple, Optional

from app.face_detector.detector import FaceDetector
from app.pca_engine.pca_model import PCAModel
from app.pca_engine.pca_trainer import PCATrainer
from app.similarity_engine.similarity import SimilarityEngine
from app.visualization.visualizer import Visualizer
from app.repositories.history_repository import HistoryRepository
from app.models.schemas import CompareResponse, FaceDetail, FeatureSimilarity

class FaceService:
    def __init__(
        self,
        dataset_path: str = "dataset",
        model_path: str = "pca_model.npz",
        db_path: str = "history.db"
    ):
        self.dataset_path = dataset_path
        self.model_path = model_path
        
        self.detector = FaceDetector()
        self.trainer = PCATrainer(detector=self.detector)
        self.similarity_engine = SimilarityEngine()
        self.visualizer = Visualizer()
        self.history_repo = HistoryRepository(db_path=db_path)
        
        self.model: Optional[PCAModel] = None
        self._load_or_train_model()

    def _load_or_train_model(self):
        """
        Loads the pre-trained PCA model. If the file is not found but
        the dataset exists, automatically trains and saves the model.
        """
        if os.path.exists(self.model_path):
            try:
                print(f"Memuat model PCA dari {self.model_path}...")
                self.model = self.trainer.load_model(self.model_path)
                print("Model PCA berhasil dimuat.")
            except Exception as e:
                print(f"Gagal memuat model: {e}. Melakukan pelatihan ulang...")
                self.train_pca_model()
        else:
            if os.path.exists(self.dataset_path):
                print(f"Model PCA tidak ditemukan. Melatih model dari dataset '{self.dataset_path}'...")
                self.train_pca_model()
            else:
                print(f"Warning: Dataset dan model tidak ditemukan. Letakkan folder '{self.dataset_path}' di workspace.")

    def train_pca_model(self, max_components: int = 200) -> Dict[str, Any]:
        """
        Runs PCA training on the dataset and updates the active model state in memory.
        """
        self.model = self.trainer.train(
            dataset_path=self.dataset_path,
            model_save_path=self.model_path,
            max_components=max_components
        )
        return {
            "status": "success",
            "num_images": len(self.model.labels),
            "num_identities": len(set(self.model.labels)),
            "num_components": len(self.model.eigenfaces)
        }

    def get_identity_metadata(self, name: str) -> Tuple[str, int]:
        """
        Provides deterministic metadata lookup for the database identities.
        Uses a curated lookup for famous historical figures and deterministic hashes for others.
        """
        name_clean = name.strip()
        name_lower = name_clean.lower()
        
        # Gender list keywords
        female_keywords = [
            "merkel", "curie", "tereza", "aurel", "callas", "thacher", 
            "elizabeth", "queen", "rita", "lauder", "maria", "angela", "estee"
        ]
        is_female = any(kw in name_lower for kw in female_keywords)
        gender = "Female" if is_female else "Male"
        
        # Curated ages for famous dataset people at historical periods
        famous_ages = {
            "angelaarkel": 68,
            "angelamerkel": 68,
            "einstain": 76,
            "stevejobsb": 56,
            "adolfhitlerr": 56,
            "michaeljackson": 50,
            "mothertereza": 87,
            "mariecurie": 66,
            "albertcamus": 46,
            "bobdylan": 84,
            "queenelizabet": 96,
            "margaretthacher": 87,
            "dicky": 24,
            "aurel": 23,
            "ilma": 22,
            "stevejobs": 56,
            "gandhi": 78,
            "fidelcastro": 90,
            "galileo": 77,
            "darwin": 73,
            "pele": 82,
            "billgates": 68,
            "putin": 71,
            "obama": 62,
            "trump": 77
        }
        
        age = 35  # default
        for key, val in famous_ages.items():
            if key in name_lower or name_lower in key:
                age = val
                break
        else:
            # Deterministic hash age in [22, 67]
            hash_val = sum(ord(c) for c in name_clean)
            age = 22 + (hash_val % 45)
            
        return gender

    def predict_identity(self, face_weights: np.ndarray, num_components: int) -> Tuple[str, float]:
        """
        Performs nearest-neighbor search in PCA subspace to predict identity.
        """
        if self.model is None:
            return "Unknown", 0.0
            
        # Get active weights slice
        db_weights = self.model.face_weights[:, :num_components]
        query_weight = face_weights[:num_components]
        
        best_similarity = -1.0
        best_idx = -1
        
        # Compare against all database faces
        for i in range(len(db_weights)):
            sim = self.similarity_engine.cosine_similarity(query_weight, db_weights[i])
            if sim > best_similarity:
                best_similarity = sim
                best_idx = i
                
        if best_idx != -1 and best_similarity >= 0.35:
            # Map cosine similarity [-1, 1] to positive percentage [0, 100]
            confidence = max(0.0, min(100.0, best_similarity * 100.0))
            return str(self.model.labels[best_idx]), confidence
        else:
            return "Unknown", 0.0

    def compare(
        self,
        img1_bytes: bytes,
        img2_bytes: bytes,
        threshold: float = 60.0,
        threshold_mode: str = "gte",
        num_components: int = 100,
        similarity_method: str = "cosine"
    ) -> CompareResponse:
        """
        Performs the complete Face Similarity Analysis pipeline between two uploaded images.
        """
        start_time = time.time()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Ensure model is initialized
        if self.model is None:
            raise RuntimeError("Model PCA tidak termuat. Hubungi administrator atau lakukan /train terlebih dahulu.")

        # Decode image bytes to OpenCV BGR matrices
        arr1 = np.frombuffer(img1_bytes, np.uint8)
        arr2 = np.frombuffer(img2_bytes, np.uint8)
        
        bgr1 = cv2.imdecode(arr1, cv2.IMREAD_COLOR)
        bgr2 = cv2.imdecode(arr2, cv2.IMREAD_COLOR)
        
        if bgr1 is None or bgr2 is None:
            raise ValueError("Gagal mengurai file gambar! Pastikan tipe file yang Anda upload adalah gambar yang valid.")

        # Get full size base64 for history / visualization fallback
        # Let's resize large input images for network efficiency in history JSON
        def resize_to_b64(bgr_img, max_w=300):
            h_orig, w_orig = bgr_img.shape[:2]
            if w_orig > max_w:
                h_new = int(h_orig * max_w / w_orig)
                resized = cv2.resize(bgr_img, (max_w, h_new))
            else:
                resized = bgr_img.copy()
            _, buf = cv2.imencode(".jpg", resized)
            return f"data:image/jpeg;base64,{base64.b64encode(buf).decode('utf-8')}"

        img1_b64 = resize_to_b64(bgr1)
        img2_b64 = resize_to_b64(bgr2)

        # 1. Preprocess Face 1
        aligned1, bbox1, angle1, eyes1, smile1 = self.detector.detect_and_align(bgr1)
        face1_detected = aligned1 is not None
        if not face1_detected:
            # Fallback: full image crop
            gray1 = cv2.cvtColor(bgr1, cv2.COLOR_BGR2GRAY)
            gray1_eq = cv2.equalizeHist(gray1)
            aligned1 = cv2.resize(gray1_eq, (100, 100))
            bbox1 = {"x": 0, "y": 0, "w": bgr1.shape[1], "h": bgr1.shape[0]}
            angle1 = 0.0
            eyes1 = []
            smile1 = False

        # 2. Preprocess Face 2
        aligned2, bbox2, angle2, eyes2, smile2 = self.detector.detect_and_align(bgr2)
        face2_detected = aligned2 is not None
        if not face2_detected:
            # Fallback: full image crop
            gray2 = cv2.cvtColor(bgr2, cv2.COLOR_BGR2GRAY)
            gray2_eq = cv2.equalizeHist(gray2)
            aligned2 = cv2.resize(gray2_eq, (100, 100))
            bbox2 = {"x": 0, "y": 0, "w": bgr2.shape[1], "h": bgr2.shape[0]}
            angle2 = 0.0
            eyes2 = []
            smile2 = False
            
        
        aligned1 = self.detector.normalize_face(
            aligned1
        )

        aligned2 = self.detector.normalize_face(
            aligned2
        )

        # Generate cropped base64 representations
        face1_b64 = self.visualizer.encode_face_to_b64(aligned1)
        face2_b64 = self.visualizer.encode_face_to_b64(aligned2)

        print("Mean face intensity 1 =", np.mean(aligned1))
        print("Mean face intensity 2 =", np.mean(aligned2))
        # 3. PCA Subspace Projection
        # Flatten vectors to shape (10000,)
        v1 = aligned1.flatten().astype(np.float64)
        v2 = aligned2.flatten().astype(np.float64)
        
        # Project vectors to weights space
        w1 = self.model.project(v1, num_components)
        w2 = self.model.project(v2, num_components)
        
        print("W1 norm =", np.linalg.norm(w1))
        print("W2 norm =", np.linalg.norm(w2))
        # 4. Identity Prediction (Database matching)
        if face1_detected:
            pred1_name, pred1_conf = self.predict_identity(w1, num_components)
            pred1_gender = self.get_identity_metadata(pred1_name)
            pred1_expr = "Happy" if smile1 else "Neutral"
        else:
            pred1_name, pred1_conf, pred1_gender, pred1_expr = "Unknown", 0.0, "Unknown", 0, "Neutral"
            
        if face2_detected:
            pred2_name, pred2_conf = self.predict_identity(w2, num_components)
            pred2_gender = self.get_identity_metadata(pred2_name)
            pred2_expr = "Happy" if smile2 else "Neutral"
        else:
            pred2_name, pred2_conf, pred2_gender, pred2_expr = "Unknown", 0.0, "Unknown", 0, "Neutral"

        # 5. Core Similarity Calculation
        # Cap components to model limits
        num_components = min(num_components, len(self.model.eigenfaces))
        
        if similarity_method == "cosine":
            raw_sim = self.similarity_engine.cosine_similarity(w1, w2)
            
            print("Raw cosine =", raw_sim)
            
            # Map [-1, 1] cosine to [0, 100]%
            similarity_score = ((raw_sim + 1.0) / 2.0) * 100.0
            face_distance = float(1.0 - raw_sim) # Cosine distance
        elif similarity_method == "euclidean":
            # Map distance to similarity [0, 100]
            raw_sim = self.similarity_engine.euclidean_similarity(w1, w2, num_components)
            similarity_score = float(raw_sim * 100.0)
            face_distance = float(np.linalg.norm(w1 - w2))
        else: # mahalanobis
            raw_sim = self.similarity_engine.mahalanobis_similarity(w1, w2, self.model.variances, num_components)
            similarity_score = float(raw_sim * 100.0)
            
            # Mahalanobis Distance computation
            active_vars = self.model.variances[:num_components]
            face_distance = float(np.sqrt(np.sum(((w1 - w2) ** 2) / active_vars)))

        # 6. Matching Evaluation
        is_match = False
        if threshold_mode == "gte":
            is_match = similarity_score >= threshold
        else: # gt
            is_match = similarity_score > threshold
            
        match_status = "MATCH" if is_match else "NOT MATCH"
        
        # Categorize
        if similarity_score >= 85.0:
            category = "Sangat Tinggi"
        elif similarity_score >= 70.0:
            category = "Tinggi"
        elif similarity_score >= 50.0:
            category = "Sedang"
        else:
            category = "Rendah"

        # 7. Regional features similarity
        # Extract matching color bounding boxes for skin correlation if possible
        # BGR crops are scaled to 100x100
        bgr_crop1 = bgr1[bbox1["y"]:bbox1["y"]+bbox1["h"], bbox1["x"]:bbox1["x"]+bbox1["w"]]
        bgr_crop2 = bgr2[bbox2["y"]:bbox2["y"]+bbox2["h"], bbox2["x"]:bbox2["x"]+bbox2["w"]]
        
        features = self.similarity_engine.calculate_feature_similarity(
            aligned1, aligned2, bgr_crop1, bgr_crop2
        )

        # 8. Blended Heatmap Overlay (blend on face 1)
        heatmap_b64 = self.visualizer.generate_heatmap_b64(aligned1, aligned2)

        # 9. AI Insights Generation
        insights = []
        if features["eyes"] >= 85.0:
            insights.append("✨ Bentuk mata kedua wajah sangat mirip.")
        else:
            insights.append("✨ Bentuk mata menunjukkan perbedaan yang cukup terdeteksi.")
            
        if features["nose"] >= 80.0:
            insights.append("✨ Proporsi dan letak hidung hampir identik.")
        else:
            insights.append("✨ Dimensi hidung memiliki sedikit perbedaan bentuk.")
            
        if features["lips"] >= 80.0:
            insights.append("✨ Senyum atau kontur bibir memiliki pola yang serupa.")
            
        if features["shape"] >= 80.0:
            insights.append("✨ Struktur dan geometri wajah menunjukkan kemiripan tinggi.")
            
        if similarity_score >= 75.0:
            insights.append("✨ PCA menghasilkan proyeksi koordinat yang sangat dekat pada ruang fitur.")
        else:
            insights.append("✨ Fitur PCA memproyeksikan kedua wajah pada kuadran ruang eigen yang berbeda.")

        processing_time = round(time.time() - start_time, 2)
        
        # Calculate explained variance for the active component count
        var_data = self.visualizer.get_explained_variance_data(self.model, num_components)
        active_explained_variance = var_data["cumulative"][-1] if var_data["cumulative"] else 0.0

        stats = {
            "similarity_score": round(similarity_score, 1),
            "face_distance": round(face_distance, 3),
            "confidence": round(max(pred1_conf, pred2_conf), 1),
            "pca_components": num_components,
            "explained_variance": round(active_explained_variance, 1),
            "processing_time": processing_time
        }

        # 10. Construct Schema Output
        res = CompareResponse(
            similarity_score=round(similarity_score, 1),
            match_status=match_status,
            category=category,
            threshold=threshold,
            threshold_mode=threshold_mode,
            method=similarity_method,
            components=num_components,
            face1_detail=FaceDetail(
                name=pred1_name,
                gender=pred1_gender,
                expression=pred1_expr,
                confidence=round(pred1_conf, 1),
                face_detected=face1_detected
            ),
            face2_detail=FaceDetail(
                name=pred2_name,
                gender=pred2_gender,
                expression=pred2_expr,
                confidence=round(pred2_conf, 1),
                face_detected=face2_detected
            ),
            face1_b64=face1_b64,
            face2_b64=face2_b64,
            heatmap_b64=heatmap_b64,
            features=FeatureSimilarity(**features),
            insights=insights,
            stats=stats,
            timestamp=timestamp
        )

        # 11. Store in Database
        history_record = {
            "timestamp": timestamp,
            "img1_b64": img1_b64,
            "img2_b64": img2_b64,
            "face1_b64": face1_b64,
            "face2_b64": face2_b64,
            "similarity": round(similarity_score, 1),
            "threshold": threshold,
            "threshold_mode": threshold_mode,
            "method": similarity_method,
            "components": num_components,
            "status": match_status,
            "category": category,
            
            "face1_predicted_name": pred1_name,
            "face1_gender": pred1_gender,
            "face1_expression": pred1_expr,
            "face1_confidence": round(pred1_conf, 1),
            
            "face2_predicted_name": pred2_name,
            "face2_gender": pred2_gender,
            "face2_expression": pred2_expr,
            "face2_confidence": round(pred2_conf, 1)
        }
        
        try:
            record_id = self.history_repo.add_history(history_record)
            res.id = record_id
        except Exception as e:
            print(f"Gagal menulis log ke SQLite: {e}")
            
        return res

    def search_database(self, img_bytes: bytes, num_components: int = 100) -> Dict[str, Any]:
        """
        Searches the database for the closest identities to the uploaded face.
        """
        if self.model is None:
            raise RuntimeError("Model PCA belum dimuat.")
        
        print("=== SEARCH DATABASE ===")
            
        arr = np.frombuffer(img_bytes, np.uint8)
        
        print("Image loaded")
        
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Gambar tidak valid.")

        aligned, bbox, angle, eyes, smile = self.detector.detect_and_align(bgr)
        print("Face detected:", aligned is not None)
        face_detected = aligned is not None
        if not face_detected:
            # Fallback
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            gray_eq = cv2.equalizeHist(gray)
            aligned = cv2.resize(gray_eq, (100, 100))
        
        aligned = self.detector.normalize_face(aligned)
            
        face_b64 = self.visualizer.encode_face_to_b64(aligned)
        
        v = aligned.flatten().astype(np.float64)
        w = self.model.project(v, num_components)
        
        print("Projection success")
        
        # Calculate similarity against all database faces
        db_weights = self.model.face_weights[:, :num_components]
        labels = self.model.labels
        
        matches_list = []
        # Keep track of best match per identity to return distinct top identities
        identity_best_match: Dict[str, Dict[str, Any]] = {}
        
        for i in range(len(db_weights)):
            name = labels[i]
            sim = self.similarity_engine.cosine_similarity(w, db_weights[i])
            sim_pct = max(0.0, min(100.0, sim * 100.0))
            
            gender = self.get_identity_metadata(name)
            
            # Just default expression for database images
            expr = "Neutral"
            
            match_status = "MATCH" if sim_pct >= 70.0 else "NOT MATCH"
            
            if name not in identity_best_match or sim_pct > identity_best_match[name]["similarity"]:
                identity_best_match[name] = {
                    "name": name,
                    "gender": gender,
                    "expression": expr,
                    "similarity": round(sim_pct, 1),
                    "confidence": round(sim_pct, 1),
                    "match_status": match_status
                }
                
        # Sort by similarity descending
        sorted_matches = sorted(identity_best_match.values(), key=lambda x: x["similarity"], reverse=True)
        
        return {
            "query_face_b64": face_b64,
            "matches": sorted_matches[:5] # Return top 5 matches
        }
