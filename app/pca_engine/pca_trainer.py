import os
import cv2
import numpy as np
from typing import Tuple, List, Optional
from app.face_detector.detector import FaceDetector
from app.pca_engine.pca_model import PCAModel

class PCATrainer:
    def __init__(self, detector: Optional[FaceDetector] = None):
        self.detector = detector if detector is not None else FaceDetector()

    def load_dataset(self, dataset_path: str, face_size=(100, 100)) -> Tuple[np.ndarray, List[str]]:
        """
        Loads all faces from the dataset directory, grouping by directory names as identities.
        Uses the FaceDetector for alignment and falls back to whole-image resizing if no face is found.
        """
        X = []
        labels = []
        
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Folder dataset '{dataset_path}' tidak ditemukan!")
            
        person_folders = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]
        
        for person in person_folders:
            person_path = os.path.join(dataset_path, person)
            for file in os.listdir(person_path):
                if file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                    image_path = os.path.join(person_path, file)
                    try:
                        img = cv2.imread(image_path)
                        if img is None:
                            continue
                            
                        # Try to detect and align
                        aligned_face, bbox, angle, eyes, smile = self.detector.detect_and_align(img, face_size)
                        
                        if aligned_face is None:
                            # Fallback: convert entire image to gray and resize
                            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                            gray_eq = cv2.equalizeHist(gray)
                            aligned_face = cv2.resize(gray_eq, face_size)
                            
                        # NORMALISASI TAMBAHAN
                        aligned_face = self.detector.normalize_face(
                            aligned_face
                        )
                            
                        X.append(aligned_face.flatten().astype(np.float64))
                        labels.append(person)
                    except Exception as e:
                        print(f"Gagal memuat gambar {image_path}: {e}")
                        
        if len(X) == 0:
            raise ValueError("Tidak ada gambar wajah yang berhasil dimuat dari dataset!")
            
        return np.array(X), labels

    def train(self, dataset_path: str, model_save_path: str = "pca_model.npz", max_components: int = 200) -> PCAModel:
        """
        Trains the PCA model using Singular Value Decomposition (SVD) manually.
        
        Mathematical Formulation:
            1. Form data matrix X of size N x D, where N is total images and D is pixel count (10000).
            2. Compute mean face vector: Psi = 1/N * sum(X_i) for i = 1..N.
            3. Subtract mean from each image: Phi_i = X_i - Psi, creating centered matrix X_centered.
            4. Compute Singular Value Decomposition of X_centered:
                   X_centered = U * Sigma * VT
               where:
                   - U is an N x N (or N x K) orthogonal matrix containing left singular vectors (eigenvectors of X_centered @ X_centered.T).
                   - Sigma is a diagonal matrix of singular values (square root of eigenvalues).
                   - VT is a K x D orthogonal matrix containing right singular vectors (eigenvectors of X_centered.T @ X_centered).
            5. The rows of VT correspond to the Eigenfaces!
            6. Select the first `k` components of VT: Eigenfaces_k = VT[:k].
            7. Project centered training images to PCA space: Weights = X_centered @ Eigenfaces_k.T
        """
        print("Mulai memproses dataset untuk pelatihan PCA...")
        X, labels = self.load_dataset(dataset_path)
        
        N, D = X.shape
        print(f"Dataset berhasil dimuat: {N} gambar, panjang vektor {D}")
        
        # 1. Hitung Mean Face
        print("Menghitung Mean Face...")
        mean_face = np.mean(X, axis=0)
        
        # 2. Centering Data (X - mean)
        print("Melakukan centering data...")
        X_centered = X - mean_face
        
        # 3. Hitung SVD secara manual
        print("Menghitung Singular Value Decomposition (SVD)...")
        # full_matrices=False memberikan "thin" SVD yang efisien karena N << D biasanya.
        # U shape: (N, N), S shape: (N,), VT shape: (N, D)
        U, S, VT = np.linalg.svd(X_centered, full_matrices=False)
        print("SVD selesai dilakukan.")
        
        # 4. Tentukan jumlah komponen principal
        k = min(max_components, VT.shape[0])
        eigenfaces = VT[:k]
        print(f"Memilih {k} Principal Components dari total {VT.shape[0]} komponen.")
        
        # 5. Proyeksikan data latih ke ruang PCA
        print("Memproyeksikan data latih ke ruang PCA (Face Weights)...")
        face_weights = X_centered @ eigenfaces.T
        
        # Hitung variansi komponen untuk penskalaan Mahalanobis
        variances = np.var(face_weights, axis=0)
        variances = np.where(variances == 0, 1e-6, variances)
        
        # 6. Simpan Model
        print(f"Menyimpan model ke {model_save_path}...")
        np.savez(
            model_save_path,
            mean_face=mean_face,
            eigenfaces=eigenfaces,
            face_weights=face_weights,
            labels=np.array(labels),
            singular_values=S,
            variances=variances
        )
        print("Model PCA berhasil disimpan.")
        
        return PCAModel(
            mean_face=mean_face,
            eigenfaces=eigenfaces,
            face_weights=face_weights,
            labels=np.array(labels),
            singular_values=S,
            variances=variances
        )

    def load_model(self, model_path: str = "pca_model.npz") -> PCAModel:
        """
        Loads a pre-trained PCA model from an .npz file.
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"File model '{model_path}' tidak ditemukan!")
            
        data = np.load(model_path, allow_pickle=True)
        
        # Extract properties
        mean_face = data["mean_face"]
        eigenfaces = data["eigenfaces"]
        face_weights = data["face_weights"]
        labels = data["labels"]
        singular_values = data["singular_values"] if "singular_values" in data else np.ones(len(labels))
        
        variances = data["variances"] if "variances" in data else None
        
        return PCAModel(
            mean_face=mean_face,
            eigenfaces=eigenfaces,
            face_weights=face_weights,
            labels=labels,
            singular_values=singular_values,
            variances=variances
        )
