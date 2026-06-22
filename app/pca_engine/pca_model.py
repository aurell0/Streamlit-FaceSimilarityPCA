import numpy as np
from typing import Optional

class PCAModel:
    def __init__(
        self,
        mean_face: np.ndarray,
        eigenfaces: np.ndarray,
        face_weights: np.ndarray,
        labels: np.ndarray,
        singular_values: np.ndarray,
        variances: Optional[np.ndarray] = None
    ):
        """
        Initializes the PCA Model.
        
        Args:
            mean_face: The mean face vector, shape (D,) where D = 10000.
            eigenfaces: Eigenvectors VT, shape (K, D) where K is number of components.
            face_weights: Projections of training data, shape (N, K) where N is number of images.
            labels: Identity label for each training vector, shape (N,).
            singular_values: Singular values from SVD (diagonal of Sigma), shape (min(N, D),).
            variances: Variance of the face weights along each component, shape (K,).
        """
        self.mean_face = mean_face
        self.eigenfaces = eigenfaces
        self.face_weights = face_weights
        self.labels = labels
        self.singular_values = singular_values
        
        # Calculate component variances if not provided (needed for Mahalanobis scaling)
        if variances is None:
            self.variances = np.var(face_weights, axis=0)
            # Add epsilon to prevent division by zero for components with zero variance
            self.variances = np.where(self.variances == 0, 1e-6, self.variances)
        else:
            self.variances = variances

    def project(self, face_vector: np.ndarray, num_components: Optional[int] = None) -> np.ndarray:
        """
        Projects a flattened face vector into the PCA subspace.
        
        Formula:
            Weight = (x - MeanFace) @ Eigenfaces.T
            
        Args:
            face_vector: Grayscale 100x100 flattened face vector, shape (D,).
            num_components: Optional limit on components to project onto.
            
        Returns:
            Projected weight vector of shape (num_components,).
        """
        # Center the data
        centered = face_vector - self.mean_face
        
        # Limit components if requested
        if num_components is not None:
            active_eigenfaces = self.eigenfaces[:num_components]
        else:
            active_eigenfaces = self.eigenfaces
            
        # Project using matrix multiplication
        # Weight vector W_i = CenteredFace_i @ active_eigenfaces.T
        weights = centered @ active_eigenfaces.T
        return weights
