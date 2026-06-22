# FaceSimilarityPCA2

Sistem pencarian dan analisis kemiripan wajah menggunakan PCA (Principal Component Analysis) dan SVD (Singular Value Decomposition).

## Dataset

Download dataset: https://drive.google.com/drive/folders/11Mav57g8j17HvTtgl5cQmvh7SznQpLYi?usp=drive_link

## Fitur

- Face Detection
- Face Similarity Search
- PCA Training
- SVD Dimensionality Reduction
- Similarity Heatmap
- Riwayat Pencarian

## Teknologi

- Python
- FastAPI
- OpenCV
- NumPy
- HTML
- CSS
- JavaScript

## Menjalankan Project

Install dependency:

pip install -r requirements.txt

Train model:

python train_pca.py

Jalankan server:

uvicorn main:app --reload
