import base64
import numpy as np
import cv2
from fastapi import APIRouter, File, UploadFile, Form, HTTPException
from typing import List, Dict, Any, Optional

from app.models.schemas import (
    TrainResponse, CompareResponse, SearchResponse, 
    EigenfacesResponse, VarianceChartData, PcaProjectionResponse
)
from app.services.face_service import FaceService

router = APIRouter()

# Instantiate the shared FaceService orchestrator
# It will load history.db and model pca_model.npz relative to the root folder
face_service = FaceService(
    dataset_path="dataset",
    model_path="pca_model.npz",
    db_path="history.db"
) 

@router.post("/train", response_model=TrainResponse)
async def train_pca(max_components: int = Form(200)):
    """
    Triggers SVD-based PCA training on the 'dataset' directory.
    """
    try:
        res = face_service.train_pca_model(max_components)
        return TrainResponse(
            status="success",
            message="Pelatihan PCA dengan SVD berhasil diselesaikan.",
            num_images=res["num_images"],
            num_identities=res["num_identities"],
            num_components=res["num_components"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal melakukan pelatihan: {str(e)}")

@router.post("/compare", response_model=CompareResponse)
async def compare_faces(
    file1: UploadFile = File(...),
    file2: UploadFile = File(...),
    threshold: float = Form(70.0),
    threshold_mode: str = Form("gte"),
    num_components: int = Form(50),
    similarity_method: str = Form("cosine")
):
    """
    Compares two faces using the trained PCA model.
    """
    try:
        img1_bytes = await file1.read()
        img2_bytes = await file2.read()
        
        res = face_service.compare(
            img1_bytes=img1_bytes,
            img2_bytes=img2_bytes,
            threshold=threshold,
            threshold_mode=threshold_mode,
            num_components=num_components,
            similarity_method=similarity_method
        )
        return res
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Terjadi kesalahan analisis: {str(e)}")

@router.post("/search", response_model=SearchResponse)
async def search_database(
    file: UploadFile = File(...),
    num_components: int = Form(50)
):
    """
    Searches the database for matching identities.
    """
    try:
        img_bytes = await file.read()
        res = face_service.search_database(img_bytes, num_components)
        return SearchResponse(**res)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal mencari kecocokan: {str(e)}")

@router.get("/history")
async def get_history(limit: int = 50):
    """
    Returns lists of previous analysis history.
    """
    try:
        return face_service.history_repo.get_all_history(limit)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal mengambil riwayat: {str(e)}")

@router.delete("/history")
async def delete_history():
    """
    Clears all comparison logs.
    """
    try:
        face_service.history_repo.clear_all()
        return {"status": "success", "message": "Riwayat analisis berhasil dihapus."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/eigenfaces", response_model=EigenfacesResponse)
async def get_eigenfaces(limit: int = 5):
    """
    Returns the first N eigenfaces as Base64-encoded PNG images.
    """
    try:
        if face_service.model is None:
            raise HTTPException(status_code=400, detail="Model PCA belum dimuat.")
            
        eigenfaces_data = []
        eigenfaces = face_service.model.eigenfaces
        
        for i in range(min(limit, len(eigenfaces))):
            b64 = face_service.visualizer.generate_eigenface_b64(eigenfaces[i])
            eigenfaces_data.append({"index": i + 1, "b64": b64})
            
        return EigenfacesResponse(eigenfaces=eigenfaces_data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal mengambil eigenfaces: {str(e)}")

@router.get("/variance-chart", response_model=VarianceChartData)
async def get_variance_chart(limit: int = 50):
    """
    Returns individual and cumulative explained variance ratio percentages.
    """
    try:
        if face_service.model is None:
            raise HTTPException(status_code=400, detail="Model PCA belum dimuat.")
            
        data = face_service.visualizer.get_explained_variance_data(face_service.model, limit)
        labels = [f"PC {i+1}" for i in range(len(data["individual"]))]
        
        return VarianceChartData(
            labels=labels,
            individual=data["individual"],
            cumulative=data["cumulative"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal mengambil data variansi: {str(e)}")

@router.get("/pca-projection", response_model=PcaProjectionResponse)
async def get_pca_projection():
    """
    Returns coordinates (PC1, PC2) of all database records, highlighting
    the projection coords of the most recently compared face pair.
    """
    try:
        if face_service.model is None:
            raise HTTPException(status_code=400, detail="Model PCA belum dimuat.")
            
        # Get coordinates of last compared pair from history
        last_rec = face_service.history_repo.get_all_history(limit=1)
        face1_coords = None
        face2_coords = None
        
        if last_rec:
            try:
                # Extract and decode base64 grayscale face vectors
                f1_raw_b64 = last_rec[0]["face1_b64"].split(",")[-1]
                f2_raw_b64 = last_rec[0]["face2_b64"].split(",")[-1]
                
                img1_data = base64.b64decode(f1_raw_b64)
                img2_data = base64.b64decode(f2_raw_b64)
                
                nparr1 = np.frombuffer(img1_data, np.uint8)
                nparr2 = np.frombuffer(img2_data, np.uint8)
                
                gray1 = cv2.imdecode(nparr1, cv2.IMREAD_GRAYSCALE)
                gray2 = cv2.imdecode(nparr2, cv2.IMREAD_GRAYSCALE)
                
                if gray1 is not None and gray2 is not None:
                    # Project back to current PCA space
                    w1 = face_service.model.project(gray1.flatten().astype(np.float64))
                    w2 = face_service.model.project(gray2.flatten().astype(np.float64))
                    face1_coords = {"x": float(w1[0]), "y": float(w1[1])}
                    face2_coords = {"x": float(w2[0]), "y": float(w2[1])}
            except Exception as ex:
                print(f"Error projecting last history record onto scatter plot: {ex}")

        # Compile database projection coordinates
        db_points = []
        labels = face_service.model.labels
        weights = face_service.model.face_weights
        
        for i in range(len(weights)):
            db_points.append({
                "label": str(labels[i]),
                "x": float(weights[i, 0]),
                "y": float(weights[i, 1])
            })
            
        return PcaProjectionResponse(
            database=db_points,
            face1=face1_coords,
            face2=face2_coords
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal mengambil proyeksi PCA: {str(e)}")
