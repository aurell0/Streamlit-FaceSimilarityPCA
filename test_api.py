import os
import cv2
import numpy as np
from fastapi.testclient import TestClient

# Set up testing context
from main import app

client = TestClient(app)

def test_api():
    print("\n" + "="*50)
    print("Mulai Pengujian API Integrasi Programmatic...")
    print("="*50)

    # 1. Test GET /eigenfaces
    print("Menguji GET /eigenfaces...")
    response = client.get("/eigenfaces?limit=5")
    assert response.status_code == 200, f"Error eigenfaces: {response.text}"
    data = response.json()
    assert "eigenfaces" in data
    assert len(data["eigenfaces"]) > 0
    print("[OK] GET /eigenfaces berhasil.")

    # 2. Test GET /variance-chart
    print("Menguji GET /variance-chart...")
    response = client.get("/variance-chart?limit=30")
    assert response.status_code == 200, f"Error variance-chart: {response.text}"
    data = response.json()
    assert "labels" in data
    assert "individual" in data
    assert "cumulative" in data
    assert len(data["individual"]) > 0
    print("[OK] GET /variance-chart berhasil.")

    # 3. Test GET /pca-projection
    print("Menguji GET /pca-projection...")
    response = client.get("/pca-projection")
    assert response.status_code == 200, f"Error pca-projection: {response.text}"
    data = response.json()
    assert "database" in data
    assert len(data["database"]) > 0
    print("[OK] GET /pca-projection berhasil.")

    # 4. Test GET /history
    print("Menguji GET /history...")
    response = client.get("/history")
    assert response.status_code == 200, f"Error history: {response.text}"
    data = response.json()
    assert isinstance(data, list)
    print("[OK] GET /history berhasil.")

    # 5. Test POST /compare with mock images
    print("Menguji POST /compare...")
    # Create two dummy images of shape 150x150x3
    img1 = np.ones((150, 150, 3), dtype=np.uint8) * 128
    img2 = np.ones((150, 150, 3), dtype=np.uint8) * 140
    
    _, buffer1 = cv2.imencode(".jpg", img1)
    _, buffer2 = cv2.imencode(".jpg", img2)
    
    files = {
        "file1": ("face1.jpg", buffer1.tobytes(), "image/jpeg"),
        "file2": ("face2.jpg", buffer2.tobytes(), "image/jpeg")
    }
    
    data = {
        "threshold": "70.0",
        "threshold_mode": "gte",
        "num_components": "30",
        "similarity_method": "cosine"
    }
    
    response = client.post("/compare", files=files, data=data)
    assert response.status_code == 200, f"Error compare: {response.text}"
    res_data = response.json()
    assert "similarity_score" in res_data
    assert "match_status" in res_data
    assert "face1_detail" in res_data
    assert "face2_detail" in res_data
    assert "features" in res_data
    assert "insights" in res_data
    print("[OK] POST /compare berhasil.")
    
    print("\n" + "="*50)
    print("SEMUA PENGUJIAN INTEGRASI PROGRAMMATIC BERHASIL!")
    print("="*50)

if __name__ == "__main__":
    try:
        test_api()
    except Exception as e:
        print(f"[FAIL] PENGUJIAN GAGAL: {e}")
        import sys
        sys.exit(1)
