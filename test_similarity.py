import os
import cv2
import numpy as np

# ==========================
# PARAMETER
# ==========================

TEST_IMAGE = "test/Aurel1.jpeg"

THRESHOLD = 0.80

FACE_SIZE = (100,100)

# ==========================
# LOAD MODEL
# ==========================

model = np.load(
    "pca_model.npz",
    allow_pickle=True
)

mean_face = model["mean_face"]
eigenfaces = model["eigenfaces"]
face_weights = model["face_weights"]
labels = model["labels"]

# ==========================
# LOAD CASCADE
# ==========================

face_cascade = cv2.CascadeClassifier(
    os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
)

# ==========================
# PREPROCESSING
# ==========================

def load_face_image(image_path):

    img = cv2.imread(image_path)

    if img is None:
        raise Exception("Gambar tidak ditemukan")

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5
    )

    if len(faces) == 0:
        raise Exception("Wajah tidak ditemukan")

    x,y,w,h = faces[0]

    face = gray[y:y+h, x:x+w]

    face = cv2.resize(
        face,
        FACE_SIZE
    )

    return face.flatten().astype(np.float64)

# ==========================
# COSINE SIMILARITY
# ==========================

def cosine_similarity(a, b):

    return np.dot(a,b) / (
        np.linalg.norm(a) *
        np.linalg.norm(b)
    )

# ==========================
# LOAD TEST FACE
# ==========================

test_face = load_face_image(TEST_IMAGE)

# ==========================
# CENTERING
# ==========================

test_centered = test_face - mean_face

# ==========================
# PROYEKSI PCA
# ==========================

test_weight = (
    test_centered @ eigenfaces.T
)

# ==========================
# HITUNG KEMIRIPAN
# ==========================

best_similarity = -1
best_label = None

for i in range(len(face_weights)):

    sim = cosine_similarity(
        test_weight,
        face_weights[i]
    )

    if sim > best_similarity:

        best_similarity = sim
        best_label = labels[i]

# ==========================
# HASIL
# ==========================

print("\n===== HASIL =====")
print("Identitas :", best_label)
print("Similarity :", round(best_similarity*100,2), "%")

if best_similarity >= THRESHOLD:

    print("STATUS : MIRIP")

else:

    print("STATUS : TIDAK MIRIP")
    