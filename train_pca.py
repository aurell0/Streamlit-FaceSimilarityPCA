import cv2
import numpy as np
import os

# =====================================================
# PARAMETER
# =====================================================

DATASET_PATH = "dataset"
FACE_SIZE = (100, 100)
NUM_COMPONENTS = 200

# =====================================================
# LOAD HAAR CASCADE
# =====================================================

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    raise Exception(
        "Haar Cascade gagal dimuat!"
    )

print("Haar Cascade berhasil dimuat")

# =====================================================
# DETEKSI WAJAH DENGAN ROTASI
# =====================================================

def detect_face(gray):

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.05,
        minNeighbors=3,
        minSize=(20, 20)
    )

    if len(faces) > 0:

        faces = sorted(
            faces,
            key=lambda f: f[2] * f[3],
            reverse=True
        )

        return faces[0], gray

    angles = [-30, -20, -10, 10, 20, 30]

    h, w = gray.shape

    for angle in angles:

        center = (w // 2, h // 2)

        M = cv2.getRotationMatrix2D(
            center,
            angle,
            1.0
        )

        rotated = cv2.warpAffine(
            gray,
            M,
            (w, h)
        )

        faces = face_cascade.detectMultiScale(
            rotated,
            scaleFactor=1.05,
            minNeighbors=3,
            minSize=(20, 20)
        )

        if len(faces) > 0:

            faces = sorted(
                faces,
                key=lambda f: f[2] * f[3],
                reverse=True
            )

            print(
                f"    -> Wajah terdeteksi setelah rotasi {angle}°"
            )

            return faces[0], rotated

    return None, gray


# =====================================================
# LOAD DAN PREPROCESS WAJAH
# =====================================================

def load_face_image(image_path):

    img = cv2.imread(image_path)

    if img is None:
        raise Exception(
            f"Gagal membaca gambar: {image_path}"
        )

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.equalizeHist(gray)

    face_data, processed_gray = detect_face(
        gray
    )

    if face_data is None:

        print(
            f"    -> Warning: wajah tidak terdeteksi"
        )

        print(
            f"    -> Menggunakan seluruh gambar"
        )

        face = cv2.resize(
            gray,
            FACE_SIZE
        )

        return face.flatten().astype(
            np.float64
        )

    x, y, w, h = face_data

    print(
        f"    -> Crop wajah berhasil ({w}x{h})"
    )

    padding = 20

    x1 = max(0, x - padding)
    y1 = max(0, y - padding)

    x2 = min(
        processed_gray.shape[1],
        x + w + padding
    )

    y2 = min(
        processed_gray.shape[0],
        y + h + padding
    )

    face = processed_gray[
        y1:y2,
        x1:x2
    ]

    face = cv2.resize(
        face,
        FACE_SIZE
    )

    return face.flatten().astype(
        np.float64
    )

# =====================================================
# LOAD DATASET
# =====================================================

X = []
labels = []

print("\n" + "="*50)
print("MEMBACA DATASET")
print("="*50)

if not os.path.exists(DATASET_PATH):
    raise Exception(
        f"Folder '{DATASET_PATH}' tidak ditemukan!"
    )

person_folders = os.listdir(DATASET_PATH)

print("\nFolder yang ditemukan:")
print(person_folders)

for person in person_folders:

    person_path = os.path.join(
        DATASET_PATH,
        person
    )

    if not os.path.isdir(person_path):
        continue

    print(f"\nMemproses folder: {person}")

    for file in os.listdir(person_path):

        if file.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):

            image_path = os.path.join(
                person_path,
                file
            )

            try:

                face_vector = load_face_image(
                    image_path
                )

                X.append(face_vector)

                labels.append(person)

                print(
                    f"  [OK] Loaded: {file}"
                )

            except Exception as e:

                print(
                    f"  [SKIP] Skip: {file}"
                )
                print(
                    f"    Alasan: {e}"
                )

# =====================================================
# DEBUG
# =====================================================

print("\n" + "="*50)
print("DEBUG DATASET")
print("="*50)

print("Jumlah gambar berhasil dimuat :", len(X))
print("Jumlah label :", len(labels))

if len(X) == 0:

    raise Exception(
        "\nTidak ada gambar yang berhasil dimuat!\n"
        "Periksa:\n"
        "1. Struktur folder dataset\n"
        "2. Format gambar (.jpg/.png)\n"
        "3. Apakah wajah terdeteksi"
    )

# =====================================================
# KONVERSI KE ARRAY
# =====================================================

X = np.array(X)

print("\nShape Matriks X:")
print(X.shape)

# contoh:
# (40,10000)

# =====================================================
# HITUNG MEAN FACE
# =====================================================

print("\nMenghitung Mean Face...")

mean_face = np.mean(
    X,
    axis=0
)

print("Mean Face selesai")

# =====================================================
# CENTERING DATA
# =====================================================

print("\nCentering Data...")

X_centered = X - mean_face

print("Centering selesai")

# =====================================================
# PCA DENGAN SVD
# =====================================================

print("\nMenghitung SVD...")

U, S, VT = np.linalg.svd(
    X_centered,
    full_matrices=False
)

print("SVD selesai")

# =====================================================
# MENENTUKAN JUMLAH KOMPONEN
# =====================================================
print("X Shape :", X.shape)
print("VT Shape :", VT.shape)

max_components = min(
    NUM_COMPONENTS,
    VT.shape[0]
)

eigenfaces = VT[:max_components]

print(
    f"{max_components} Principal Components dipilih"
)

# =====================================================
# PROYEKSI DATA LATIH
# =====================================================

print("\nMembuat Face Representation...")

face_weights = (
    X_centered @ eigenfaces.T
)

print("Face Representation selesai")

# =====================================================
# SIMPAN MODEL PCA
# =====================================================

np.savez(
    "pca_model.npz",
    mean_face=mean_face,
    eigenfaces=eigenfaces,
    face_weights=face_weights,
    labels=np.array(labels)
)

print("\n" + "="*50)
print("PCA BERHASIL DIBUAT")
print("="*50)

print(
    "File tersimpan: pca_model.npz"
)

print(
    "Shape Mean Face :",
    mean_face.shape
)

print(
    "Shape Eigenfaces :",
    eigenfaces.shape
)

print(
    "Shape Face Weights :",
    face_weights.shape
)

print(
    "Jumlah Identitas :",
    len(set(labels))
)