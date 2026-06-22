from pydantic import BaseModel
from typing import List, Dict, Any, Optional

class TrainResponse(BaseModel):
    status: str
    message: str
    num_images: int
    num_identities: int
    num_components: int

class FaceDetail(BaseModel):
    name: str
    gender: str
    expression: str
    confidence: float
    face_detected: bool

class FeatureSimilarity(BaseModel):
    eyes: float
    nose: float
    lips: float
    jaw: float
    shape: float
    skin: float
    overall: float

class CompareResponse(BaseModel):
    id: Optional[int] = None
    similarity_score: float
    match_status: str
    category: str
    threshold: float
    threshold_mode: str
    method: str
    components: int
    face1_detail: FaceDetail
    face2_detail: FaceDetail
    face1_b64: str
    face2_b64: str
    heatmap_b64: str
    features: FeatureSimilarity
    insights: List[str]
    stats: Dict[str, Any]
    timestamp: str

class SearchMatch(BaseModel):
    name: str
    gender: str
    expression: str
    similarity: float
    confidence: float
    match_status: str

class SearchResponse(BaseModel):
    query_face_b64: str
    matches: List[SearchMatch]

class EigenfaceItem(BaseModel):
    index: int
    b64: str

class EigenfacesResponse(BaseModel):
    eigenfaces: List[EigenfaceItem]

class VarianceChartData(BaseModel):
    labels: List[str]
    individual: List[float]
    cumulative: List[float]

class PcaProjectionPoint(BaseModel):
    label: str
    x: float
    y: float

class PcaProjectionResponse(BaseModel):
    database: List[PcaProjectionPoint]
    face1: Optional[Dict[str, float]] = None
    face2: Optional[Dict[str, float]] = None
