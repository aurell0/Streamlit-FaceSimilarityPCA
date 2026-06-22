import os
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from app.routes.api import router as api_router

# Create FastAPI app instance
app = FastAPI(
    title="AI Face Similarity Analyzer",
    description="Face Similarity Analysis menggunakan PCA dan SVD manually",
    version="1.0.0"
)

# Enable Cross-Origin Resource Sharing (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure directories exist
os.makedirs("static", exist_ok=True)
os.makedirs("static/css", exist_ok=True)
os.makedirs("static/js", exist_ok=True)

# Register API Router at root so endpoints are exactly:
# /train, /compare, /search, /history, /eigenfaces, /variance-chart, /pca-projection
app.include_router(api_router)

# Mount the static directory to serve static assets (CSS, JS)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Serve frontend landing page
@app.get("/")
async def get_index():
    return FileResponse("static/index.html")

# Run using: uvicorn main:app --reload --port 8001
if __name__ == "__main__":
    import uvicorn
    print("Memulai server FastAPI di http://127.0.0.1:8001")
    uvicorn.run("main:app", host="127.0.0.1", port=8001, reload=True)
