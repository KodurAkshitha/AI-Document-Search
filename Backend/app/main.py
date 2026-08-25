import os
import shutil

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.rag import RAGService
from app.config import settings

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes import router

app = FastAPI(
    title="AI Document Search (RAG Chatbot)",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routes
app.include_router(router)

os.makedirs(settings.UPLOAD_FOLDER, exist_ok=True)
os.makedirs(settings.VECTOR_DB_PATH, exist_ok=True)
file_path = f"{settings.UPLOAD_FOLDER}/{file.filename}"

app = FastAPI(title="AI Document Search RAG API")

# Enable CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production replace with frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create folders if not exist
os.makedirs("uploads", exist_ok=True)
os.makedirs("vectorstore", exist_ok=True)

# Initialize RAG service
rag_service = RAGService()


# Request model for chat endpoint
class ChatRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {
        "message": "AI Document Search RAG API Running"
    }


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload PDF
    Extract Text
    Create Chunks
    Generate Embeddings
    Store in FAISS
    """

    # Validate PDF
    if not file.filename.endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed"
        )

    file_path = f"uploads/{file.filename}"

    try:
        # Save uploaded file
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Process PDF and create vector store
        result = rag_service.process_pdf(file_path)

        return {
            "message": "PDF uploaded successfully",
            "file_name": file.filename,
            "details": result
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


@app.post("/chat")
async def chat(request: ChatRequest):
    """
    Ask questions from uploaded PDF
    """

    try:
        result = rag_service.ask_question(
            request.question
        )

        return {
            "question": request.question,
            "answer": result["answer"],
            "sources": result["sources"]
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )