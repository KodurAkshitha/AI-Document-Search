import os
import shutil

from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel

from app.rag import RAGService
from app.config import settings

router = APIRouter()

# Initialize RAG Service
rag_service = RAGService()


class ChatRequest(BaseModel):
    question: str


@router.get("/")
def home():
    """
    Health Check Endpoint
    """

    return {
        "message": "AI Document Search RAG API Running"
    }


@router.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload PDF
    Extract Text
    Create Chunks
    Generate Embeddings
    Save FAISS Index
    """

    if not file.filename.endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed"
        )

    try:
        # Ensure uploads folder exists
        os.makedirs(settings.UPLOAD_FOLDER, exist_ok=True)

        file_path = os.path.join(
            settings.UPLOAD_FOLDER,
            file.filename
        )

        # Save uploaded PDF
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Process PDF
        result = rag_service.process_pdf(file_path)

        return {
            "message": "PDF uploaded successfully",
            "file_name": file.filename,
            "pages": result["pages"],
            "chunks": result["chunks"]
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


@router.post("/chat")
async def chat(request: ChatRequest):
    """
    Ask Questions From Uploaded PDF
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