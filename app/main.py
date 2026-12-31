import uuid
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from app.config import settings
from app.schemas import DocumentInfo, QuestionRequest, QuestionResponse, Source
from app.chunks import delete_document, generate_answer, index_pdf, list_documents, retrieve

app = FastAPI(title="Local PDF RAG Chatbot API", version="1.0.0")
upload_dir = Path(settings.data_dir) / "uploads"
upload_dir.mkdir(parents=True, exist_ok=True)


@app.get("/health")
async def health():
    return {"status": "ok", "mode": "local-only"}

@app.post("/documents/upload", response_model=DocumentInfo)
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(400, "Only PDF files are accepted.")
    document_id = str(uuid.uuid4())
    filename = Path(file.filename).name
    path = upload_dir / f"{document_id}.pdf"
    try:
        content = await file.read()
        if not content or not content.startswith(b"%PDF"):
            raise HTTPException(400, "Empty or invalid PDF file.")
        path.write_bytes(content)
        stats = index_pdf(path, document_id, filename)
        return DocumentInfo(document_id=document_id, filename=filename,
                            pages=stats["pages"], chunks=stats["chunks"])
    except HTTPException:
        path.unlink(missing_ok=True)
        raise
    except ValueError as exc:
        path.unlink(missing_ok=True)
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        path.unlink(missing_ok=True)
        raise HTTPException(500, f"PDF processing failed: {exc}") from exc
    finally:
        await file.close()

@app.get("/documents")
async def get_documents():
    try:
        return list_documents()
    except Exception as e:
        print("DOCUMENT LIST ERROR:", repr(e))
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

@app.delete("/documents/{document_id}")
async def remove_document(document_id: str):
    if not delete_document(document_id):
        raise HTTPException(404, "Document not found.")
    (upload_dir / f"{document_id}.pdf").unlink(missing_ok=True)
    return {"deleted": True, "document_id": document_id}

@app.post("/chat", response_model=QuestionResponse)
async def chat(request: QuestionRequest):
    try:
        matches = retrieve(request.question, request.document_id, request.top_k or settings.top_k)
        answer = await generate_answer(request.question, matches)
        return QuestionResponse(answer=answer, sources=[Source(**x) for x in matches])
    except Exception as exc:
        raise HTTPException(503, f"RAG request failed: {exc}") from exc
