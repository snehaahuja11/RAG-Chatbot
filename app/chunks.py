import uuid
from pathlib import Path
import chromadb
import httpx
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from app.config import settings

_embedding_model = SentenceTransformer(settings.embedding_model)
_chroma = chromadb.PersistentClient(path=settings.chroma_dir)
_collection = _chroma.get_or_create_collection(
    name=settings.collection_name, metadata={"hnsw:space": "cosine"}
)

def extract_pdf_pages(path: Path):
    reader = PdfReader(str(path))
    output = []
    for page_no, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        if text:
            output.append((page_no, text))
    return output

def chunk_text(text: str, size: int, overlap: int):
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = max(text.rfind(". ", start, end), text.rfind(" ", start, end))
            if boundary > start + size // 2:
                end = boundary + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]

def embed_texts(texts):
    return _embedding_model.encode(texts, normalize_embeddings=True).tolist()

def index_pdf(path: Path, document_id: str, filename: str):
    pages = extract_pdf_pages(path)
    ids, texts, metadata = [], [], []
    for page_no, page_text in pages:
        for chunk_no, chunk in enumerate(chunk_text(
            page_text, settings.chunk_size, settings.chunk_overlap
        )):
            ids.append(f"{document_id}:{page_no}:{chunk_no}:{uuid.uuid4().hex[:8]}")
            texts.append(chunk)
            metadata.append({"document_id": document_id, "filename": filename, "page": page_no})
    if not texts:
        raise ValueError("No extractable text found. Scanned PDFs need OCR.")
    _collection.add(ids=ids, documents=texts, metadatas=metadata,
                    embeddings=embed_texts(texts))
    return {"pages": len(pages), "chunks": len(texts)}

def list_documents():
    data = _collection.get(include=["metadatas"])
    grouped = {}
    for meta in data.get("metadatas") or []:
        key = meta["document_id"]
        item = grouped.setdefault(key, {"document_id": key, "filename": meta["filename"],
                                        "pages_seen": set(), "chunks": 0})
        item["pages_seen"].add(meta["page"])
        item["chunks"] += 1
    return [{"document_id": x["document_id"], "filename": x["filename"],
             "pages": len(x["pages_seen"]), "chunks": x["chunks"]}
            for x in grouped.values()]

def delete_document(document_id: str):
    found = _collection.get(where={"document_id": document_id}, include=[])
    if not found.get("ids"):
        return False
    _collection.delete(where={"document_id": document_id})
    return True

def retrieve(question: str, document_id: str | None, top_k: int):
    filters = {"where": {"document_id": document_id}} if document_id else {}
    result = _collection.query(query_embeddings=[embed_texts([question])[0]],
        n_results=top_k, include=["documents", "metadatas", "distances"], **filters)
    docs = (result.get("documents") or [[]])[0]
    metas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    return [{"chunk": doc, "document_id": meta["document_id"],
             "filename": meta["filename"], "page": int(meta["page"]),
             "distance": float(dist)}
            for doc, meta, dist in zip(docs, metas, distances)]

async def generate_answer(question: str, sources: list[dict]):
    if not sources:
        return "I couldn't find relevant information in the uploaded PDFs."
    context = "\n\n".join(
        f"[Source {i+1}: {s['filename']}, page {s['page']}]\n{s['chunk']}"
        for i, s in enumerate(sources))
    prompt = f"""You answer questions about PDFs. Use ONLY the context below.
If the answer is not present, say you cannot find it in the uploaded PDFs.
Do not invent facts. Cite supporting context as [Source 1], [Source 2], etc.

CONTEXT:
{context}

QUESTION:
{question}
"""
    async with httpx.AsyncClient(timeout=180) as client:
        response = await client.post(
            f"{settings.ollama_base_url.rstrip('/')}/api/chat",
            json={"model": settings.ollama_model,
                  "messages": [{"role": "user", "content": prompt}],
                  "stream": False, "options": {"temperature": 0.1}})
        response.raise_for_status()
        data = response.json()
    return data.get("message", {}).get("content", "").strip()
