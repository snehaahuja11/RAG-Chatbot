import uuid
from pathlib import Path
import httpx
from pypdf import PdfReader
from app.config import settings


# These will store our model and database.
# They will be loaded only when needed.

_embedding_model = None
_collection = None


# 1. Load the embedding model
def get_embedding_model():
    global _embedding_model

    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer

        _embedding_model = SentenceTransformer(
            settings.embedding_model
        )

    return _embedding_model


# 2. Connect to ChromaDB
def get_collection():
    global _collection

    if _collection is None:
        import chromadb

        # Create the database folder if it does not exist
        Path(settings.chroma_dir).mkdir(
            parents=True,
            exist_ok=True
        )

        # Create ChromaDB client
        chroma = chromadb.PersistentClient(
            path=settings.chroma_dir
        )

        # Create or access our collection
        _collection = chroma.get_or_create_collection(
            name=settings.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    return _collection


# 3. Extract text from every PDF page
def extract_pdf_pages(path: Path):

    reader = PdfReader(str(path))

    output = []

    for page_no, page in enumerate(reader.pages, 1):

        text = (page.extract_text() or "").strip()

        if text:
            output.append((page_no, text))

    return output


# 4. Split text into smaller chunks
def chunk_text(text: str, size: int, overlap: int):

    text = " ".join(text.split())

    chunks = []
    start = 0

    while start < len(text):

        end = min(start + size, len(text))

        if end < len(text):

            boundary = max(
                text.rfind(". ", start, end),
                text.rfind(" ", start, end)
            )

            if boundary > start + size // 2:
                end = boundary + 1

        chunks.append(text[start:end].strip())

        if end >= len(text):
            break

        start = max(end - overlap, start + 1)

    return [chunk for chunk in chunks if chunk]


# 5. Convert text into numerical embeddings
def embed_texts(texts):

    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        normalize_embeddings=True
    )

    return embeddings.tolist()


# 6. Process PDF and store its chunks in ChromaDB
def index_pdf(path: Path, document_id: str, filename: str):

    collection = get_collection()

    pages = extract_pdf_pages(path)

    ids = []
    texts = []
    metadata = []

    for page_no, page_text in pages:

        page_chunks = chunk_text(
            page_text,
            settings.chunk_size,
            settings.chunk_overlap
        )

        for chunk_no, chunk in enumerate(page_chunks):

            chunk_id = (
                f"{document_id}:{page_no}:"
                f"{chunk_no}:{uuid.uuid4().hex[:8]}"
            )

            ids.append(chunk_id)
            texts.append(chunk)

            metadata.append({
                "document_id": document_id,
                "filename": filename,
                "page": page_no
            })

    if not texts:
        raise ValueError(
            "No extractable text found. Scanned PDFs need OCR."
        )

    # Generate embeddings for all chunks
    embeddings = embed_texts(texts)

    # Save chunks, embeddings and metadata
    collection.add(
        ids=ids,
        documents=texts,
        metadatas=metadata,
        embeddings=embeddings
    )

    return {
        "pages": len(pages),
        "chunks": len(texts)
    }


# 7. Get the list of uploaded documents
def list_documents():

    collection = get_collection()

    data = collection.get(
        include=["metadatas"]
    )

    grouped = {}

    for meta in data.get("metadatas") or []:

        document_id = meta["document_id"]

        item = grouped.setdefault(
            document_id,
            {
                "document_id": document_id,
                "filename": meta["filename"],
                "pages_seen": set(),
                "chunks": 0
            }
        )

        item["pages_seen"].add(meta["page"])
        item["chunks"] += 1

    documents = []

    for item in grouped.values():

        documents.append({
            "document_id": item["document_id"],
            "filename": item["filename"],
            "pages": len(item["pages_seen"]),
            "chunks": item["chunks"]
        })

    return documents


# 8. Delete a document from ChromaDB
def delete_document(document_id: str):

    collection = get_collection()

    found = collection.get(
        where={"document_id": document_id},
        include=[]
    )

    if not found.get("ids"):
        return False

    collection.delete(
        where={"document_id": document_id}
    )

    return True


# 9. Search for relevant chunks
def retrieve(
    question: str,
    document_id: str | None,
    top_k: int
):

    collection = get_collection()

    # Generate embedding for the user's question
    question_embedding = embed_texts([question])[0]

    # Apply document filter if a document ID is provided
    filters = {}

    if document_id:
        filters["where"] = {
            "document_id": document_id
        }

    # Search ChromaDB for similar chunks
    result = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k,
        include=[
            "documents",
            "metadatas",
            "distances"
        ],
        **filters
    )

    docs = (result.get("documents") or [[]])[0]
    metas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    sources = []

    for doc, meta, distance in zip(docs, metas, distances):

        sources.append({
            "chunk": doc,
            "document_id": meta["document_id"],
            "filename": meta["filename"],
            "page": int(meta["page"]),
            "distance": float(distance)
        })

    return sources


# 10. Generate an answer using Ollama
async def generate_answer(
    question: str,
    sources: list[dict]
):

    if not sources:
        return (
            "I couldn't find relevant information "
            "in the uploaded PDFs."
        )

    # Prepare context from retrieved PDF chunks
    context = "\n\n".join(
        f"[Source {i + 1}: {source['filename']}, "
        f"page {source['page']}]\n{source['chunk']}"
        for i, source in enumerate(sources)
    )

    # Create the prompt for Llama
    prompt = f"""
You answer questions about PDFs.
Use ONLY the context below.

If the answer is not present, say you cannot
find it in the uploaded PDFs.

Do not invent facts.
Cite supporting context as [Source 1], [Source 2], etc.

CONTEXT:
{context}

QUESTION:
{question}
"""

    # Send prompt to Ollama
    async with httpx.AsyncClient(timeout=180) as client:

        response = await client.post(
            f"{settings.ollama_base_url.rstrip('/')}/api/chat",

            json={
                "model": settings.ollama_model,

                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],

                "stream": False,

                "options": {
                    "temperature": 0.1
                }
            }
        )

        response.raise_for_status()

        data = response.json()

    answer = data.get(
        "message", {}
    ).get("content", "").strip()

    return answer
