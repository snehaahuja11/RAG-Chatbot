from pydantic import BaseModel, Field
class QuestionRequest(BaseModel):
    question: str = Field(min_length=2, max_length=4000)
    document_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
class Source(BaseModel):
    document_id: str
    filename: str
    page: int
    chunk: str
    distance: float | None = None
class QuestionResponse(BaseModel):
    answer: str
    sources: list[Source]
class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    pages: int
    chunks: int
