from fastapi import FastAPI
from pydantic import BaseModel
from services.pipelines.rag_ingestion import generate_answer

app = FastAPI(title="AI-OLA RAG API")


class AskRequest(BaseModel):
    query: str
    top_k: int = 5


class AskResponse(BaseModel):
    answer: str
    sources: list[dict]


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    result = generate_answer(req.query, req.top_k)
    return AskResponse(**result)
