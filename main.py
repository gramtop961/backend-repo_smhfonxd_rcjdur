import os
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import requests
from bs4 import BeautifulSoup
from database import db, create_document, get_documents
from schemas import Document, Conversation

app = FastAPI(title="Multi-Agent Research Assistant API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class IngestURL(BaseModel):
    url: str

class IngestText(BaseModel):
    content: str
    url: Optional[str] = None

class AskQuestion(BaseModel):
    question: str
    limit: int = 5

@app.get("/")
def read_root():
    return {"message": "Multi-Agent Research Assistant Backend"}

@app.get("/test")
def test_database():
    response = {
        "backend": "✅ Running",
        "database": "❌ Not Available",
        "database_url": None,
        "database_name": None,
        "connection_status": "Not Connected",
        "collections": []
    }
    try:
        if db is not None:
            response["database"] = "✅ Available"
            response["connection_status"] = "Connected"
            try:
                collections = db.list_collection_names()
                response["collections"] = collections[:10]
                response["database"] = "✅ Connected & Working"
            except Exception as e:
                response["database"] = f"⚠️  Connected but Error: {str(e)[:50]}"
        else:
            response["database"] = "⚠️  Available but not initialized"
    except Exception as e:
        response["database"] = f"❌ Error: {str(e)[:50]}"

    response["database_url"] = "✅ Set" if os.getenv("DATABASE_URL") else "❌ Not Set"
    response["database_name"] = "✅ Set" if os.getenv("DATABASE_NAME") else "❌ Not Set"
    return response

# Utilities

def fetch_url_text(url: str) -> str:
    try:
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, 'html.parser')
        # Remove script/style
        for tag in soup(["script", "style", "noscript"]):
            tag.extract()
        text = " ".join(soup.get_text(separator=" ").split())
        return text[:100000]
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to fetch URL: {str(e)}")


def simple_summarize(text: str, max_sentences: int = 5) -> str:
    # Extremely lightweight summarizer: take first N sentences after basic cleanup
    import re
    sentences = re.split(r"(?<=[.!?])\s+", text)
    summary = " ".join(sentences[:max_sentences])
    return summary


def keyword_vectorize(text: str) -> set:
    import re
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    stop = set("""a an the and or but if then else on in at to for of by with from as is are was were be been being have has had do does did this that these those you your i we they it its our their not can will would should could about into over under more less also than such using use based""".split())
    return set(t for t in tokens if t not in stop and len(t) > 2)


def relevance_score(query: str, content: str) -> float:
    qset = keyword_vectorize(query)
    dset = keyword_vectorize(content)
    if not qset or not dset:
        return 0.0
    overlap = len(qset & dset)
    return overlap / (len(qset) + 1e-6)

# Ingestion endpoints

@app.post("/api/ingest/url")
def ingest_url(payload: IngestURL):
    raw = fetch_url_text(payload.url)
    summary = simple_summarize(raw)
    doc = Document(source_type="url", url=payload.url, content=raw, summary=summary)
    doc_id = create_document("document", doc)
    return {"id": doc_id, "summary": summary}

@app.post("/api/ingest/text")
def ingest_text(payload: IngestText):
    summary = simple_summarize(payload.content)
    doc = Document(source_type="text", url=payload.url, content=payload.content, summary=summary)
    doc_id = create_document("document", doc)
    return {"id": doc_id, "summary": summary}

@app.get("/api/documents")
def list_documents(limit: int = 20):
    docs = get_documents("document", {}, limit)
    # Convert ObjectId to str if present
    for d in docs:
        if "_id" in d:
            d["id"] = str(d.pop("_id"))
    return {"items": docs}

# QA endpoint with simple multi-agent steps

@app.post("/api/ask")
def ask_question(payload: AskQuestion):
    # Retrieve documents
    docs = get_documents("document", {}, payload.limit)
    # Rank by relevance
    ranked = sorted(
        [
            {
                "doc": d,
                "score": max(
                    relevance_score(payload.question, d.get("summary") or ""),
                    relevance_score(payload.question, d.get("content") or ""),
                ),
            }
            for d in docs
        ],
        key=lambda x: x["score"],
        reverse=True,
    )

    steps = []

    # Agent 1: Collector
    collected_ids = []
    collected_snippets = []
    for item in ranked[:3]:
        d = item["doc"]
        collected_ids.append(str(d.get("_id")))
        snippet = (d.get("summary") or d.get("content") or "")[:1000]
        collected_snippets.append(snippet)
    steps.append({
        "agent": "Collector",
        "action": "Selected top documents by relevance",
        "selected": collected_ids,
    })

    # Agent 2: Rephraser
    rephrased_contexts = [simple_summarize(s, 3) for s in collected_snippets]
    steps.append({
        "agent": "Rephraser",
        "action": "Compressed selected snippets",
        "snippets": rephrased_contexts,
    })

    # Agent 3: Answerer
    context_blob = "\n\n".join(rephrased_contexts)
    if not context_blob.strip():
        answer = "I couldn't find relevant information yet. Try adding sources or rephrasing the question."
    else:
        # Very naive answerer: echo key sentences that match keywords
        answer = simple_summarize(context_blob, 5)
    steps.append({
        "agent": "Answerer",
        "action": "Drafted answer from compressed context",
    })

    conv = Conversation(question=payload.question, answer=answer, steps=steps, sources=collected_ids)
    conv_id = create_document("conversation", conv)

    return {"id": conv_id, "answer": answer, "steps": steps, "sources": collected_ids}

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
