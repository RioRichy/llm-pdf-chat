import os, time, tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_anthropic import ChatAnthropic

app = FastAPI(title="LLM PDF Chat (RAG)")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
llm = ChatAnthropic(model=os.getenv("MODEL", "claude-sonnet-5-5"), temperature=0)
store = None  # in-memory FAISS index

class Question(BaseModel):
    question: str
    top_k: int = 4

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    global store
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a PDF")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(await file.read())
    pages = PyPDFLoader(tmp.name).load()
    chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150).split_documents(pages)
    store = FAISS.from_documents(chunks, embeddings)
    return {"status": "indexed", "pages": len(pages), "chunks": len(chunks)}

@app.post("/ask")
def ask(q: Question):
    if store is None:
        raise HTTPException(400, "Upload a PDF first")
    start = time.time()
    docs = store.similarity_search(q.question, k=q.top_k)
    context = "\n\n".join(d.page_content for d in docs)
    prompt = ("Answer ONLY from the context below. If the answer is not there, say you don't know.\n\n"
              f"Context:\n{context}\n\nQuestion: {q.question}")
    answer = llm.invoke(prompt).content
    return {"answer": answer,
            "source_pages": sorted({d.metadata.get("page", 0) + 1 for d in docs}),
            "response_time_sec": round(time.time() - start, 2)}
