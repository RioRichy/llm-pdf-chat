# LLM PDF Chat – RAG Question Answering
Upload a PDF and ask questions. Pipeline: PDF → chunks → embeddings (MiniLM) → FAISS → top-k retrieval → LLM answer.

## Run
```
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key
uvicorn app:app --reload
```
Open http://127.0.0.1:8000/docs, call `/upload` then `/ask`.
The response includes `response_time_sec` – use your real number on your resume.
