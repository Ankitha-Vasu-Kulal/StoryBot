#!/usr/bin/env python3
"""
RAG Chatbot (LangChain + Hugging Face Inference + Pinecone)
- Works on Python 3.13 by avoiding local PyTorch/FAISS; uses API-based embeddings & LLM
- Features: PDF ingestion, Pinecone vector store, relevance gating ("I don't know" for out‑of‑scope),
            CLI chat loop and optional FastAPI server.

Quick start (after installing dependencies and creating .env):
  python rag_bot.py ingest ./data           # index PDFs in ./data
  python rag_bot.py chat                    # interactive chat
  python rag_bot.py serve --host 0.0.0.0    # REST API on /chat
  python rag_bot.py serve --host 0.0.0.0 --port 8000
  streamlit run app.py'

Env vars (set in a .env file):
  HUGGINGFACEHUB_API_TOKEN=...
  PINECONE_API_KEY=...
  PINECONE_INDEX_NAME=doc-bot-index
  HF_EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
  HF_LLM_MODEL=mistralai/Mistral-7B-Instruct-v0.3
  HF_TEMPERATURE=0.2
  HF_MAX_NEW_TOKENS=512
  RAG_TOP_K=4
  RAG_RELEVANCE_THRESHOLD=0.5   # 0..1, higher = stricter

Dependencies to install in your venv:
  pip install -U langchain langchain-core langchain-community \
      langchain-text-splitters langchain-huggingface langchain-pinecone \
      pinecone-client pypdf python-dotenv fastapi uvicorn

"""
from __future__ import annotations
import argparse
import glob
import os
import sys
from typing import List, Tuple, Optional

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import (
    HuggingFaceEndpointEmbeddings,
    HuggingFaceEndpoint,
    ChatHuggingFace,
)
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from langchain.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser

# Optional REST API
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

load_dotenv()

# ------------------------- Config helpers -------------------------

def env(key: str, default: Optional[str] = None) -> str:
    val = os.getenv(key, default)
    if val is None:
        raise RuntimeError(f"Missing required env var: {key}")
    return val

# ------------------------- Data loading -------------------------

def load_documents_from_folder(folder: str) -> List[Document]:
    """Load PDFs and .txt files from a folder into LangChain Documents."""
    folder = os.path.abspath(folder)
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Data folder does not exist: {folder}")

    docs: List[Document] = []

    # PDFs
    for path in sorted(glob.glob(os.path.join(folder, "**", "*.pdf"), recursive=True)):
        loader = PyPDFLoader(path)
        docs.extend(loader.load())

    # Plain text
    for path in sorted(glob.glob(os.path.join(folder, "**", "*.txt"), recursive=True)):
        loader = TextLoader(path, encoding="utf-8")
        docs.extend(loader.load())

    if not docs:
        print(f"No PDFs or .txt files found in: {folder}", file=sys.stderr)
    return docs


def split_documents(docs: List[Document], chunk_size: int = 1000, chunk_overlap: int = 150) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)

# ------------------------- Embeddings & Vector store -------------------------

def build_embeddings():
    hf_token = env("HUGGINGFACEHUB_API_TOKEN")
    model = os.getenv("HF_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    return HuggingFaceEndpointEmbeddings(
        model=model,
        task="feature-extraction",
        huggingfacehub_api_token=hf_token,
    )


def ensure_pinecone_index(index_name: str, dims: int) -> None:
    pc = Pinecone(api_key=env("PINECONE_API_KEY"))
    existing = {i["name"] for i in pc.list_indexes()}
    if index_name not in existing:
        # Create a serverless index (change region/cloud if needed)
        pc.create_index(
            name=index_name,
            dimension=dims,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        print(f"Created Pinecone index '{index_name}' with dim={dims}")
    else:
        print(f"Using existing Pinecone index '{index_name}'")


def build_vectorstore(index_name: str, embeddings) -> PineconeVectorStore:
    # langchain-pinecone convenience wrapper
    return PineconeVectorStore(index_name=index_name, embedding=embeddings, pinecone_api_key=env("PINECONE_API_KEY"))


# ------------------------- LLM & Prompt -------------------------

def build_llm():
    hf_token = env("HUGGINGFACEHUB_API_TOKEN")
    repo_id = os.getenv("HF_LLM_MODEL", "mistralai/Mistral-7B-Instruct-v0.3")
    max_new = int(os.getenv("HF_MAX_NEW_TOKENS", "512"))
    temp = float(os.getenv("HF_TEMPERATURE", "0.2"))

    endpoint = HuggingFaceEndpoint(
        repo_id=repo_id,
        task="text-generation",
        huggingfacehub_api_token=hf_token,
        max_new_tokens=max_new,
        temperature=temp,
        do_sample=temp > 0,
        # Optional generation params:
        repetition_penalty=1.1,
        return_full_text=False,
    )
    return ChatHuggingFace(llm=endpoint)


def build_prompt():
    system = (
        "You are a helpful assistant that answers ONLY using the provided context. "
        "If the context is insufficient to answer, reply exactly: 'I don't know based on the provided documents.' "
        "Be concise. Include brief citations like (source: filename p.X) when relevant."
    )
    template = ChatPromptTemplate.from_messages([
        ("system", system),
        ("human", "Question: {question}\n\nContext:\n{context}"),
    ])
    return template


# ------------------------- RAG core -------------------------

def format_docs_for_context(docs: List[Document]) -> str:
    lines = []
    for d in docs:
        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", None)
        cite = f" (source: {os.path.basename(src)}" + (f" p.{page}" if page is not None else "") + ")"
        lines.append(d.page_content.strip() + cite)
    return "\n\n---\n\n".join(lines)


def retrieve_with_scores(vectorstore: PineconeVectorStore, query: str, k: int) -> List[Tuple[Document, float]]:
    # Relevance scores normalized to [0,1] (higher is more similar)
    return vectorstore.similarity_search_with_relevance_scores(query, k=k)


def answer_query(query: str, vectorstore: PineconeVectorStore, chat_model) -> dict:
    k = int(os.getenv("RAG_TOP_K", "4"))
    threshold = float(os.getenv("RAG_RELEVANCE_THRESHOLD", "0.5"))

     # --- NEW: recognize bot name / greetings ---
    normalized = query.strip().lower()
    if normalized in ["grandma", "hey grandma", "hello grandma", "hi grandma","hey"]:
        return {
            "answer": "👵 Hello dear! I’m Grandma, your story guide. Ask me anything from *Grandma’s Bag of Stories*!",
            "sources": [],
            "reason": "greeting",
        }

    docs_scores = retrieve_with_scores(vectorstore, query, k=k)
    if not docs_scores:
        return {
            "answer": "I don't know based on the provided documents.",
            "sources": [],
            "reason": "no_docs",
        }

    # Gate by top document's relevance
    top_doc, top_score = docs_scores[0]
    if top_score < threshold:
        return {
            "answer": "I don't know based on the provided documents.",
            "sources": [],
            "reason": f"below_threshold:{top_score:.3f}",
        }

    # Build context from the top-k retrieved docs
    docs = [d for d, _ in docs_scores]
    context = format_docs_for_context(docs)

    prompt = build_prompt()
    chain = prompt | chat_model | StrOutputParser()
    answer = chain.invoke({"question": query, "context": context}).strip()

    sources = [
        {
            "source": os.path.basename(d.metadata.get("source", "unknown")),
            "page": d.metadata.get("page"),
        }
        for d in docs
    ]

    return {"answer": answer, "sources": sources, "reason": "ok"}


# ------------------------- Ingestion -------------------------

def ingest_folder(data_folder: str) -> None:
    print(f"Loading documents from: {data_folder}")
    raw_docs = load_documents_from_folder(data_folder)
    if not raw_docs:
        print("No documents loaded. Exiting.")
        return

    print(f"Loaded {len(raw_docs)} documents. Splitting...")
    chunks = split_documents(raw_docs)
    print(f"Split into {len(chunks)} chunks.")

    embeddings = build_embeddings()
    dims = len(embeddings.embed_query("dimension probe"))

    index_name = os.getenv("PINECONE_INDEX_NAME", "doc-bot-index")
    ensure_pinecone_index(index_name, dims)

    print("Creating vector store and adding documents (this may take a while)...")
    vs = build_vectorstore(index_name, embeddings)
    vs.add_documents(chunks)
    print("Ingestion complete.")


# ------------------------- CLI Chat -------------------------

def interactive_chat() -> None:
    index_name = os.getenv("PINECONE_INDEX_NAME", "doc-bot-index")
    embeddings = build_embeddings()
    vs = build_vectorstore(index_name, embeddings)
    llm = build_llm()

    print("\nRAG Chatbot ready. Type your questions. Ctrl+C to exit.\n")
    try:
        while True:
            q = input("you> ").strip()
            if not q:
                continue
            resp = answer_query(q, vs, llm)
            print(f"bot> {resp['answer']}")
            if resp.get("sources"):
                print("sources:")
                for s in resp["sources"]:
                    page = f" p.{s['page']}" if s.get("page") is not None else ""
                    print(f"  - {s['source']}{page}")
    except (EOFError, KeyboardInterrupt):
        print("\nBye!")


# ------------------------- FastAPI Server -------------------------

app = FastAPI(title="RAG Chatbot")

class ChatRequest(BaseModel):
    query: str

class ChatResponse(BaseModel):
    answer: str
    sources: list
    reason: str

# Lazy singletons for API mode
_api_embeddings = None
_api_vs = None
_api_llm = None

@app.on_event("startup")
async def _startup():
    global _api_embeddings, _api_vs, _api_llm
    _api_embeddings = build_embeddings()
    _api_vs = build_vectorstore(os.getenv("PINECONE_INDEX_NAME", "doc-bot-index"), _api_embeddings)
    _api_llm = build_llm()

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    result = answer_query(req.query, _api_vs, _api_llm)
    return ChatResponse(**result)


# ------------------------- Entry point -------------------------

def main():
    parser = argparse.ArgumentParser(description="RAG Chatbot")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest PDFs/txt from a folder")
    p_ingest.add_argument("folder", help="Folder containing docs (PDF/txt)")

    sub.add_parser("chat", help="Interactive CLI chat")

    p_serve = sub.add_parser("serve", help="Serve FastAPI app")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.cmd == "ingest":
        ingest_folder(args.folder)
    elif args.cmd == "chat":
        interactive_chat()
    elif args.cmd == "serve":
        uvicorn.run("rag_bot:app", host=args.host, port=args.port, reload=False, log_level="info")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
