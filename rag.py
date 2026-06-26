"""
RAG Pipeline — FAISS + LangChain (LCEL) + HuggingFace Embeddings
LLM backend: Ollama (fully local, no API keys required)

Ubuntu setup:
  curl -fsSL https://ollama.com/install.sh | sh
  ollama pull llama3.2          # or any model you prefer
  pip install langchain langchain-community langchain-ollama \
              langchain-huggingface langchain-text-splitters \
              sentence-transformers faiss-cpu pypdf python-dotenv
"""

import sys
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_ollama import ChatOllama
from tqdm import tqdm
import time

# ─── Config ──────────────────────────────────────────────────────────────────────

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Increase these at the top
CHUNK_SIZE    = 1024   # was 512
CHUNK_OVERLAP = 128    # was 64
TOP_K         = 6      # was 4
INDEX_PATH      = "faiss_index"
OLLAMA_MODEL    = "llama3.2"   # change to any model you have pulled


# ─── Prompt ──────────────────────────────────────────────────────────────────────

# Replace RAG_PROMPT with a less restrictive version
RAG_PROMPT = PromptTemplate.from_template("""You are a helpful research assistant. Answer the question based on the context below.
Reason from the context and synthesize an answer even if the exact phrasing differs.
Only say you don't know if the topic is genuinely absent from the context.

Context:
{context}

Question: {question}

Answer:""")


# ─── Document loading ────────────────────────────────────────────────────────────

def load_documents(docs_dir: str = "docs") -> list[Document]:
    path = Path(docs_dir)
    if not path.exists():
        raise FileNotFoundError(f"Docs directory not found: {docs_dir}")

    docs: list[Document] = []
    for f in path.glob("**/*.txt"):
        docs.extend(TextLoader(str(f), encoding="utf-8").load())
        print(f"  Loaded: {f.name}")
    for f in path.glob("**/*.pdf"):
        docs.extend(PyPDFLoader(str(f)).load())
        print(f"  Loaded: {f.name} (PDF)")

    if not docs:
        raise ValueError(f"No .txt or .pdf files found in {docs_dir}")

    print(f"\n✓ Loaded {len(docs)} document(s)")
    return docs


# ─── Chunking ────────────────────────────────────────────────────────────────────

def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"✓ Split into {len(chunks)} chunks  (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunks


# ─── Embeddings + FAISS ──────────────────────────────────────────────────────────

def _embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

def build_vectorstore(chunks: list[Document], save_path: str = INDEX_PATH) -> FAISS:
    print(f"\nBuilding FAISS index with '{EMBEDDING_MODEL}'...")
    vs = FAISS.from_documents(chunks, _embeddings())
    vs.save_local(save_path)
    print(f"✓ FAISS index saved to '{save_path}/'")
    return vs

def load_vectorstore(save_path: str = INDEX_PATH) -> FAISS:
    vs = FAISS.load_local(save_path, _embeddings(), allow_dangerous_deserialization=True)
    print(f"✓ Loaded FAISS index from '{save_path}/'")
    return vs


# ─── LLM ─────────────────────────────────────────────────────────────────────────

def get_llm(model: str = OLLAMA_MODEL) -> ChatOllama:
    """Connect to a locally running Ollama instance."""
    print(f"Using Ollama model: {model}")
    return ChatOllama(model=model, temperature=0)


# ─── LCEL RAG chain ──────────────────────────────────────────────────────────────

def format_docs(docs: list[Document]) -> str:
    return "\n\n---\n\n".join(doc.page_content for doc in docs)

def build_rag_chain(vectorstore: FAISS, llm: ChatOllama):
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K},
    )
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )
    return chain, retriever

def query(chain, retriever, question: str) -> dict:
    tokens = []
    start  = time.time()

    with tqdm(desc="Generating", unit=" tok", dynamic_ncols=True, bar_format="{desc}: {n} tokens [{elapsed}]") as pbar:
        for chunk in chain.stream(question):
            tokens.append(chunk)
            pbar.update(len(chunk.split()) if chunk else 0)  # word-level count

    elapsed = time.time() - start
    answer  = "".join(tokens).strip()
    words   = len(answer.split())
    print(f"  ✓ ~{words} words in {elapsed:.1f}s\n")

    sources = retriever.invoke(question)
    return {
        "answer": answer,
        "sources": [
            {
                "source":  doc.metadata.get("source", "unknown"),
                "snippet": doc.page_content[:200].replace("\n", " "),
            }
            for doc in sources
        ],
    }

# ─── CLI ─────────────────────────────────────────────────────────────────────────

def ingest(docs_dir: str = "docs"):
    print(f"\n{'='*52}\n  RAG Pipeline — Ingestion\n{'='*52}\n")
    docs   = load_documents(docs_dir)
    chunks = split_documents(docs)
    build_vectorstore(chunks)
    print("\n✓ Done. Run with --query to ask questions.")

def interactive(model: str = OLLAMA_MODEL):
    if not Path(INDEX_PATH).exists():
        print("No FAISS index found. Run with --ingest first.")
        sys.exit(1)

    print(f"\n{'='*52}\n  RAG Pipeline — Q&A  [ollama/{model}]\n{'='*52}")
    vs               = load_vectorstore()
    llm              = get_llm(model)
    chain, retriever = build_rag_chain(vs, llm)

    print("\nType your question (or 'quit' to exit).\n")
    while True:
        try:
            question = input("Q: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!"); break
        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("Bye!"); break

        result = query(chain, retriever, question)
        print(f"\nA: {result['answer']}\n")
        print("Sources:")
        for s in result["sources"]:
            print(f"  • [{Path(s['source']).name}]  {s['snippet']}…")
        print()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RAG pipeline — FAISS + LangChain + Ollama (no API keys)")
    parser.add_argument("--ingest", action="store_true", help="Ingest docs and build FAISS index")
    parser.add_argument("--query",  action="store_true", help="Run interactive Q&A")
    parser.add_argument("--docs",   default="docs",      help="Docs directory (default: docs/)")
    parser.add_argument("--model",  default=OLLAMA_MODEL, help=f"Ollama model name (default: {OLLAMA_MODEL})")
    args = parser.parse_args()

    if args.ingest:
        ingest(args.docs)
    elif args.query:
        interactive(args.model)
    else:
        # Demo mode: ingestion + retrieval only (no LLM call)
        print("\n── Demo: ingestion + retrieval (no LLM) ──\n")
        docs      = load_documents(args.docs)
        chunks    = split_documents(docs)
        vs        = build_vectorstore(chunks)
        retriever = vs.as_retriever(search_kwargs={"k": 3})

        demo_questions = [
            "What is FAISS and what is it used for?",
            "How does deep learning relate to machine learning?",
            "What is LangChain?",
        ]
        for q in demo_questions:
            print(f"\nQ: {q}")
            results = retriever.invoke(q)
            best    = results[0]
            src     = Path(best.metadata.get("source", "?")).name
            print(f"A (retrieved): [{src}] {best.page_content[:300].strip()}…")