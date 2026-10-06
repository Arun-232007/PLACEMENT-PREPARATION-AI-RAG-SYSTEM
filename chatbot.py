import os
import sys
from pathlib import Path

# Ensure Windows terminal handles UTF-8 / emojis safely and unbuffered
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True)

BASE_DIR = Path(__file__).resolve().parent
VENV_PYTHON = BASE_DIR / "venv" / "Scripts" / "python.exe"

# If dependencies are missing and venv exists, automatically re-exec using venv Python
if VENV_PYTHON.exists() and Path(sys.executable).resolve() != VENV_PYTHON.resolve():
    try:
        import ollama
        import faiss
    except ImportError:
        import subprocess
        print(f"[*] Re-executing chatbot.py inside virtual environment: {VENV_PYTHON}")
        sys.exit(subprocess.call([str(VENV_PYTHON), str(Path(__file__).resolve())] + sys.argv[1:]))

import faiss
import pickle
import ollama
import numpy as np

# ---------------------------------
# Configuration & Paths
# ---------------------------------
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
INDEX_PATH = VECTORSTORE_DIR / "faiss_index.bin"
CHUNKS_PATH = VECTORSTORE_DIR / "chunks.pkl"

EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2:3b"
TOP_K = 3

def check_requirements():
    """Verify FAISS vectorstore exists."""
    if not INDEX_PATH.exists() or not CHUNKS_PATH.exists():
        print("[!] Error: Vector database not found!")
        print(f"Looked in: {VECTORSTORE_DIR}")
        print("Please run `python ingest.py` first to process PDFs into the vectorstore.")
        sys.exit(1)

def load_vectorstore():
    """Load FAISS index and chunks."""
    print("Loading vector database...")
    index = faiss.read_index(str(INDEX_PATH))
    with open(CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)
    print(f"[OK] Vector database loaded! Total Chunks: {len(chunks)}, Index Dim: {index.d}")
    return index, chunks

def check_ollama():
    """Check if Ollama is accessible and required models exist."""
    global LLM_MODEL
    try:
        models_response = ollama.list()
        available_models = [m.model for m in models_response.models] if hasattr(models_response, 'models') else []
        matched_embed = any(EMBED_MODEL in m for m in available_models)
        
        # Pick best available LLM
        if any("llama3.2:3b" in m for m in available_models):
            LLM_MODEL = "llama3.2:3b"
        elif any("llama3" in m for m in available_models):
            LLM_MODEL = next(m for m in available_models if "llama3" in m)
        
        matched_llm = any(LLM_MODEL in m for m in available_models)
        
        if not matched_embed:
            print(f"[!] Warning: Embedding model '{EMBED_MODEL}' may not be pulled. Run `ollama pull {EMBED_MODEL}`.")
        if not matched_llm:
            print(f"[!] Warning: LLM model '{LLM_MODEL}' may not be pulled. Run `ollama pull llama3.2:3b`.")
        else:
            print(f"[OK] Using Ollama LLM: {LLM_MODEL}")
    except Exception as e:
        print(f"[!] Note: Unable to check Ollama models ({e}). Please ensure Ollama is running.")

def ask_question(question: str, index, chunks):
    """Retrieve relevant context and generate answer."""
    try:
        # Create Embedding using nomic-embed-text (matches FAISS index dimension 768)
        response = ollama.embed(
            model=EMBED_MODEL,
            input=question
        )
        question_embedding = np.array(
            [response["embeddings"][0]],
            dtype="float32"
        )
        
        if question_embedding.shape[1] != index.d:
            print(f"[!] Dimension mismatch: Embedding has {question_embedding.shape[1]}, but FAISS expects {index.d}.")
            return

        # Search FAISS
        distances, indices = index.search(question_embedding, TOP_K)

        context_parts = []
        retrieved_chunks = []
        for i in indices[0]:
            if 0 <= i < len(chunks):
                context_parts.append(chunks[i])
                retrieved_chunks.append(chunks[i])

        context = "\n\n".join(context_parts)

        prompt = f"""You are an AI Placement Preparation Assistant.

Answer the question thoroughly and accurately using the context below.
Provide clear definitions, key concepts, and code syntax or examples where relevant.
If the answer cannot be determined from the context, reply:
"I couldn't find the answer in the uploaded placement materials."

Context:
{context}

Question:
{question}

Answer:"""

        print("\nAI Answer:\n" + "-" * 40)
        # Stream response
        stream = ollama.chat(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
            options={
                "temperature": 0.2,
                "num_predict": 1024
            }
        )

        full_response = ""
        for chunk in stream:
            token = ""
            if hasattr(chunk, "message") and chunk.message:
                token = getattr(chunk.message, "content", "") or ""
            elif isinstance(chunk, dict) and chunk.get("message"):
                msg_val = chunk["message"]
                token = msg_val.get("content", "") if isinstance(msg_val, dict) else (getattr(msg_val, "content", "") or "")
            if token:
                sys.stdout.write(token)
                sys.stdout.flush()
                full_response += token
        print("\n" + "-" * 40)

        show_chunks = input("\nView retrieved chunks? (y/N): ").strip().lower()
        if show_chunks == "y":
            for idx, c in enumerate(retrieved_chunks, start=1):
                print(f"\n--- Chunk {idx} ---")
                print(c)
                print("-" * 20)

    except Exception as e:
        print(f"[!] Error during query: {e}")

def main():
    print("=" * 55)
    print("AI Placement Preparation Assistant - CLI Chatbot")
    print("=" * 55)
    
    check_requirements()
    check_ollama()
    index, chunks = load_vectorstore()

    print("\nReady! Type your question below (or 'exit' / 'quit' to stop).\n")
    while True:
        try:
            question = input("\nAsk your question: ").strip()
            if not question:
                continue
            if question.lower() in ("exit", "quit", "q"):
                print("Goodbye and good luck with your placement preparation!")
                break
            ask_question(question, index, chunks)
        except (KeyboardInterrupt, EOFError):
            print("\nExiting. Good luck!")
            break

if __name__ == "__main__":
    main()