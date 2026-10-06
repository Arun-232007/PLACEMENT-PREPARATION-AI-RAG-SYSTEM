"""Automated Verification and Health Check for Placement RAG System."""

import os
import sys
import time
from pathlib import Path

# Ensure Windows terminal handles UTF-8 / symbols safely and unbuffered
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
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz
        import streamlit
    except ImportError:
        import subprocess
        print(f"[*] Re-executing test.py inside virtual environment: {VENV_PYTHON}")
        sys.exit(subprocess.call([str(VENV_PYTHON), str(Path(__file__).resolve())] + sys.argv[1:]))

DATA_DIR = BASE_DIR / "data"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
INDEX_PATH = VECTORSTORE_DIR / "faiss_index.bin"
CHUNKS_PATH = VECTORSTORE_DIR / "chunks.pkl"

def print_header(title):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)

def test_imports():
    print_header("1. Testing Core Python Imports")
    modules = [
        ("streamlit", "Streamlit UI"),
        ("faiss", "FAISS Vector Library"),
        ("ollama", "Ollama Python Client"),
        ("pymupdf", "PyMuPDF"),
        ("langchain_text_splitters", "LangChain Text Splitters"),
        ("numpy", "NumPy")
    ]
    all_ok = True
    for mod_name, label in modules:
        t0 = time.time()
        try:
            __import__(mod_name)
            elapsed = time.time() - t0
            print(f"  [PASS] {label:28} imported in {elapsed:.3f}s")
        except ImportError as e:
            print(f"  [FAIL] {label:28} Error: {e}")
            all_ok = False
    return all_ok

def test_ollama():
    print_header("2. Testing Ollama Service & Models")
    import ollama
    try:
        res = ollama.list()
        models = [m.model for m in res.models] if hasattr(res, 'models') else []
        print(f"  [INFO] Connected to Ollama server.")
        print(f"  [INFO] Found {len(models)} installed models: {', '.join(models)}")
        
        has_embed = any("nomic-embed-text" in m for m in models)
        has_llm = any("llama3.2" in m or "llama3" in m for m in models)
        
        # Pick the best available LLM model
        detected_llm = next((m for m in models if "llama3.2:3b" in m), None)
        if not detected_llm:
            detected_llm = next((m for m in models if "llama3" in m), "llama3.2:3b")

        if has_embed:
            print("  [PASS] Embedding model 'nomic-embed-text' is present.")
        else:
            print("  [FAIL] 'nomic-embed-text' not found. Run `ollama pull nomic-embed-text`.")
            
        if has_llm:
            print(f"  [PASS] LLM model '{detected_llm}' is present.")
        else:
            print("  [FAIL] LLM model not found. Run `ollama pull llama3.2:3b`.")
            
        return (has_embed and has_llm), detected_llm
    except Exception as e:
        print(f"  [FAIL] Could not connect to Ollama: {e}")
        return False, "llama3.2:3b"

def test_data_and_vectorstore():
    print_header("3. Testing Data & Vectorstore")
    import faiss
    import pickle

    # Check PDFs
    if DATA_DIR.exists():
        pdfs = [f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf")]
        print(f"  [INFO] Found {len(pdfs)} PDF file(s) in data/: {', '.join(pdfs)}")
    else:
        print("  [WARN] data/ directory missing.")

    # Check Vectorstore files
    if not INDEX_PATH.exists() or not CHUNKS_PATH.exists():
        print("  [FAIL] Vectorstore files missing! Run `python ingest.py`.")
        return None, None

    try:
        index = faiss.read_index(str(INDEX_PATH))
        with open(CHUNKS_PATH, "rb") as f:
            chunks = pickle.load(f)
        
        print(f"  [PASS] FAISS index loaded successfully.")
        print(f"  [INFO] Total vectors: {index.ntotal}, Dimension: {index.d}")
        print(f"  [PASS] Chunks loaded successfully: {len(chunks)} chunks.")
        
        if index.ntotal == len(chunks):
            print("  [PASS] Vector count matches chunk count.")
        else:
            print(f"  [WARN] Count mismatch: vectors={index.ntotal}, chunks={len(chunks)}")
        
        return index, chunks
    except Exception as e:
        print(f"  [FAIL] Error loading vectorstore: {e}")
        return None, None

def test_rag_pipeline(index, chunks, llm_model="llama3.2:3b"):
    print_header("4. Testing End-to-End RAG Query")
    import ollama
    import numpy as np

    test_query = "What is Polymorphism in Java?"
    print(f"  [INFO] Query: '{test_query}'")

    # Step A: Embed query
    t0 = time.time()
    try:
        embed_res = ollama.embed(model="nomic-embed-text", input=test_query)
        q_vec = np.array([embed_res["embeddings"][0]], dtype="float32")
        t_embed = time.time() - t0
        print(f"  [PASS] Query embedded into {q_vec.shape[1]}-dim vector in {t_embed:.2f}s.")
        assert q_vec.shape[1] == index.d, f"Dim mismatch {q_vec.shape[1]} vs {index.d}"
    except Exception as e:
        print(f"  [FAIL] Embedding failed: {e}")
        return False

    # Step B: Search FAISS
    t0 = time.time()
    distances, indices = index.search(q_vec, 3)
    t_search = time.time() - t0
    retrieved = [chunks[i] for i in indices[0] if 0 <= i < len(chunks)]
    print(f"  [PASS] Retrieved {len(retrieved)} chunk(s) in {t_search:.4f}s.")

    # Step C: Prompt LLM
    print(f"  [INFO] Generating LLM response with {llm_model}...")
    t0 = time.time()
    prompt = f"Context:\n{retrieved[0][:300]}\n\nQuestion: {test_query}\nAnswer briefly:"
    try:
        res = ollama.chat(
            model=llm_model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.2, "num_predict": 100}
        )
        t_llm = time.time() - t0
        answer_preview = res["message"]["content"].strip().replace("\n", " ")[:120]
        print(f"  [PASS] LLM generated response in {t_llm:.2f}s.")
        print(f"  [OUTPUT] \"{answer_preview}...\"")
        return True
    except Exception as e:
        print(f"  [FAIL] LLM chat failed: {e}")
        return False

def main():
    print("*" * 60)
    print("  AI Placement Preparation Assistant - System Diagnostics")
    print("*" * 60)
    
    ok_imports = test_imports()
    ok_ollama, llm_model = test_ollama()
    index, chunks = test_data_and_vectorstore()
    
    if index is not None and chunks is not None and ok_ollama:
        ok_rag = test_rag_pipeline(index, chunks, llm_model)
    else:
        ok_rag = False

    print_header("Verification Summary")
    if ok_imports and ok_ollama and (index is not None) and ok_rag:
        print("  🎉 ALL CHECKS PASSED! The project is healthy and ready to run.")
        print("  To launch the Web UI:   streamlit run app.py")
        print("  To launch CLI Chatbot:  python chatbot.py")
    else:
        print("  ⚠️ Some checks failed. Please check the logs above.")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()