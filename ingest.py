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
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz
        import faiss
        import ollama
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError:
        import subprocess
        print(f"[*] Re-executing ingest.py inside virtual environment: {VENV_PYTHON}")
        sys.exit(subprocess.call([str(VENV_PYTHON), str(Path(__file__).resolve())] + sys.argv[1:]))

try:
    import pymupdf as fitz
except ImportError:
    import fitz
import faiss
import pickle
import ollama
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ---------------------------------
# Configuration
# ---------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_FOLDER = BASE_DIR / "data"
VECTORSTORE = BASE_DIR / "vectorstore"
EMBED_MODEL = "nomic-embed-text"
BATCH_SIZE = 32

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

def check_ollama():
    """Verify Ollama is reachable and the embedding model is available."""
    try:
        response = ollama.list()
        models = [m.model for m in response.models] if hasattr(response, 'models') else []
        if not any(EMBED_MODEL in m for m in models):
            print(f"[!] Warning: Embedding model '{EMBED_MODEL}' was not detected in Ollama.")
            print(f"Run: ollama pull {EMBED_MODEL}")
    except Exception as e:
        print(f"[!] Warning: Could not connect to Ollama ({e}). Ensure Ollama is running.")

def main():
    print("=" * 55)
    print("Starting Document Ingestion & Vectorstore Creation")
    print("=" * 55)
    
    check_ollama()

    if not DATA_FOLDER.exists():
        print(f"[!] Data folder not found at: {DATA_FOLDER}")
        print("Creating data folder. Please put your PDF files inside and run ingest.py again.")
        DATA_FOLDER.mkdir(parents=True, exist_ok=True)
        return

    # ---------------------------------
    # Read PDFs and Create Chunks
    # ---------------------------------
    all_chunks = []
    pdf_files = [f for f in os.listdir(DATA_FOLDER) if f.lower().endswith(".pdf")]

    if not pdf_files:
        print(f"[!] No PDF files found in {DATA_FOLDER}.")
        print("Please place .pdf files in the data directory and re-run ingest.py.")
        return

    for file in sorted(pdf_files):
        pdf_path = DATA_FOLDER / file
        print(f"\n[+] Reading: {file}")

        try:
            pdf = fitz.open(str(pdf_path))
            text = ""
            for page in pdf:
                page_text = page.get_text()
                if page_text:
                    text += page_text + "\n"

            raw_chunks = splitter.split_text(text)
            clean_chunks = [c.strip() for c in raw_chunks if c.strip()]
            print(f"    Pages: {len(pdf)} | Chunks: {len(clean_chunks)}")
            all_chunks.extend(clean_chunks)
        except Exception as e:
            print(f"    [!] Error reading {file}: {e}")

    print(f"\nTotal clean chunks from all PDFs: {len(all_chunks)}")
    if not all_chunks:
        print("[!] No text chunks were extracted from PDFs. Aborting vectorstore generation.")
        return

    # ---------------------------------
    # Create Embeddings in Batches
    # ---------------------------------
    print(f"\nCreating Embeddings with '{EMBED_MODEL}' (batch size: {BATCH_SIZE})...")
    embeddings = []
    saved_chunks = []

    for i in range(0, len(all_chunks), BATCH_SIZE):
        batch = all_chunks[i:i + BATCH_SIZE]
        try:
            response = ollama.embed(
                model=EMBED_MODEL,
                input=batch
            )
            embeddings.extend(response["embeddings"])
            saved_chunks.extend(batch)
        except Exception as e:
            print(f"[!] Error embedding batch starting at index {i}: {e}")
            # Fallback to one-by-one for this batch
            for single_chunk in batch:
                try:
                    res = ollama.embed(model=EMBED_MODEL, input=single_chunk)
                    embeddings.append(res["embeddings"][0])
                    saved_chunks.append(single_chunk)
                except Exception as inner_e:
                    print(f"    [!] Skipping failed chunk: {inner_e}")

        processed = min(i + BATCH_SIZE, len(all_chunks))
        print(f"Processed {processed}/{len(all_chunks)} chunks ({(processed/len(all_chunks)*100):.1f}%)")

    embeddings = np.array(embeddings, dtype="float32")
    if len(embeddings) == 0:
        print("[!] Failed to generate any embeddings. Aborting.")
        return

    # ---------------------------------
    # Create FAISS Index
    # ---------------------------------
    dimension = embeddings.shape[1]
    print(f"\nInitializing FAISS Index (Dimension: {dimension})...")
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    # ---------------------------------
    # Save Vector Database
    # ---------------------------------
    VECTORSTORE.mkdir(parents=True, exist_ok=True)

    index_file = VECTORSTORE / "faiss_index.bin"
    chunks_file = VECTORSTORE / "chunks.pkl"

    faiss.write_index(index, str(index_file))

    with open(chunks_file, "wb") as f:
        pickle.dump(saved_chunks, f)

    print("\n" + "=" * 55)
    print("[OK] FAISS Database Created Successfully!")
    print(f"Total Stored Vectors : {index.ntotal}")
    print(f"Vector Dimension     : {dimension}")
    print(f"Saved Index File     : {index_file}")
    print(f"Saved Chunks File    : {chunks_file}")
    print("=" * 55)

if __name__ == "__main__":
    main()