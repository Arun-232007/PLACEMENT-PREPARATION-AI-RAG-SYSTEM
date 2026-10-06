import time
import sys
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
        print(f"[*] Re-executing test_import.py inside virtual environment: {VENV_PYTHON}")
        sys.exit(subprocess.call([str(VENV_PYTHON), str(Path(__file__).resolve())] + sys.argv[1:]))

print("Benchmarking core imports...")

start = time.time()
import faiss
print(f"FAISS: {time.time() - start:.3f}s")

start = time.time()
import ollama
print(f"Ollama: {time.time() - start:.3f}s")

start = time.time()
try:
    import pymupdf as fitz
except ImportError:
    import fitz
print(f"PyMuPDF: {time.time() - start:.3f}s")

start = time.time()
import numpy as np
print(f"NumPy: {time.time() - start:.3f}s")

start = time.time()
import streamlit as st
print(f"Streamlit: {time.time() - start:.3f}s")

print("All imports completed successfully!")