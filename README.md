# 🎓 AI Placement Preparation Assistant (RAG)

An intelligent, retrieval-augmented question-answering assistant designed to help students prepare for technical placement interviews in **Java** and **Python**.

Powered by local LLMs via **Ollama (`llama3.2:3b`)**, dense retrieval via **FAISS**, vector embeddings via **`nomic-embed-text`**, and an interactive web UI built with **Streamlit**.

---

## 🌟 Key Features

- **Document Grounding (RAG)**: Retrieves relevant context from curated placement notes and textbooks (Java & Python PDFs) before answering.
- **Glassmorphic UI & Typography**: Custom theme styled with Google Fonts (`Outfit`, `Plus Jakarta Sans`, `JetBrains Mono`), animated gradient hero banner, and live telemetry pills.
- **Coach Personas**: Switch between *Comprehensive Interview*, *Rapid Revision Cheat Sheet*, and *Code & Dry-Run Specialist*.
- **Mock Interview Simulator**: Practice with company-tiered interview questions (Service-based, Product Startups, Top Tech/FAANG) with 1-click coaching answers.
- **Knowledge Base Explorer**: Search through all 522 indexed chunks by keyword and inspect vector coverage directly.
- **Fast Local Search**: Built on **FAISS FlatL2** vector search with 768-dimensional `nomic-embed-text` embeddings.
- **Real-Time Streaming**: Streamlit Web UI streams answers dynamically token-by-token.
- **Relevance & Source Scoring**: Displays calculated similarity percentages (`94% Match`) and automatic language source tags (`☕ Java Notes`, `🐍 Python Basics`).
- **Export Study Notes**: 1-click download of the complete interview session as formatted Markdown (`.md`).
- **Dual Interface**:
  - 🌐 **Web Interface**: Modern Streamlit application (`app.py`).
  - 💻 **Terminal CLI**: Fast, interactive terminal chatbot with streaming (`chatbot.py`).

---

## 🏗️ Project Architecture

```
placement rag/
│
├── app.py                 # Streamlit web application (UI & streaming RAG)
├── chatbot.py             # Interactive CLI chatbot
├── ingest.py              # Ingests PDFs from data/, generates embeddings, creates FAISS index
├── test.py                # Automated system verification and RAG diagnostics
├── test_import.py         # Import speed benchmark
├── requirements.txt       # Project dependencies
├── README.md              # Project documentation
│
├── data/                  # Source PDF documents
│   ├── JAVA PROGRAMMING Notes.pdf
│   └── PythonBasics.pdf
│
└── vectorstore/           # Generated vector database
    ├── faiss_index.bin    # 768-dim FAISS index
    └── chunks.pkl         # Serialized text chunks
```

---

## 🚀 Getting Started

### 1. Prerequisites
- **Python 3.10+** (Python 3.12 recommended)
- **Ollama**: Ensure [Ollama](https://ollama.com/) is installed and running.

Pull the required models:
```bash
ollama pull nomic-embed-text
ollama pull llama3.2:3b
```

### 2. Environment Setup
Activate your virtual environment (if not already activated):
```bash
# Windows
.\venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

### 3. Ingest Documents into Vectorstore
If you add new PDFs to `data/` or want to rebuild the index:
```bash
python ingest.py
```
This will parse the PDFs, split text into chunks, generate embeddings in batches, and save `vectorstore/faiss_index.bin` and `vectorstore/chunks.pkl`.

### 4. Run System Diagnostics
Verify that all components (Ollama, FAISS, Models, RAG pipeline) are working properly:
```bash
python test.py
```

---

## 💻 Usage

### Option A: 1-Click Launch (Windows)
Double-click `run.bat` or run:
```cmd
run.bat
```

### Option B: Run the Web App (Streamlit)
```bash
# With venv activated
streamlit run app.py

# Or directly via venv python
.\venv\Scripts\streamlit.exe run app.py
```
Open your browser at `http://localhost:8501`.

### Option C: Run the CLI Chatbot
```bash
python chatbot.py
```
Type your placement queries directly in the terminal (type `exit` or `quit` to stop).

---

## 🛠️ Resolved Bugs & Improvements

1. **Auto Virtual Environment Switching**: `app.py`, `test.py`, `chatbot.py`, `ingest.py`, and `test_import.py` now automatically detect if they are executed with global Python missing libraries, seamlessly re-executing inside `venv` rather than throwing `ModuleNotFoundError: No module named 'ollama'`.
2. **`latency` UnboundLocalError in `app.py`**: Fixed crash where `latency` was defined inside the streaming `try` block, causing `UnboundLocalError` when handling errors or displaying retrieved chunks.
3. **Robust Token Streaming**: Fixed `stream_ollama_response` to safely extract content from Pydantic `ChatResponse` objects, preventing `AttributeError: 'NoneType' object has no attribute 'get'`.
4. **Chat Model Filtering**: Filtered out embedding models (e.g. `nomic-embed-text`) from the LLM dropdown selector so users don't inadvertently attempt text generation on an embedding model.
5. **Dynamic LLM Model Selection in `test.py`**: Resolved hardcoded `"llama3.2:3b"` requirement in `test.py` and `chatbot.py` so systems with `llama3:latest` run diagnostics without errors.
6. **Ingest Chunk Alignment**: Synchronized `saved_chunks` with `embeddings` in `ingest.py` so that chunk indices and vector counts in FAISS never drift out of sync if an embedding batch fails.
7. **Embedding Dimension Mismatch**: Standardized embedding models across the board to `nomic-embed-text` (768 dims).
8. **Answer Truncation**: Replaced hardcoded short prediction tokens (`180`) with configurable max tokens (`1024`) and dynamic streaming.
9. **Windows Terminal Encoding**: Wrapped standard I/O with line-buffered UTF-8 handlers to prevent Windows `cp1252` encoding crashes and output buffering delays.
