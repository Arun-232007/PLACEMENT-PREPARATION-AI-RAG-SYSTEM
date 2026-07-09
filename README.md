# 🎓 AI Placement Preparation Assistant (RAG)

An AI-powered Placement Preparation Assistant built using **Retrieval-Augmented Generation (RAG)**. The application allows users to ask questions from uploaded PDF documents (Java and Python notes) and generates accurate answers using **FAISS**, **Ollama**, and **Llama 3.2**.

---

## 🚀 Features

- 📄 Upload multiple PDF documents
- ✂️ Automatic text chunking
- 🔎 Semantic search using FAISS
- 🧠 Local embeddings using Ollama (nomic-embed-text)
- 🤖 Answer generation using Llama 3.2
- 💬 Chat-based user interface with Streamlit
- 📚 Displays retrieved source chunks
- 💻 Fully offline (No OpenAI API required)

---

## 🏗️ Project Architecture

```
                PDF Documents
                      │
                      ▼
             Text Extraction (PyMuPDF)
                      │
                      ▼
               Text Chunking
                      │
                      ▼
     Ollama Embedding Model
      (nomic-embed-text)
                      │
                      ▼
              FAISS Vector Database
                      │
          User Question
                      │
                      ▼
      Generate Question Embedding
                      │
                      ▼
           Similarity Search (FAISS)
                      │
                      ▼
         Retrieve Relevant Chunks
                      │
                      ▼
          Llama 3.2 (Ollama)
                      │
                      ▼
            Final AI Response
```

---

# 📂 Project Structure

```
placement-rag/
│
├── app.py
├── ingest.py
├── data/
│     ├── JAVA PROGRAMMING Notes.pdf
│     └── PythonBasics.pdf
│
├── vectorstore/
│     ├── faiss_index.bin
│     └── chunks.pkl
│
├── requirements.txt
├── README.md
└── venv/
```

---

# 🛠 Technologies Used

- Python
- Streamlit
- Ollama
- Llama 3.2
- nomic-embed-text
- FAISS
- PyMuPDF (fitz)
- NumPy
- LangChain Text Splitter

---

# ⚙️ Installation

## Clone Repository

```bash
git clone https://github.com/yourusername/placement-rag.git
cd placement-rag
```

---

## Create Virtual Environment

```bash
python -m venv venv
```

### Windows

```bash
venv\Scripts\activate
```

### Linux / Mac

```bash
source venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🤖 Install Ollama

Download and install Ollama:

https://ollama.com/download

---

## Pull Required Models

```bash
ollama pull llama3.2:3b
```

```bash
ollama pull nomic-embed-text
```

---

# 📥 Add PDF Files

Place all PDF documents inside

```
data/
```

Example

```
data/
    JAVA PROGRAMMING Notes.pdf
    PythonBasics.pdf
```

---

# 📚 Create Vector Database

Run

```bash
python ingest.py
```

This process:

- Reads all PDFs
- Splits documents into chunks
- Generates embeddings
- Creates FAISS vector database

Output

```
vectorstore/
    faiss_index.bin
    chunks.pkl
```

---

# ▶️ Run Application

```bash
streamlit run app.py
```

Open browser

```
http://localhost:8501
```

---

# 💬 Example Questions

- What is Java?
- Explain Inheritance.
- Explain Polymorphism.
- Difference between Java and Python.
- What are Python Functions?
- Explain Exception Handling.

---

# 🔄 Workflow

1. Read PDF documents
2. Extract text
3. Split into chunks
4. Generate embeddings
5. Store embeddings in FAISS
6. Accept user question
7. Generate query embedding
8. Retrieve similar chunks
9. Send context to Llama 3.2
10. Display final answer

---

# 📊 Tech Stack

| Component | Technology |
|------------|------------|
| Frontend | Streamlit |
| Backend | Python |
| Vector Database | FAISS |
| Embedding Model | nomic-embed-text |
| Large Language Model | Llama 3.2 |
| PDF Processing | PyMuPDF |
| Chunking | LangChain |

---

# 🎯 Applications

- Placement Preparation
- Interview Preparation
- Educational Chatbot
- Question Answering System
- Retrieval-Augmented Generation (RAG)
- Local AI Assistant

---

# 📈 Future Enhancements

- Support DOCX, TXT and PPT files
- Chat history database
- Voice input
- Speech output
- User authentication
- PDF upload from UI
- Multi-language support
- Advanced Retrieval
- Hybrid Search (BM25 + FAISS)

---

# 👨‍💻 Author

**Arun S R**

B.Tech Artificial Intelligence & Data Science

---

# ⭐ If you like this project

Please consider giving it a ⭐ on GitHub!
