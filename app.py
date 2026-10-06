import os
import sys
import time
import pickle
import random
from pathlib import Path

# Safe dependency check and auto-environment switching
BASE_DIR = Path(__file__).resolve().parent
VENV_DIR = BASE_DIR / "venv"
VENV_PYTHON = VENV_DIR / "Scripts" / "python.exe"
VENV_STREAMLIT = VENV_DIR / "Scripts" / "streamlit.exe"

try:
    import numpy as np
    import faiss
    import ollama
    import streamlit as st
except ImportError as err:
    try:
        from streamlit.runtime import exists as st_runtime_exists
        if st_runtime_exists():
            import streamlit as st
            st.error(
                f"### ⚠️ Missing Dependency: {err}\n\n"
                "Streamlit was started using system Python where project dependencies are not installed.\n\n"
                "**To run correctly, please use:**\n"
                "- Double-click `run.bat` (Recommended)\n"
                "- Or run: `.\\venv\\Scripts\\streamlit.exe run app.py`"
            )
            st.stop()
    except Exception:
        pass

    if VENV_STREAMLIT.exists():
        import subprocess
        print(f"\n[*] Missing dependency ({err}). Launching with project virtual environment: {VENV_STREAMLIT}")
        sys.exit(subprocess.call([str(VENV_STREAMLIT), "run", str(Path(__file__).resolve())]))
    else:
        print(f"\n[!] Missing dependency: {err}")
        print("[!] Please activate the project virtual environment or run: pip install -r requirements.txt")
        sys.exit(1)

# If run directly as `python app.py`, auto-start via streamlit
try:
    from streamlit.runtime import exists as st_runtime_exists
    if not st_runtime_exists():
        import subprocess
        streamlit_bin = VENV_STREAMLIT if VENV_STREAMLIT.exists() else "streamlit"
        print(f"[*] Launching Streamlit web app via: {streamlit_bin} run app.py")
        sys.exit(subprocess.call([str(streamlit_bin), "run", str(Path(__file__).resolve())]))
except Exception:
    pass

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI Placement Coach • Java & Python RAG",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# PATHS & CONSTANTS
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
INDEX_PATH = VECTORSTORE_DIR / "faiss_index.bin"
CHUNKS_PATH = VECTORSTORE_DIR / "chunks.pkl"
DATA_DIR = BASE_DIR / "data"

DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_LLM_MODEL = "llama3.2:3b"

def render_html(html_str: str):
    """Safely render HTML/CSS directly without Markdown parser code-block conversions."""
    if hasattr(st, "html"):
        st.html(html_str)
    else:
        st.markdown(html_str, unsafe_allow_html=True)

# ---------------------------------------------------------
# MODERN DESIGN SYSTEM & CUSTOM CSS (Glassmorphism & Typography)
# ---------------------------------------------------------
render_html(
    """
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Outfit:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">

    <style>
    /* Global Typography */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    h1, h2, h3, h4, .outfit-font {
        font-family: 'Outfit', sans-serif !important;
        letter-spacing: -0.02em;
    }

    code, pre, .mono-font {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* Container Spacing */
    .block-container {
        padding-top: 1.6rem !important;
        padding-bottom: 3rem !important;
        max-width: 1240px;
    }

    /* Hero Banner with Modern Gradient & Glass Effect */
    .hero-container {
        position: relative;
        background: linear-gradient(135deg, rgba(24, 24, 47, 0.95) 0%, rgba(45, 27, 105, 0.92) 45%, rgba(13, 94, 117, 0.88) 100%);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 20px;
        padding: 2rem 2.2rem;
        margin-bottom: 1.6rem;
        box-shadow: 0 16px 40px -12px rgba(99, 102, 241, 0.3);
        overflow: hidden;
    }

    .hero-container::before {
        content: "";
        position: absolute;
        top: -60px;
        right: -60px;
        width: 220px;
        height: 220px;
        background: radial-gradient(circle, rgba(139, 92, 246, 0.4) 0%, rgba(255, 255, 255, 0) 70%);
        border-radius: 50%;
        pointer-events: none;
    }

    .hero-title {
        color: #ffffff !important;
        font-size: 2.2rem;
        font-weight: 800;
        margin: 0 0 0.4rem 0;
        display: flex;
        align-items: center;
        gap: 0.6rem;
    }

    .hero-subtitle {
        color: #e2e8f0;
        font-size: 1.05rem;
        font-weight: 400;
        margin: 0 0 1.2rem 0;
        line-height: 1.5;
        max-width: 780px;
    }

    /* Telemetry & Status Badges Bar */
    .telemetry-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 0.6rem;
        margin-top: 0.6rem;
    }

    .telemetry-chip {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        background: rgba(15, 23, 42, 0.65);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 0.35rem 0.8rem;
        border-radius: 9999px;
        font-size: 0.82rem;
        font-weight: 500;
        color: #cbd5e1;
    }

    .pulse-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #10b981;
        box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7);
        animation: pulseAnimation 2s infinite;
    }

    .pulse-dot.warning {
        background-color: #f59e0b;
        box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.7);
    }

    @keyframes pulseAnimation {
        0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }
        70% { transform: scale(1); box-shadow: 0 0 0 6px rgba(16, 185, 129, 0); }
        100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
    }

    /* Metrics Summary Cards */
    .metric-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
        gap: 0.9rem;
        margin-bottom: 1.5rem;
    }

    .metric-card {
        background: rgba(30, 41, 59, 0.5);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 1rem 1.1rem;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }

    .metric-card:hover {
        transform: translateY(-2px);
        border-color: rgba(139, 92, 246, 0.4);
    }

    .metric-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-bottom: 0.3rem;
    }

    .metric-value {
        font-family: 'Outfit', sans-serif;
        font-size: 1.5rem;
        font-weight: 700;
        color: #f8fafc;
    }

    .metric-subtext {
        font-size: 0.75rem;
        color: #64748b;
        margin-top: 0.2rem;
    }

    /* Source Document Pill */
    .doc-pill {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        background: rgba(99, 102, 241, 0.12);
        color: #a5b4fc;
        border: 1px solid rgba(99, 102, 241, 0.25);
        padding: 0.25rem 0.65rem;
        border-radius: 8px;
        font-size: 0.76rem;
        font-weight: 500;
        margin-right: 0.35rem;
        margin-bottom: 0.35rem;
    }

    /* Retrieved Chunk Card */
    .chunk-card {
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.8rem;
    }

    .chunk-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.5rem;
    }

    .match-badge {
        font-size: 0.74rem;
        font-weight: 700;
        padding: 0.18rem 0.55rem;
        border-radius: 9999px;
        background: rgba(16, 185, 129, 0.18);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }

    .topic-badge-java {
        font-size: 0.72rem;
        font-weight: 600;
        padding: 0.15rem 0.5rem;
        border-radius: 6px;
        background: rgba(239, 68, 68, 0.15);
        color: #fca5a5;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }

    .topic-badge-python {
        font-size: 0.72rem;
        font-weight: 600;
        padding: 0.15rem 0.5rem;
        border-radius: 6px;
        background: rgba(59, 130, 246, 0.15);
        color: #93c5fd;
        border: 1px solid rgba(59, 130, 246, 0.3);
    }

    /* Tip Box */
    .coach-tip {
        background: linear-gradient(135deg, rgba(79, 70, 229, 0.1) 0%, rgba(147, 51, 234, 0.05) 100%);
        border-left: 4px solid #6366f1;
        border-radius: 0 10px 10px 0;
        padding: 0.8rem 1rem;
        margin: 0.8rem 0;
        font-size: 0.88rem;
        color: #cbd5e1;
    }

    /* Streamlit Tab Customization */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(15, 23, 42, 0.4);
        padding: 6px;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.06);
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 18px;
        font-weight: 600;
        font-size: 0.92rem;
    }

    /* Expander styling */
    .streamlit-expanderHeader {
        background-color: rgba(30, 41, 59, 0.3) !important;
        border-radius: 10px !important;
    }
    </style>
    """
)

# ---------------------------------------------------------
# DATABASE & RESOURCE CACHING
# ---------------------------------------------------------
@st.cache_resource
def load_database():
    """Load FAISS index and chunk texts safely into memory."""
    if not INDEX_PATH.exists() or not CHUNKS_PATH.exists():
        return None, None
    try:
        index = faiss.read_index(str(INDEX_PATH))
        with open(CHUNKS_PATH, "rb") as f:
            chunks = pickle.load(f)
        return index, chunks
    except Exception as e:
        st.error(f"Failed to load vector database: {e}")
        return None, None

def get_available_ollama_models():
    """Fetch installed Ollama chat models dynamically, filtering out embedding-only models."""
    try:
        res = ollama.list()
        all_models = [m.model for m in res.models] if hasattr(res, 'models') else []
        # Filter out embedding models so they don't get selected for text generation
        chat_models = [m for m in all_models if "embed" not in m.lower()]
        return chat_models if chat_models else all_models
    except Exception:
        return []

def stream_ollama_response(model_name: str, prompt: str, temperature: float, num_predict: int):
    """Generator for streaming Ollama responses with error resilience and type safety."""
    try:
        stream = ollama.chat(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
            options={
                "temperature": temperature,
                "num_predict": num_predict
            }
        )
        for chunk in stream:
            token = ""
            if hasattr(chunk, "message") and chunk.message:
                token = getattr(chunk.message, "content", "") or ""
            elif isinstance(chunk, dict) and chunk.get("message"):
                msg_val = chunk["message"]
                token = msg_val.get("content", "") if isinstance(msg_val, dict) else (getattr(msg_val, "content", "") or "")
            if token:
                yield token
    except Exception as e:
        yield f"\n\n⚠️ **Error generating response from Ollama:** {e}\n\nPlease verify that Ollama is running (`ollama serve`)."

def compute_similarity_percentage(l2_distance: float) -> int:
    """Convert FAISS FlatL2 distance into a clean 0-100% relevance score."""
    # Nomic-embed-text vectors typically yield L2 distances between 0.3 and 1.5
    score = max(5, min(99, int(100 * (1.0 - (l2_distance / 2.2)))))
    return score

def detect_chunk_source(chunk_text: str) -> str:
    """Heuristic to detect whether a chunk belongs to Java or Python."""
    lower = chunk_text.lower()
    java_signals = ["public class", "system.out", "jvm", "jre", "jdk", "inheritance in java", "void main", "throws exception"]
    python_signals = ["def ", "elif ", "tuple", "dict", "python", "list comprehension", "__init__", "import math"]
    
    java_count = sum(1 for s in java_signals if s in lower)
    python_count = sum(1 for s in python_signals if s in lower)
    
    if java_count > python_count:
        return "☕ Java Notes"
    elif python_count > java_count:
        return "🐍 Python Basics"
    return "📘 Placement Notes"

# ---------------------------------------------------------
# LOAD CORE RESOURCES
# ---------------------------------------------------------
index, chunks = load_database()
ollama_models = get_available_ollama_models()

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "query_count" not in st.session_state:
    st.session_state.query_count = 0
if "last_latency" not in st.session_state:
    st.session_state.last_latency = None
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

# ---------------------------------------------------------
# SIDEBAR CONTROLS & TELEMETRY
# ---------------------------------------------------------
with st.sidebar:
    render_html(
        """
        <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 0.2rem;">
            <span style="font-size: 1.8rem;">🎓</span>
            <div>
                <h3 style="margin: 0; font-size: 1.25rem; font-weight: 700;">AI Placement Coach</h3>
                <p style="margin: 0; font-size: 0.78rem; color: #94a3b8;">Technical Interview RAG Engine</p>
            </div>
        </div>
        """
    )
    st.markdown("---")

    # Interview Persona / Response Style
    st.subheader("🎯 Coach Mode")
    persona_choice = st.radio(
        "Interview Response Style",
        options=[
            "Comprehensive Interview",
            "Rapid Revision Cheat Sheet",
            "Code & Dry-Run Specialist"
        ],
        index=0,
        help="Customizes the assistant's prompt tone and depth of explanation."
    )

    persona_instructions = {
        "Comprehensive Interview": (
            "Provide an in-depth, interview-ready answer. Include exact definitions, why interviewers ask this, "
            "core architecture/theory, clean code snippets, and common follow-up interview questions."
        ),
        "Rapid Revision Cheat Sheet": (
            "Provide a high-yield, quick-revision cheat sheet. Use bullet points, bold key technical terms, "
            "time & space complexities, syntax comparison tables, and top 3 common interview pitfalls to avoid."
        ),
        "Code & Dry-Run Specialist": (
            "Focus primarily on robust, production-grade code examples. Provide a step-by-step dry run table "
            "tracing variables line-by-line, along with memory allocation (Heap vs Stack or Python object references)."
        )
    }

    st.markdown("---")
    st.subheader("⚙️ Model & Search Controls")

    # LLM Model Selector
    if ollama_models:
        default_idx = 0
        for i, m in enumerate(ollama_models):
            if DEFAULT_LLM_MODEL in m:
                default_idx = i
                break
        selected_model = st.selectbox("LLM Model", options=ollama_models, index=default_idx)
    else:
        selected_model = st.text_input("LLM Model", value=DEFAULT_LLM_MODEL)

    top_k = st.slider(
        "Top Document Chunks (k)",
        min_value=1,
        max_value=8,
        value=3,
        help="Number of most similar text chunks retrieved from FAISS."
    )

    with st.expander("🎛️ Advanced Hyperparameters"):
        temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.05)
        max_tokens = st.slider("Max Prediction Tokens", min_value=256, max_value=2048, value=1024, step=128)

    st.markdown("---")
    st.subheader("💡 High-Frequency Questions")

    topic_tabs = st.tabs(["☕ Java", "🐍 Python", "🧠 OOPs"])
    
    with topic_tabs[0]:
        java_q = [
            "What is Java and explain its key features?",
            "What is Polymorphism in Java with examples?",
            "Difference between Method Overloading and Overriding?",
            "Explain Java Exception Hierarchy (Checked vs Unchecked)"
        ]
        for q in java_q:
            if st.button(f"👉 {q}", key=f"btn_{q}", use_container_width=True):
                st.session_state.pending_question = q

    with topic_tabs[1]:
        python_q = [
            "Difference between List and Tuple in Python?",
            "Explain Python Functions and Arguments types",
            "What are Python Dictionaries and their common methods?",
            "How does memory management work in Python?"
        ]
        for q in python_q:
            if st.button(f"👉 {q}", key=f"btn_{q}", use_container_width=True):
                st.session_state.pending_question = q

    with topic_tabs[2]:
        oops_q = [
            "Explain the 4 Pillars of OOP with real-world examples",
            "What is Abstraction vs Encapsulation?",
            "Why is Multiple Inheritance not supported in Java?"
        ]
        for q in oops_q:
            if st.button(f"👉 {q}", key=f"btn_{q}", use_container_width=True):
                st.session_state.pending_question = q

    st.markdown("---")
    col_clear, col_export = st.columns(2)
    with col_clear:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.query_count = 0
            st.session_state.last_latency = None
            st.rerun()

    with col_export:
        if st.session_state.messages:
            # Prepare markdown export
            export_text = "# 🎓 AI Placement Preparation Notes\n\n"
            export_text += f"*Generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}*\n\n---\n\n"
            for msg in st.session_state.messages:
                role = "### 🧑‍💻 Candidate" if msg["role"] == "user" else "### 🤖 AI Placement Coach"
                export_text += f"{role}\n\n{msg['content']}\n\n"
                if msg.get("chunks"):
                    export_text += f"<details><summary>Retrieved Notes Chunks ({len(msg['chunks'])})</summary>\n\n"
                    for idx, ch in enumerate(msg["chunks"], 1):
                        export_text += f"**Chunk {idx}:**\n```\n{ch}\n```\n\n"
                    export_text += "</details>\n\n"
                export_text += "---\n\n"
            st.download_button(
                "📥 Export",
                data=export_text,
                file_name="placement_interview_notes.md",
                mime="text/markdown",
                use_container_width=True
            )

# ---------------------------------------------------------
# HERO BANNER
# ---------------------------------------------------------
has_models = len(ollama_models) > 0
has_vectorstore = (index is not None and chunks is not None)

render_html(
    f"""
    <div class="hero-container">
        <div class="hero-title">
            <span>🎓</span> AI Placement Preparation Assistant
        </div>
        <div class="hero-subtitle">
            Curated retrieval-augmented technical mentor for campus & off-campus hiring. Grounded in university & industry notes for <b>Java</b> and <b>Python</b>.
        </div>
        <div class="telemetry-bar">
            <div class="telemetry-chip">
                <span class="pulse-dot {'warning' if not has_models else ''}"></span>
                <span>Ollama: <b>{'Active (' + selected_model + ')' if has_models else 'Offline'}</b></span>
            </div>
            <div class="telemetry-chip">
                <span class="pulse-dot {'warning' if not has_vectorstore else ''}"></span>
                <span>FAISS Vectorstore: <b>{'Connected (' + str(len(chunks) if chunks else 0) + ' Chunks)' if has_vectorstore else 'Missing'}</b></span>
            </div>
            <div class="telemetry-chip">
                <span>⚡ Mode: <b>{persona_choice}</b></span>
            </div>
            <div class="telemetry-chip">
                <span>🔍 Top-k: <b>{top_k}</b></span>
            </div>
        </div>
    </div>
    """
)

# ---------------------------------------------------------
# LIVE METRICS BAR
# ---------------------------------------------------------
m1, m2, m3, m4 = st.columns(4)
with m1:
    render_html(
        f"""
        <div class="metric-card">
            <div class="metric-label">Indexed Documents</div>
            <div class="metric-value">2 PDFs</div>
            <div class="metric-subtext">Java Notes & Python Basics</div>
        </div>
        """
    )
with m2:
    render_html(
        f"""
        <div class="metric-card">
            <div class="metric-label">Total Knowledge Chunks</div>
            <div class="metric-value">{len(chunks) if chunks else 0}</div>
            <div class="metric-subtext">768-dim Dense Vectors</div>
        </div>
        """
    )
with m3:
    render_html(
        f"""
        <div class="metric-card">
            <div class="metric-label">Questions Solved</div>
            <div class="metric-value">{st.session_state.query_count}</div>
            <div class="metric-subtext">In current study session</div>
        </div>
        """
    )
with m4:
    latency_display = f"{st.session_state.last_latency:.2f}s" if st.session_state.last_latency else "Ready"
    render_html(
        f"""
        <div class="metric-card">
            <div class="metric-label">Last Query Latency</div>
            <div class="metric-value">{latency_display}</div>
            <div class="metric-subtext">Embed + Search + Generation</div>
        </div>
        """
    )

# ---------------------------------------------------------
# GUARD CLAUSE: VECTORSTORE AVAILABILITY
# ---------------------------------------------------------
if not has_vectorstore:
    st.error(
        """
        ### ⚠️ Vector Database Not Found!
        The FAISS index (`faiss_index.bin`) or serialized chunks (`chunks.pkl`) are missing.
        
        **How to solve:**
        1. Ensure your PDF files exist inside the `data/` folder.
        2. Run document ingestion from your terminal:
           ```bash
           python ingest.py
           ```
        3. Once ingestion finishes, refresh this browser tab.
        """
    )
    st.stop()

# ---------------------------------------------------------
# MAIN INTERACTION TABS
# ---------------------------------------------------------
main_tab1, main_tab2, main_tab3 = st.tabs([
    "💬 Interactive Placement Coach",
    "🎯 Mock Interview Simulator",
    "📚 Document & Knowledge Explorer"
])

# =========================================================
# TAB 1: INTERACTIVE PLACEMENT COACH (CHAT)
# =========================================================
with main_tab1:
    # Render previous conversation
    if not st.session_state.messages:
        render_html(
            """
            <div class="coach-tip">
                👋 <b>Welcome to your Technical Placement Preparation Session!</b><br>
                Ask any question about Java syntax, Object-Oriented Programming, Python structures, recursion, or interview theory.
                You can select sample questions from the sidebar or click a quick prompt below to start.
            </div>
            """
        )

        # Quick clickable chips right on the main chat screen
        st.markdown("**🚀 Quick Start Prompts:**")
        qc1, qc2, qc3 = st.columns(3)
        with qc1:
            if st.button("☕ What is Polymorphism in Java?", use_container_width=True):
                st.session_state.pending_question = "What is Polymorphism in Java with examples?"
                st.rerun()
        with qc2:
            if st.button("🐍 List vs Tuple in Python?", use_container_width=True):
                st.session_state.pending_question = "What is the difference between List and Tuple in Python?"
                st.rerun()
        with qc3:
            if st.button("🧠 Explain 4 OOP Pillars", use_container_width=True):
                st.session_state.pending_question = "Explain the 4 Pillars of OOP with real-world examples"
                st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🤖"):
            st.markdown(msg["content"])
            if msg.get("chunks"):
                with st.expander(f"📄 Grounded Context: {len(msg['chunks'])} Retrieved Document Chunks"):
                    for i, ch_data in enumerate(msg["chunks"], start=1):
                        ch_text = ch_data.get("text", ch_data) if isinstance(ch_data, dict) else ch_data
                        match_pct = ch_data.get("match", None) if isinstance(ch_data, dict) else None
                        source_tag = detect_chunk_source(ch_text)
                        
                        header_html = f"""
                        <div class="chunk-header">
                            <div>
                                <span class="{'topic-badge-java' if 'Java' in source_tag else 'topic-badge-python'}">{source_tag}</span>
                                <b style="margin-left: 8px; font-size: 0.84rem;">Chunk #{i}</b>
                            </div>
                            {f'<span class="match-badge">🎯 {match_pct}% Relevance</span>' if match_pct else ''}
                        </div>
                        """
                        render_html(header_html)
                        st.code(ch_text, language="text")

    # Chat input box
    chat_input = st.chat_input("Ask your placement interview question (e.g., 'Explain JVM memory model', 'What is GIL in Python?')...")

    # Check for pending questions triggered from sidebar or chips
    active_query = None
    if st.session_state.pending_question:
        active_query = st.session_state.pending_question
        st.session_state.pending_question = None
    elif chat_input:
        active_query = chat_input

    if active_query:
        # Record user message
        st.session_state.messages.append({"role": "user", "content": active_query})
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(active_query)

        # Assistant response generation
        with st.chat_message("assistant", avatar="🤖"):
            t_start = time.time()
            retrieved_chunk_records = []
            context_text = ""

            with st.spinner("🔎 Searching placement textbooks & creating contextual embeddings..."):
                try:
                    # 1. Embed Query
                    embed_res = ollama.embed(
                        model=DEFAULT_EMBED_MODEL,
                        input=active_query
                    )
                    query_vec = np.array([embed_res["embeddings"][0]], dtype="float32")

                    if query_vec.shape[1] != index.d:
                        st.error(f"Dimension mismatch: embedding has {query_vec.shape[1]} dims, index expects {index.d}.")
                        st.stop()

                    # 2. FAISS Vector Search
                    distances, indices = index.search(query_vec, top_k)

                    for dist, idx in zip(distances[0], indices[0]):
                        if 0 <= idx < len(chunks):
                            chunk_text = chunks[idx]
                            pct = compute_similarity_percentage(float(dist))
                            retrieved_chunk_records.append({
                                "text": chunk_text,
                                "match": pct,
                                "distance": float(dist)
                            })

                    context_text = "\n\n---\n\n".join([r["text"] for r in retrieved_chunk_records])

                except Exception as e:
                    st.error(f"Retrieval Error: {e}")
                    st.stop()

            # 3. Construct System-Prompt with Selected Persona
            system_instructions = persona_instructions[persona_choice]
            prompt = f"""You are an expert AI Placement Preparation Coach specializing in technical hiring rounds for software engineering roles.

INSTRUCTION STYLE:
{system_instructions}

GUIDELINES:
1. Ground your response firmly in the provided context notes below.
2. Provide clean, well-formatted code snippets with comments.
3. Structure your response with clear markdown headings, bold terms, and bullet points.
4. If the context does not contain sufficient details to answer, politely state:
   "⚠️ *Note: Not directly mentioned in the uploaded placement materials, but here is the standard interview answer:*", and provide an accurate, high-quality answer.

RELEVANT CONTEXT FROM PLACEMENT NOTES:
{context_text}

STUDENT QUESTION:
{active_query}

INTERVIEW-READY ANSWER:"""

            # 4. Stream Ollama Response
            latency = 0.0
            full_reply = ""
            try:
                response_stream = stream_ollama_response(
                    model_name=selected_model,
                    prompt=prompt,
                    temperature=temperature,
                    num_predict=max_tokens
                )
                streamed = st.write_stream(response_stream)
                full_reply = str(streamed) if streamed else ""
                latency = max(0.01, time.time() - t_start)
                st.session_state.last_latency = latency
                st.session_state.query_count += 1

            except Exception as e:
                latency = max(0.01, time.time() - t_start)
                full_reply = f"Error communicating with Ollama: {e}"
                st.error(full_reply)

            # 5. Display Grounded Chunks Accordion
            if retrieved_chunk_records:
                with st.expander(f"📄 Grounded Context: {len(retrieved_chunk_records)} Retrieved Document Chunks (Processed in {latency:.2f}s)"):
                    for i, ch_obj in enumerate(retrieved_chunk_records, start=1):
                        source_tag = detect_chunk_source(ch_obj["text"])
                        render_html(
                            f"""
                            <div class="chunk-header">
                                <div>
                                    <span class="{'topic-badge-java' if 'Java' in source_tag else 'topic-badge-python'}">{source_tag}</span>
                                    <b style="margin-left: 8px; font-size: 0.85rem;">Source Chunk #{i}</b>
                                </div>
                                <span class="match-badge">🎯 {ch_obj['match']}% Match</span>
                            </div>
                            """
                        )
                        st.code(ch_obj["text"], language="text")

            # 6. Save message to session state
            st.session_state.messages.append({
                "role": "assistant",
                "content": full_reply,
                "chunks": retrieved_chunk_records
            })

# =========================================================
# TAB 2: MOCK INTERVIEW SIMULATOR
# =========================================================
with main_tab2:
    st.markdown("### 🎯 Technical Mock Interview Simulator")
    st.write("Test your placement readiness by attempting questions curated from your technical syllabus.")

    col_sim1, col_sim2 = st.columns([1, 1])
    
    with col_sim1:
        interview_topic = st.selectbox(
            "Select Subject / Domain",
            ["Java Core & OOPs", "Python Basics & Data Structures", "Combined Technical Round"]
        )
        interview_level = st.select_slider(
            "Target Company Difficulty Tier",
            options=["Service-Based (TCS/Infosys)", "Product Startup", "Top Tech / FAANG"],
            value="Product Startup"
        )

        mock_questions_bank = {
            "Java Core & OOPs": [
                "What is the difference between JDK, JRE, and JVM?",
                "Can we overload the main() method in Java? Explain with code.",
                "Why is String immutable in Java and where are String literals stored in memory?",
                "What is the difference between Comparable and Comparator in Java?",
                "Explain the life cycle of a Thread in Java."
            ],
            "Python Basics & Data Structures": [
                "How are arguments passed in Python (Pass-by-value or Pass-by-reference)?",
                "What is the difference between deepcopy and shallow copy in Python?",
                "Explain how Python's list comprehension works under the hood.",
                "What are Python Generators and yield keyword? Why are they memory efficient?",
                "How does Python's Garbage Collection (Reference Counting & Cyclic GC) work?"
            ],
            "Combined Technical Round": [
                "Compare Java and Python in terms of memory management and speed.",
                "How would you implement a Thread-safe Singleton in Java vs Python?",
                "What are the SOLID principles? Explain Single Responsibility Principle with a code example."
            ]
        }

        if st.button("🎲 Generate Mock Interview Question", type="primary", use_container_width=True):
            bank = mock_questions_bank.get(interview_topic, mock_questions_bank["Java Core & OOPs"])
            chosen_q = random.choice(bank)
            st.session_state.active_mock_q = chosen_q

    with col_sim2:
        if "active_mock_q" in st.session_state and st.session_state.active_mock_q:
            render_html(
                f"""
                <div style="background: rgba(99, 102, 241, 0.12); border: 1px solid rgba(99, 102, 241, 0.3); border-radius: 14px; padding: 1.2rem; margin-top: 0.5rem;">
                    <div style="font-size: 0.76rem; font-weight: 700; color: #a5b4fc; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.4rem;">
                        Mock Interview Prompt ({interview_level})
                    </div>
                    <div style="font-size: 1.15rem; font-weight: 700; color: #f8fafc; line-height: 1.4;">
                        "{st.session_state.active_mock_q}"
                    </div>
                </div>
                """
            )
            st.caption("💡 Recommended preparation time: 2 minutes to think, 3 minutes to structure your answer.")

            if st.button("🚀 Answer this in the Placement Coach Chat", type="secondary", use_container_width=True):
                st.session_state.pending_question = st.session_state.active_mock_q
                st.rerun()
        else:
            st.info("👈 Click **Generate Mock Interview Question** to receive a challenge tailored to your target company level.")

# =========================================================
# TAB 3: DOCUMENT & KNOWLEDGE EXPLORER
# =========================================================
with main_tab3:
    st.markdown("### 📚 Knowledge Base & Document Explorer")
    st.write("Browse and search raw indexed textbook notes to inspect what the RAG engine has learned.")

    col_srch, col_meta = st.columns([2, 1])

    with col_srch:
        search_keyword = st.text_input("🔍 Search Knowledge Base Chunks by Keyword", placeholder="e.g. polymorphism, constructor, tuple, loop...")
        
        if search_keyword:
            matches = []
            keyword_clean = search_keyword.strip().lower()
            for idx, c in enumerate(chunks):
                if keyword_clean in c.lower():
                    matches.append((idx, c))
            
            st.markdown(f"Found **{len(matches)}** matching chunks for `'{search_keyword}'`:")
            for idx, text in matches[:10]:
                tag = detect_chunk_source(text)
                with st.expander(f"{tag} • Chunk #{idx + 1}"):
                    st.text(text)
            if len(matches) > 10:
                st.caption(f"Showing first 10 of {len(matches)} matches.")
        else:
            st.info("Enter any keyword above to search through all 522 chunks indexed from your PDFs.")

    with col_meta:
        render_html(
            f"""
            <div style="background: rgba(30, 41, 59, 0.4); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 12px; padding: 1.2rem;">
                <h4 style="margin: 0 0 0.8rem 0; font-size: 1rem; color: #f1f5f9;">📁 Source Materials</h4>
                <div style="margin-bottom: 0.6rem;">
                    <div style="font-size: 0.85rem; font-weight: 600; color: #cbd5e1;">📄 JAVA PROGRAMMING Notes.pdf</div>
                    <div style="font-size: 0.75rem; color: #64748b;">Core Java, JVM, Classes, OOPs, Interfaces, Exceptions</div>
                </div>
                <div style="margin-bottom: 0.8rem;">
                    <div style="font-size: 0.85rem; font-weight: 600; color: #cbd5e1;">📄 PythonBasics.pdf</div>
                    <div style="font-size: 0.75rem; color: #64748b;">Python Syntax, Data Structures, Functions, Modules</div>
                </div>
                <hr style="border-color: rgba(255,255,255,0.06); margin: 0.8rem 0;">
                <div style="font-size: 0.8rem; color: #94a3b8;">
                    • <b>Embeddings:</b> {DEFAULT_EMBED_MODEL} (768 dims)<br>
                    • <b>Chunk Size:</b> 500 characters<br>
                    • <b>Chunk Overlap:</b> 50 characters<br>
                    • <b>Vector Index:</b> FAISS IndexFlatL2
                </div>
            </div>
            """
        )