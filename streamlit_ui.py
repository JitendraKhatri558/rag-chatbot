"""Optimized Streamlit RAG app
- Lazy-loads heavy models (LLM, embeddings, vision) only when user requests
- Uses FAISS by default (fast, local) and offers Pinecone as an option
- Provides explicit "Load RAG" and "Rebuild RAG" buttons so UI loads instantly
- Keeps document processing local and lightweight

Instructions:
- Replace your existing streamlit app with this file (or run alongside for testing)
- Ensure docs are under `docs/rag`
- Optional: set environment variable LLM_MODEL_PATH if using LlamaCpp
"""

import os
import time
import re
from pathlib import Path
from typing import List, Dict, Any

import streamlit as st
st.cache_resource.clear()
# Defer heavy imports into functions to avoid startup cost
from PIL import Image as PILImage
import pytesseract
import base64

def get_base64_image(image_path):
    """Convert local image to base64 string for embedding in CSS."""
    try:
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    except FileNotFoundError:
        st.warning(f"Background image not found at {image_path}")
        return ""


# --- Page & simple styling ---
st.set_page_config(page_title="🧠 RAG Chatbot ", layout="centered", page_icon="🧠")

page_bg_css = """
<style>
[data-testid="stAppViewContainer"] {
    background-color: purple;
}
</style>
"""
st.markdown(page_bg_css, unsafe_allow_html=True)

st.markdown('<h1 style="text-align:center;">🧠 RAG Chatbot — Fast Startup</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align:center;">UI loads instantly. Load heavy models only when you want them.</p>',
            unsafe_allow_html=True)

# --- Session state ---
if 'chain' not in st.session_state:
    st.session_state.chain = None
if 'vectorstore' not in st.session_state:
    st.session_state.vectorstore = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'vision_loaded' not in st.session_state:
    st.session_state.vision_loaded = False

# --- Document processing (kept lightweight) ---
from docx import Document as DocxDocument
import fitz  # PyMuPDF

VALID_KEYS = ["Title", "Company", "Price", "Warranty", "Voltage", "Power", "Weight", "Model", "Brand", "Capacity",
              "Name of machine", "Related machine", "Product name"]


def extract_text_from_pdf(pdf_path: str) -> List[str]:
    texts = []
    try:
        doc = fitz.open(pdf_path)
        for page_num in range(min(10, len(doc))):
            page = doc.load_page(page_num)
            text = page.get_text("text").strip()
            if len(text) < 50:
                pix = page.get_pixmap()
                img = PILImage.frombytes("RGB", [pix.width, pix.height], pix.samples)
                text = pytesseract.image_to_string(img)
            texts.append(text)
        doc.close()
    except Exception as e:
        st.warning(f"PDF error: {e}")
    return texts


def extract_products_from_docx(docx_path: str) -> List[Dict]:
    products = []
    try:
        doc = DocxDocument(docx_path)
        full_text = "\n".join([para.text.strip() for para in doc.paragraphs if para.text.strip()])

        metadata = {"source": os.path.basename(docx_path)}
        text = full_text

        # Use case-insensitive regex to extract known fields anywhere in text
        for key in VALID_KEYS:
            # Escape special regex chars; allow optional colon (English or Chinese)
            escaped_key = re.escape(key)
            pattern = rf"(?i){escaped_key}[:：]?\s*(.*)"
            match = re.search(pattern, full_text)
            if match:
                value = match.group(1).strip()
                # Stop at newline or bullet point
                value = re.split(r'[\n•—–]', value)[0].strip()
                if value and len(value) > 1:
                    metadata[key] = value

        # Always include the product, even if metadata is sparse
        products.append({"metadata": metadata, "text": text})

    except Exception as e:
        st.warning(f"DOCX parse error: {e}")
    return products


def extract_text_from_txt(file_path: str) -> str:
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        st.warning(f"TXT error: {e}")
        return ""


def process_documents(input_dir: str) -> List[Dict]:
    docs_path = Path(input_dir)
    if not docs_path.exists():
        return []
    products = []
    for filename in sorted(docs_path.iterdir()):
        if not filename.is_file():
            continue
        ext = filename.suffix.lower()
        file_path = str(filename)
        if ext == ".docx":
            products.extend(extract_products_from_docx(file_path))
        elif ext == ".pdf":
            text = "\n".join(extract_text_from_pdf(file_path))
            products.append({"metadata": {"source": filename.name}, "text": text})
        elif ext == ".txt":
            text = extract_text_from_txt(file_path)
            products.append({"metadata": {"source": filename.name}, "text": text})
    return products


# --- Machine extraction helpers (local, fast) ---

def clean_machine_name(name: str) -> str:
    if not name or len(name) < 4:
        return ""

    # Remove leading numbering (e.g., "1. ", "30L ")
    name = re.sub(r'^[\d\.L\s]+', '', name).strip()
    # Remove common prefixes
    prefixes = ["the ", "this ", "our ", "a ", "an ", "name of machine:", "title:", "related machine:", "product name:"]
    for p in prefixes:
        if name.lower().startswith(p):
            name = name[len(p):].strip()

    # Remove trailing punctuation
    name = re.sub(r"[\:\;\-\—\*\.]+$", "", name).strip()

    # Reject if too long
    if len(name.split()) > 12:
        return ""

    # Reject obvious non-product lines
    bad_patterns = [
        r'^[Qq]\d?\s*[:?]',  # Q1:, Q2?, etc.
        r'https?://',  # URLs
        r'#\d',  # "#1 best seller"
        r'(best seller|most popular|no reviews|certified|cake machine|snack machines|agricultural|commercial equipment|keywords:)',
        r'(warranty|formula|customized|shipment|installation|payment|service|advantage|function|processing):',
        r'^\s*(•|\*|-|\d+\.)',  # Bullet points or lists
        r'(raw material|output product|country|company|price|voltage|power|weight|dimension)',
    ]
    for pattern in bad_patterns:
        if re.search(pattern, name, re.IGNORECASE):
            return ""

    # Require real product-like content
    machine_keywords = ["machine", "temper", "melting", "melter", "coater", "chocolate", "enrober", "tank", "line"]
    if not any(kw in name.lower() for kw in machine_keywords):
        return ""

    # Must start with alphanumeric (not symbol)
    if not re.match(r'^[A-Za-z0-9]', name):
        return ""

    return name


def extract_machine_names_from_products(products: List[Dict]) -> List[str]:
    machines = set()
    for product in products:
        metadata = product.get("metadata", {})
        # ONLY use structured fields — do NOT scan raw text anymore
        for key in ["Name of machine", "Product name", "Title", "Related machine"]:
            if key in metadata:
                name = clean_machine_name(metadata[key])
                if name:
                    machines.add(name)
    return sorted(machines)


def format_machine_hierarchy_report(machines: List[str], doc_name: str = "Documents") -> str:
    if not machines:
        return "No machines found"
    lines = [f"📋 Machine List Report - {doc_name}\n", "🔧 Machines Found:"]
    for i, m in enumerate(machines, 1):
        lines.append(f"{i}. {m}")
    return "\n".join(lines)


# --- RAG loader (lazy) ---
@st.cache_resource
def load_rag_chain_cached(docs_path: str, model_path: str, use_pinecone: bool = False) -> Dict[str, Any]:
    """Load embeddings, vectorstore, and LLM. This is cached by Streamlit to avoid repeated loads."""
    try:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        from langchain_core.documents import Document
    except Exception as e:
        return {"status": "error", "message": f"LangChain imports failed: {e}", "chain": None, "vectorstore": None}

    products = process_documents(docs_path)
    if not products:
        return {"status": "error", "message": "No documents found in docs/rag", "chain": None, "vectorstore": None}

    documents = []
    for p in products:
        text = p.get("text", "")
        if text.strip():
            documents.append(Document(page_content=text, metadata=p.get("metadata", {})))

    if not documents:
        return {"status": "error", "message": "No text to index", "chain": None, "vectorstore": None}

    # Embeddings
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L12-v2")
    except Exception as e:
        return {"status": "error", "message": f"Embedding init failed: {e}", "chain": None, "vectorstore": None}

    splitter = RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=128)
    split_docs = splitter.split_documents(documents)

    # Vectorstore: prefer FAISS for local speed; optionally use Pinecone if configured
    retriever = None
    vectorstore = None
    if use_pinecone:
        try:
            import pinecone
            from langchain_pinecone import PineconeVectorStore
            pc = pinecone.Pinecone(api_key=os.getenv('PINECONE_API_KEY'))
            index_name = os.getenv('PINECONE_INDEX', 'rag-chatbot-index')
            if index_name not in pc.list_indexes().names():
                pc.create_index(name=index_name, dimension=384, metric='cosine')
                timeout = 30
                start = time.time()
                while time.time() - start < timeout:
                    if pc.describe_index(index_name).status.ready:
                        break
                    time.sleep(1)
            index = pc.Index(index_name)
            vectorstore = PineconeVectorStore(index=index, embedding=embeddings, text_key="text")
            vectorstore.add_documents(split_docs)
            retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
        except Exception as e:
            st.warning(f"Pinecone failed ({e}), falling back to FAISS")

    if retriever is None:
        try:
            from langchain_community.vectorstores import FAISS
            vectorstore = FAISS.from_documents(split_docs, embeddings)
            retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
        except Exception as e:
            return {"status": "error", "message": f"FAISS init failed: {e}", "chain": None, "vectorstore": None}

    # LLM
    if not os.path.exists(model_path):
        return {"status": "error", "message": f"LLM not found at {model_path}", "chain": None, "vectorstore": None}

    try:
        from langchain_community.llms import LlamaCpp
        import torch
        gpu_available = False
        try:
            gpu_available = torch.cuda.is_available()
        except Exception:
            gpu_available = False

        llm = LlamaCpp(
            model_path=model_path,
            n_gpu_layers=35 if gpu_available else 0,
            n_ctx=8192,
            n_batch=256,
            temperature=0.1,
            max_tokens=512,
            verbose=False,
            use_mmap=True,
            use_mlock=False,
        )
    except Exception as e:
        return {"status": "error", "message": f"LLM init failed: {e}", "chain": None, "vectorstore": None}

    from langchain.prompts import PromptTemplate
    from langchain.chains import RetrievalQA

    PROMPT = PromptTemplate.from_template("""
    You are an AI assistant. Use ONLY the information from the context to answer the question.
    If the answer is not in the context, say "I don't know based on the documents, but here's a general answer:" 
    and then answer using your general knowledge.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """)

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type='stuff',
        retriever=retriever,
        chain_type_kwargs={"prompt": PROMPT},
        return_source_documents=True
    )

    return {"status": "success", "chain": chain, "vectorstore": vectorstore, "message": "loaded"}


# --- UI: Controls ---
DOCS_PATH = "docs/rag"
MODEL_PATH = os.getenv('LLM_MODEL_PATH', r"c:/users/acer/.cache/gpt4all/mistral-7b-openorca.Q4_0.gguf")

col1, col2 = st.columns([3, 1])
with col2:
    st.write("\n")
    use_pinecone = st.checkbox("Use Pinecone", value=False,
                               help="Enable Pinecone (requires API key). Otherwise FAISS is used")

with col1:
    if st.session_state.chain is None:
        st.warning("RAG not loaded — click below to load (this may take 30–90s the first time)")
        if st.button("⚡ Load RAG Now"):
            with st.spinner("Loading RAG — this may take a while..."):
                result = load_rag_chain_cached(DOCS_PATH, MODEL_PATH, use_pinecone)
                if result.get('status') == 'success':
                    st.session_state.chain = result['chain']
                    st.session_state.vectorstore = result['vectorstore']
                    st.success("✅ RAG ready")
                else:
                    st.error(f"Failed to load RAG: {result.get('message')}")
    else:
        st.success("✅ RAG is loaded and ready")
        if st.button("🔄 Rebuild RAG (recompute embeddings)"):
            st.cache_resource.clear()
            with st.spinner("Rebuilding RAG — this may take some time..."):
                result = load_rag_chain_cached(DOCS_PATH, MODEL_PATH, use_pinecone)
                if result.get('status') == 'success':
                    st.session_state.chain = result['chain']
                    st.session_state.vectorstore = result['vectorstore']
                    st.success("✅ Rebuilt RAG")
                else:
                    st.error(f"Rebuild failed: {result.get('message')}")
    # Clear cache button
    if st.button("🧹 Clear Cache Completely"):
        st.cache_resource.clear()
        st.session_state.chain = None
        st.session_state.vectorstore = None
        st.success("Cache cleared. Reload RAG to rebuild from fresh files.")


# --- Sidebar:
with st.sidebar:


    st.header("📁 Upload Docs")
    uploaded_files = st.file_uploader("PDF/DOCX/TXT", type=["pdf", "docx", "txt"], accept_multiple_files=True)
    if uploaded_files:
        os.makedirs('docs/rag', exist_ok=True)
        for file in uploaded_files:
            with open(os.path.join('docs/rag', file.name), 'wb') as f:
                f.write(file.getbuffer())
        st.success(f"Saved {len(uploaded_files)} files to docs/rag")
        if st.button('🔄 Rebuild RAG after upload'):
            st.cache_resource.clear()
            with st.spinner('Rebuilding RAG...'):
                result = load_rag_chain_cached(DOCS_PATH, MODEL_PATH, use_pinecone)
                if result.get('status') == 'success':
                    st.session_state.chain = result['chain']
                    st.session_state.vectorstore = result['vectorstore']
                    st.success('✅ Rebuilt and loaded')
                else:
                    st.error(f"Rebuild failed: {result.get('message')}")

# --- Chat input and handling ---
user_input = st.chat_input("Ask something...")

if user_input:
    keywords = ["list all machines", "extract machines", "machine list"]
    if any(k in user_input.lower() for k in keywords):
        with st.spinner("Extracting machines..."):
            products = process_documents(DOCS_PATH)
            machines = extract_machine_names_from_products(products)
            report = format_machine_hierarchy_report(machines)
            st.session_state.chat_history.append(("You", user_input))
            st.session_state.chat_history.append(("Bot", report))
    elif st.session_state.chain is None:
        st.error('RAG is not loaded. Click "Load RAG Now" in the main area to initialize the RAG system.')
    else:
        with st.spinner("🧠 Searching..."):
            try:
                result = st.session_state.chain.invoke({"query": user_input})
                answer = result.get('result') or result.get('answer') or 'No answer'
                sources = result.get('source_documents', [])
                st.session_state.chat_history.append(("You", user_input))
                st.session_state.chat_history.append(("Bot", answer))
                if sources:
                    unique = sorted(set([d.metadata.get('source', 'Unknown') for d in sources]))
                    src = "\n".join([f"- {u}" for u in unique])
                    st.session_state.chat_history.append(("Bot", f"📚 Sources:\n{src}"))

            except Exception as e:
                st.error(f"Error during query: {e}")

# --- Render chat history for dark-themed UI ---
for role, msg in st.session_state.chat_history:
    if role == 'You':
        st.markdown(
            f"""
            <div style="
                background-color:#1E88E5;
                color:#FFFFFF;
                padding:14px;
                border-radius:18px;
                margin:8px 0;
                text-align:right;
                font-family: 'Arial', sans-serif;
                box-shadow: 1px 1px 4px rgba(0,0,0,0.5);
                max-width:75%;
                float:right;
                clear:both;
            ">
                <b>👤 You:</b> {msg}
            </div>
            """,
            unsafe_allow_html=True
        )
    elif msg.startswith('📚 Sources:'):
        st.markdown(
            f"""
            <div style="
                background-color:#37474F;
                color:#B0BEC5;
                padding:10px;
                border-radius:12px;
                margin:6px 0;
                font-size:0.85em;
                font-family: 'Courier New', monospace;
                border-left:4px solid #29B6F6;
            ">
                {msg}
            </div>
            """,
            unsafe_allow_html=True
        )
    else:  # Bot messages
        st.markdown(
            f"""
            <div style="
                background-color:#FF7043;
                color:#FFFFFF;
                padding:14px;
                border-radius:18px;
                margin:8px 0;
                font-family: 'Arial', sans-serif;
                box-shadow: 1px 1px 4px rgba(0,0,0,0.5);
                max-width:75%;
                float:left;
                clear:both;
            ">
                <b>🤖 Bot:</b> {msg}
            </div>
            """,
            unsafe_allow_html=True
        )

# Clear floats after all messages
st.markdown("<div style='clear:both'></div>", unsafe_allow_html=True)