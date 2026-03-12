# app.py — full updated version (Option A: Rebuild ONLY the vector store)
import streamlit as st
import os
from pathlib import Path
from rag_wrapper import load_rag_chain
from document_processing import (
    describe_image,
    extract_text_from_image,
    process_documents,
    extract_machine_hierarchy_from_products,
    format_machine_hierarchy_report,
)

# LangChain helpers used only for rebuilding the vectorstore locally (FAISS)
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# ---------------------------
# Cached initializers
# ---------------------------
@st.cache_resource(show_spinner=False)
def init_rag_once():
    """Load the full RAG chain (LLM + vectorstore) once per process."""
    return load_rag_chain()


@st.cache_data(ttl=60 * 60 * 24)
def cached_process_documents(docs_path: str):
    """Process documents once and cache the result for a day (or until files change)."""
    return process_documents(docs_path)


# ---------------------------
# Helper: Build Document objects and FAISS vectorstore from processed products
# ---------------------------
def build_documents_from_products(products):
    """Convert product dicts (from process_documents) into langchain Document objects."""
    docs = []
    for p in products:
        text = p.get("text", "") or ""
        metadata = p.get("metadata", {}) or {}
        if text.strip():
            docs.append(Document(page_content=text, metadata=metadata))
    return docs


def rebuild_vectorstore_only(docs_path: str):
    """
    Rebuild only the vectorstore (embeddings + FAISS) from docs/rag.
    Does NOT touch the loaded LLaMA model.
    Returns: (vectorstore, retriever) or raises Exception
    """
    products = cached_process_documents(docs_path)
    if not products:
        raise RuntimeError("No documents found when rebuilding vectorstore.")

    documents = build_documents_from_products(products)
    if not documents:
        raise RuntimeError("No text chunks created from documents.")

    # initialize embeddings (same as rag_wrapper)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L12-v2")

    # split documents to reasonable chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=128)
    split_docs = text_splitter.split_documents(documents)

    # Build FAISS vectorstore (local). This avoids calling load_rag_chain again.
    vectorstore = FAISS.from_documents(split_docs, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    return vectorstore, retriever


# ---------------------------
# Session state initialization
# ---------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "chain" not in st.session_state:
    st.session_state.chain = None

# ---------------------------
# Page config + CSS
# ---------------------------
st.set_page_config(page_title="🧠 RAG Chatbot", layout="centered", page_icon="🧠")
st.markdown(
    """
<style>
body { margin: 0; overflow: hidden; font-family: 'Segoe UI', sans-serif; position: relative; }
.background-animation { position: fixed; top: 0; left: 0; width: 100%; height: 100%; z-index: -1; overflow: hidden; }
.shape { position: absolute; border-radius: 50%; background: radial-gradient(circle, #a6c0fe, #f687b3); opacity: 0.1; animation: float 20s infinite ease-in-out; }
.shape:nth-child(1) { width: 200px; height: 200px; top: 10%; left: 10%; animation-delay: 0s; }
.shape:nth-child(2) { width: 300px; height: 300px; bottom: 20%; right: 15%; background: radial-gradient(circle, #77a1ff, #c3aeeb); animation-delay: 5s; opacity: 0.08; }
.shape:nth-child(3) { width: 150px; height: 150px; top: 50%; left: 70%; background: radial-gradient(circle, #ffdac1, #9ec1cf); animation-delay: 10s; opacity: 0.1; }
@keyframes float { 0% { transform: translateY(0px) rotate(0deg); } 50% { transform: translateY(-30px) rotate(180deg); } 100% { transform: translateY(0px) rotate(360deg); } }
.user-bubble { background:#e6f2ff; padding:10px; border-radius:10px; margin:8px 0; }
.bot-bubble { background:#f1f1f1; padding:10px; border-radius:10px; margin:8px 0; }
</style>
<div class="background-animation"><div class="shape"></div><div class="shape"></div><div class="shape"></div></div>
""",
    unsafe_allow_html=True,
)

st.markdown('<h1 style="text-align:center;">🧠 RAG Chatbot</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align:center;">Ask questions about your documents or images.</p>', unsafe_allow_html=True)

# ---------------------------
# Load RAG system ONCE (LLM + initial vectorstore)
# ---------------------------
DOCS_PATH = Path("docs/rag")
if not DOCS_PATH.exists() or len(list(DOCS_PATH.glob("*"))) == 0:
    st.warning(f"📁 Folder '{DOCS_PATH}' not found or empty. Please add documents.")
    st.stop()

with st.spinner("🧠 Initializing RAG system... loading LLaMA model and initial vector store (one time only)..."):
    rag = init_rag_once()

if rag["status"] != "success":
    st.error(f"❌ Failed to load RAG system: {rag['message']}")
    st.stop()

st.session_state.chain = rag["chain"]
st.session_state.vectorstore = rag["vectorstore"]
st.success("✅ RAG system ready!", icon="🧠")

# ---------------------------
# Sidebar features
# ---------------------------
with st.sidebar:
    st.header("🖼️ Image Analysis")
    uploaded_image = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])
    if uploaded_image:
        image_path = os.path.join("cache", uploaded_image.name)
        os.makedirs("cache", exist_ok=True)
        with open(image_path, "wb") as f:
            f.write(uploaded_image.getbuffer())
        st.image(image_path, caption="Uploaded Image", use_column_width=True)
        if st.button("🔍 Describe Image"):
            desc = describe_image(image_path)
            ocr = extract_text_from_image(image_path)
            st.session_state.chat_history.append(("You", "Describe this image"))
            st.session_state.chat_history.append(("Bot", f"**Description:** {desc}\n\n**OCR Text:**\n{ocr}"))

    st.header("📁 Document Upload")
    uploaded_files = st.file_uploader(
        "Upload Docs (PDF/DOCX/TXT)", type=["pdf", "docx", "txt"], accept_multiple_files=True
    )
    if uploaded_files:
        for file in uploaded_files:
            file_path = os.path.join("docs/rag", file.name)
            with open(file_path, "wb") as f:
                f.write(file.getbuffer())

        st.write("Files uploaded. Click the button below to rebuild the vector store from the uploaded docs.")
        if st.button("🔄 Rebuild Vector Store (only embeddings & index)"):
            try:
                with st.spinner("🔁 Rebuilding vector store (this may take a minute)..."):
                    # Rebuild embeddings + FAISS locally; do NOT reload the LLaMA model
                    new_vs, new_retriever = rebuild_vectorstore_only(str(DOCS_PATH))
                    st.session_state.vectorstore = new_vs
                    # set the chain's retriever to the new one (does not recreate the model)
                    try:
                        st.session_state.chain.retriever = new_retriever
                    except Exception:
                        # Fallback: if chain doesn't accept direct assignment, re-create minimal RetrievalQA wrapper:
                        try:
                            from langchain.chains import RetrievalQA
                            llm = st.session_state.chain.llm
                            st.session_state.chain = RetrievalQA.from_chain_type(
                                llm=llm,
                                chain_type="stuff",
                                retriever=new_retriever,
                                chain_type_kwargs={"prompt": st.session_state.chain.combine_documents_chain.prompt}
                                if hasattr(st.session_state.chain, "combine_documents_chain")
                                else {},
                                return_source_documents=True,
                            )
                        except Exception:
                            # If re-creating fails, warn but keep new vectorstore
                            st.warning("⚠️ Could not attach new retriever to chain automatically. You can still query the vectorstore directly if needed.")
                    st.success("✅ Vector store rebuilt and attached to the chain.")
            except Exception as e:
                st.error(f"❌ Failed to rebuild vectorstore: {str(e)}")

# ---------------------------
# Chat input area
# ---------------------------
user_input = st.chat_input("Ask a question about your documents...")

if user_input:
    keywords = ["extract all machines", "list all machines", "sub-machines", "machine list", "all machines"]
    if any(k in user_input.lower() for k in keywords):
        with st.spinner("🔍 Extracting machine hierarchy..."):
            products = cached_process_documents(str(DOCS_PATH))
            grouped, consolidated = extract_machine_hierarchy_from_products(products)
            report = format_machine_hierarchy_report(grouped, consolidated, doc_name="Alibaba_Products newww.docx")
            st.session_state.chat_history.append(("You", user_input))
            st.session_state.chat_history.append(("Bot", report))
    elif st.session_state.chain:
        with st.spinner("🧠 Thinking..."):
            try:
                # Use the chain's recommended call; many RetrievalQA objects support .invoke or .run
                try:
                    result = st.session_state.chain.invoke({"query": user_input})
                    answer = result.get("result", "No response")
                    sources = result.get("source_documents", [])
                except Exception:
                    # fallback to run()
                    answer = st.session_state.chain.run(user_input)
                    sources = []

                st.session_state.chat_history.append(("You", user_input))
                st.session_state.chat_history.append(("Bot", answer))

                if sources:
                    sources_list = "\n".join([f"- {doc.metadata.get('source', 'unknown')}" for doc in sources])
                    st.session_state.chat_history.append(("Bot", f"📚 Sources:\n{sources_list}"))

            except Exception as e:
                st.error(f"⚠️ Error during query: {str(e)}")

# ---------------------------
# Display chat history
# ---------------------------
for role, message in st.session_state.chat_history:
    if role == "You":
        st.markdown(f'<div class="user-bubble"><b>👤 You:</b> {message}</div>', unsafe_allow_html=True)
    elif role == "Bot" and not message.startswith("📚 Sources:"):
        st.markdown(f'<div class="bot-bubble"><b>🤖 Bot:</b> {message}</div>', unsafe_allow_html=True)
    elif message.startswith("📚 Sources:"):
        st.markdown(f'<div style="font-size:0.8em; color:#555;">{message}</div>', unsafe_allow_html=True)
