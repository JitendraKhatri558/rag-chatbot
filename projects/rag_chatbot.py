# =============================================================================
# RAG CHATBOT WITH ADVANCED MEMORY MANAGEMENT
# =============================================================================
# This is a Retrieval-Augmented Generation chatbot that processes PDF documents,
# creates a vector database, and answers questions using a local LLM.
# Key features: Memory management, OCR processing, cross-platform compatibility
# =============================================================================

# --- IMPORTS SECTION ---
# Core Python libraries for system operations and data handling
import os
import io
import gc
import torch
import fitz
import pytesseract
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

# LangChain components for RAG implementation
from langchain.chains import RetrievalQA
from langchain_community.llms import LlamaCpp
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain.prompts import PromptTemplate
from langchain_core.chat_history import InMemoryChatMessageHistory

# Additional utilities
import json_utils
import re
import psutil
import time
from typing import List, Optional
import sys
import ctypes

# Pinecone integration
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

# =============================================================================
# CROSS-PLATFORM MEMORY MANAGER CLASS
# =============================================================================
class LimitedMemoryManager:
    def __init__(self, max_memory_gb=10, max_gpu_memory_gb=3):
        self.max_memory_bytes = max_memory_gb * 1024 * 1024 * 1024
        self.max_gpu_memory_bytes = max_gpu_memory_gb * 1024 * 1024 * 1024
        self.process = psutil.Process()
        self.gpu_available = torch.cuda.is_available()
        self.critical_ram_threshold = 5.5
        self.batch_sizes = {
            'embedding': 4,
            'vector': 10,
            'ocr_workers': 1,
            'chunk_size': 150,
            'retrieval_k': 2,
            'max_docs': 50
        }
        self._set_memory_limits()

    def _set_memory_limits(self):
        if sys.platform != 'win32':
            try:
                import resource
                resource.setrlimit(resource.RLIMIT_AS, (10 * 1024 ** 3, 10 * 1024 ** 3))
                print("✅ Python memory limit set to 10GB")
            except ImportError:
                print("Warning: resource module not available on this platform")

    def get_memory_info(self):
        memory_info = self.process.memory_info()
        ram_used = memory_info.rss / 1024 ** 3
        ram_percent = self.process.memory_percent()
        gpu_used = 0
        if self.gpu_available:
            gpu_used = torch.cuda.memory_allocated(0) / 1024 ** 3
        return {
            'ram_used': ram_used,
            'ram_percent': ram_percent,
            'gpu_used': gpu_used,
            'ram_ok': ram_used < (self.max_memory_bytes / 1024 ** 3),
            'gpu_ok': gpu_used < (self.max_gpu_memory_bytes / 1024 ** 3)
        }

    def check_memory_usage(self):
        memory_info = self.process.memory_info()
        memory_mb = memory_info.rss / (1024 * 1024)
        memory_percent = self.process.memory_percent()
        if memory_info.rss > self.max_memory_bytes:
            print(f"⚠️  Memory usage ({memory_mb:.1f}MB, {memory_percent:.1f}%) exceeds {self.max_memory_bytes // (1024 ** 3)}GB limit!")
            self.force_garbage_collection()
            return False
        if hasattr(self, '_last_memory_check'):
            if memory_mb - self._last_memory_check > 100:
                print(f"📈 Memory: {memory_mb:.1f}MB ({memory_percent:.1f}%)")
        self._last_memory_check = memory_mb
        return True

    def can_use_gpu(self, operation_type="general"):
        if not self.gpu_available:
            return False
        mem_info = self.get_memory_info()
        thresholds = {
            'embeddings': 1.5,
            'llm': 2.0,
            'general': 1.0
        }
        threshold = thresholds.get(operation_type, 1.0)
        return mem_info['gpu_used'] < threshold

    def should_cleanup(self):
        mem_info = self.get_memory_info()
        return (mem_info['ram_used'] > self.critical_ram_threshold or
                mem_info['ram_percent'] > 60 or
                mem_info['gpu_used'] > 2.0 or
                not mem_info['ram_ok'] or
                not mem_info['gpu_ok'])

    def force_memory_limit(self):
        mem_info = self.get_memory_info()
        if mem_info['ram_used'] > (self.max_memory_bytes / 1024 ** 3):
            print(f"🚨 RAM EXCEEDED: {mem_info['ram_used']:.1f}GB > {self.max_memory_bytes / 1024 ** 3:.1f}GB")
            print("🔄 Forcing aggressive cleanup...")
            for i in range(10):
                self.aggressive_cleanup()
                time.sleep(0.5)
                new_mem = self.get_memory_info()
                if new_mem['ram_used'] <= (self.max_memory_bytes / 1024 ** 3):
                    print(f"✅ RAM reduced to {new_mem['ram_used']:.1f}GB")
                    break
                print(f"🔄 Cleanup cycle {i + 1}: {new_mem['ram_used']:.1f}GB")
            final_mem = self.get_memory_info()
            if final_mem['ram_used'] > (self.max_memory_bytes / 1024 ** 3):
                raise MemoryError(f"Cannot reduce RAM below {self.max_memory_bytes / 1024 ** 3:.1f}GB limit!")

    def force_garbage_collection(self):
        memory_before = self.process.memory_info().rss / (1024 * 1024)
        gc.collect()
        memory_after = self.process.memory_info().rss / (1024 * 1024)
        freed_mb = memory_before - memory_after

    def aggressive_cleanup(self):
        gc.collect()
        if self.gpu_available:
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            torch.cuda.ipc_collect()
        for _ in range(3):
            gc.collect()
        try:
            if hasattr(ctypes, 'windll'):
                ctypes.windll.kernel32.SetProcessWorkingSetSize(-1, -1, -1)
            else:
                libc = ctypes.CDLL("libc.so.6")
                libc.malloc_trim(0)
        except:
            pass
        time.sleep(0.3)

    def get_memory_usage(self):
        memory_info = self.process.memory_info()
        return {
            'rss_mb': memory_info.rss / (1024 * 1024),
            'vms_mb': memory_info.vms / (1024 * 1024),
            'percent': self.process.memory_percent(),
            'available_system_mb': psutil.virtual_memory().available / (1024 * 1024)
        }

    def get_system_memory_info(self):
        vm = psutil.virtual_memory()
        return {
            'total_gb': vm.total / (1024 ** 3),
            'available_gb': vm.available / (1024 ** 3),
            'percent_used': vm.percent,
            'free_gb': vm.free / (1024 ** 3)
        }

    def print_status(self, prefix=""):
        info = self.get_memory_info()
        sys_info = self.get_system_memory_info()
        ram_status = "✅" if info['ram_ok'] else "⚠️"
        gpu_status = "✅" if info['gpu_ok'] else "⚠️"

# =============================================================================
# INITIALIZE GLOBAL MEMORY MANAGER
# =============================================================================
memory_manager = LimitedMemoryManager()

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
def extract_json(text):
    try:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            json_str = text[start:end + 1]
            return json.loads(json_str)
    except:
        return None
    return None

def safe_cleanup():
    memory_manager.force_memory_limit()
    if memory_manager.should_cleanup():
        memory_manager.aggressive_cleanup()

def print_memory_status():
    info = memory_manager.get_memory_usage()
    sys_info = memory_manager.get_system_memory_info()
    print(f"💾 Process: {info['rss_mb']:.1f}MB ({info['percent']:.1f}%) | System: {sys_info['percent_used']:.1f}% used")

# =============================================================================
# CONFIGURATION SECTION
# =============================================================================
PDF_DIR = "docs/rag"
CACHE_DIR = "docs/cache"
PINECONE_INDEX_NAME = "rag-chatbot-index"
SCHEMA_PATH = "docs/industrial_plant_schema.json"

os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(PDF_DIR, exist_ok=True)

# =============================================================================
# TESSERACT OCR SETUP
# =============================================================================
if os.name == 'nt':
    tesseract_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.exists(tesseract_path):
        pytesseract.pytesseract.tesseract_cmd = tesseract_path
    else:
        print("⚠️  Tesseract not found at standard path - OCR may not work")

# =============================================================================
# CUDA/GPU SETUP WITH MEMORY LIMITS
# =============================================================================
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.75)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

# =============================================================================
# EMBEDDING MODEL LOADING WITH ERROR HANDLING
# =============================================================================
try:
    device = "cuda" if memory_manager.can_use_gpu('embeddings') else "cpu"
    from langchain_huggingface import HuggingFaceEmbeddings
    embedding = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": device},
    )
    try:
        if hasattr(embedding, 'client') and device == "cuda":
            if hasattr(embedding.client, 'half'):
                embedding.client.half()
                print("🔧 Applied float16 optimization")
    except Exception as opt_error:
        print(f"⚠️ Optimization skipped: {opt_error}")
    safe_cleanup()
except Exception as e:
    print(f"❌ Critical embedding error: {e}")
    exit(1)

# =============================================================================
# OCR FUNCTIONS
# =============================================================================
def lightweight_ocr_page(page):
    try:
        text = page.get_text().strip()
        if text:
            return text
        pix = page.get_pixmap(dpi=150)
        image = Image.open(io.BytesIO(pix.tobytes()))
        if image.width > 1500 or image.height > 1500:
            image.thumbnail((1500, 1500), Image.Resampling.LANCZOS)
        text = pytesseract.image_to_string(image)
        del image, pix
        gc.collect()
        return text
    except Exception as e:
        print(f"OCR error: {e}")
        return ""

def process_pdfs_minimal():
    all_docs = []
    if not os.path.exists(PDF_DIR):
        print(f"❌ PDF directory not found: {PDF_DIR}")
        return all_docs
    pdf_files = [f for f in os.listdir(PDF_DIR) if f.endswith(".pdf")]
    if not pdf_files:
        print(f"❌ No PDF files found in {PDF_DIR}")
        return all_docs
    max_files = min(len(pdf_files), 5)
    pdf_files = pdf_files[:max_files]
    print(f"🔒 Processing {max_files} PDFs (memory limited)")
    for filename in pdf_files:
        memory_manager.force_memory_limit()
        pdf_path = os.path.join(PDF_DIR, filename)
        cache_path = os.path.join(CACHE_DIR, f"{filename}.txt")
        try:
            if os.path.exists(cache_path):
                print(f"📄 Loading cached: {filename}")
                with open(cache_path, "r", encoding="utf-8") as f:
                    text = f.read()
                    if len(text) > 50000:
                        text = text[:50000]
                        print(f"⚠️ Truncated {filename} to 50KB")
            else:
                print(f"🔄 Processing: {filename}")
                doc = fitz.open(pdf_path)
                max_pages = min(len(doc), 20)
                texts = []
                for i, page in enumerate(doc):
                    if i >= max_pages:
                        break
                    page_text = lightweight_ocr_page(page)
                    if page_text.strip():
                        texts.append(page_text)
                    if len(texts) % 3 == 0:
                        safe_cleanup()
                text = "\n".join(texts)
                doc.close()
                if len(text) > 50000:
                    text = text[:50000]
                    print(f"⚠️ Truncated {filename} to 50KB")
                with open(cache_path, "w", encoding="utf-8") as f:
                    f.write(text)
            if text.strip():
                all_docs.append(Document(page_content=text, metadata={"source": filename}))
                print(f"✅ Processed: {filename}")
            safe_cleanup()
            if len(all_docs) >= memory_manager.batch_sizes['max_docs']:
                print(f"🔒 Reached document limit: {len(all_docs)}")
                break
        except Exception as e:
            print(f"❌ Error processing {filename}: {e}")
            safe_cleanup()
    return all_docs

# =============================================================================
# DOCUMENT PROCESSING
# =============================================================================
print("📚 Starting document processing...")
memory_manager.print_status("🔄 Before processing: ")
all_docs = process_pdfs_minimal()
if not all_docs:
    print("❌ No documents found. Add PDFs to docs/rag directory.")
    exit(1)
memory_manager.print_status("📊 After processing: ")

# =============================================================================
# TEXT SPLITTING
# =============================================================================
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=memory_manager.batch_sizes['chunk_size'],
    chunk_overlap=20,
    length_function=len,
)
docs = text_splitter.split_documents(all_docs)
del all_docs
safe_cleanup()

# =============================================================================
# VECTOR DATABASE CREATION WITH PINECONE
# =============================================================================

PINECONE_INDEX_NAME = "rag-chatbot-index"

try:
    # Initialize Pinecone client
    api_key = "pcsk_aFSb4_R9GsLYBpMX3geJjybv8xkqQYfvMe8u6bpt8J9uXDpgn8r3xD8QmGgNTQeLsmDpz"

    # Set environment variable for PineconeVectorStore

    os.environ['PINECONE_API_KEY'] = api_key

    pc = Pinecone(api_key=api_key)

    # Get list of existing indexes - this returns a list of index objects
    existing_indexes = pc.list_indexes()

    # Extract index names from the response
    index_names = [index.name for index in existing_indexes.indexes] if hasattr(existing_indexes, 'indexes') else [
        idx['name'] for idx in existing_indexes]

    print(f"📋 Existing indexes: {index_names}")

    # Check if index already exists
    if PINECONE_INDEX_NAME in index_names:
        print(f"⚠️ Index '{PINECONE_INDEX_NAME}' already exists!")

        # Option 1: Use existing index
        print("🔄 Using existing index...")


    else:
        # Create new index if it doesn't exist
        print(f"🔨 Creating new Pinecone index: {PINECONE_INDEX_NAME}")
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=384,  # Must match embedding model output
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )

    # Wait for index to become ready
    print("⏳ Waiting for index to be ready...")
    while True:
        try:
            index_info = pc.describe_index(PINECONE_INDEX_NAME)
            if index_info.status.ready:
                print("✅ Index is ready!")
                break
        except Exception as e:
            print(f"Waiting... ({e})")
        time.sleep(2)

    # Connect to the index and add documents
    print(f"📊 Adding documents to index...")

    # Get the index object first
    index = pc.Index(PINECONE_INDEX_NAME)

    # Create PineconeVectorStore with the existing index
    vectordb = PineconeVectorStore(
        index=index,
        embedding=embedding,
        text_key="text"  # This is the default field name for text content
    )

    # Add documents to the vector store
    vectordb.add_documents(docs[:memory_manager.batch_sizes['max_docs']])

    print(f"✅ Index '{PINECONE_INDEX_NAME}' ready and populated with documents.")

except Exception as e:
    print(f"❌ Pinecone error: {e}")
    print(f"Error type: {type(e).__name__}")

    # If it's specifically the "already exists" error, suggest using existing index
    if "ALREADY_EXISTS" in str(e):
        print("💡 Solution: The index already exists. You can either:")
        print("   1. Use the existing index (recommended)")
        print("   2. Delete it first, then recreate")
        print("   3. Use a different index name")

    exit(1)


# =============================================================================
# RETRIEVER CREATION
# =============================================================================
retriever = vectordb.as_retriever(search_type="similarity", search_kwargs={"k": memory_manager.batch_sizes['retrieval_k']})

# =============================================================================
# LLM (Large Language Model) LOADING
# =============================================================================
MODEL_PATH = r"c:/users/acer/.cache/gpt4all/Meta-Llama-3-8B-Instruct.Q4_0.gguf"
if not os.path.exists(MODEL_PATH):
    print(f"❌ Model not found: {MODEL_PATH}")
    print("💡 Download the model from GPT4All or update the MODEL_PATH")
    exit(1)

try:
    use_gpu = memory_manager.can_use_gpu('llm')
    llm = LlamaCpp(
        model_path=MODEL_PATH,
        verbose=False,
        n_gpu_layers=10 if use_gpu else 0,
        n_ctx=1024,
        n_threads=2,
        n_batch=32,
        f16_kv=True,
        use_mmap=True,
        use_mlock=False,
        temperature=0.3,
        max_tokens=256,
        repeat_penalty=1.1,
        top_p=0.9,
        top_k=40,
    )
    safe_cleanup()
except Exception as e:
    print(f"❌ LLM loading error: {e}")
    print("💡 Check if the model path is correct and the model file is valid")
    exit(1)

# =============================================================================
# PROMPT TEMPLATES
# =============================================================================
plain_prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""Answer based on context. Be concise.
Context: {context}
Question: {question}
Answer:"""
)

json_prompt = PromptTemplate(
    input_variables=["context"],
    template="""
You are an expert in industrial systems. Read the following document content and extract structured data in JSON format.

Your task:
1. Identify and infer the industry type (e.g., if the context mentions a refrigerator, use "Refrigeration"; if it mentions dairy, use "Dairy Processing", etc.).
2. Extract relevant information about plant capacities, process flows, and products.

Use this JSON format exactly:
{{
  "industry_types": [
    {{
      "id": "string",
      "name": "string (inferred industry name like 'Refrigeration')",
      "description": "string"
    }}
  ],
  "plant_capacities": [
    {{
      "industry_type_id": "string",
      "capacity_label": "string (e.g. '100 kg/hr')",
      "description": "string"
    }}
  ],
  "process_flows": [
    {{
      "id": "string",
      "plant_capacity_id": "string",
      "step_number": integer,
      "step_name": "string",
      "description": "string"
    }}
  ],
  "products": [
    {{
      "id": "string",
      "industry_type_id": "string",
      "name": "string",
      "description": "string",
      "image_url": "string"
    }}
  ]
}}

If any field is not found, return an empty string. Use consistent and meaningful IDs.

Context:
{context}

Respond only with valid JSON:
"""
)

# =============================================================================
# RETRIEVAL QA CHAINS CREATION
# =============================================================================
try:
    plain_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": plain_prompt},
        return_source_documents=False,
        verbose=False
    )
    json_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": json_prompt},
        return_source_documents=False,
        verbose=False
    )
except Exception as e:
    print(f"❌ Chain creation error: {e}")
    exit(1)

# =============================================================================
# SESSION MANAGEMENT
# =============================================================================
message_store = {}

def get_session_history(session_id: str):
    if session_id not in message_store:
        message_store[session_id] = InMemoryChatMessageHistory()
    history = message_store[session_id]
    if len(history.messages) > 10:
        history.messages = history.messages[-10:]
    return history

def run_chain_minimal(chain, query, session_id):
    try:
        safe_cleanup()
        history = get_session_history(session_id)
        history.add_user_message(query)
        result = chain.invoke({"query": query})
        if isinstance(result, dict):
            response = result.get('result', str(result))
        else:
            response = str(result)
        history.add_ai_message(response[:500])
        safe_cleanup()
        return response
    except Exception as e:
        print(f"Chain execution error: {e}")
        safe_cleanup()
        return f"Error: {e}"

# =============================================================================
# SCHEMA HANDLING
# =============================================================================
schema_data = {}
if os.path.exists(SCHEMA_PATH):
    try:
        with open(SCHEMA_PATH, "r") as f:
            schema_data = json.load(f)
    except Exception as e:
        print(f"⚠️ Schema loading error: {e}")

def answer_schema_question(query, session_id):
    if not schema_data:
        return "Schema not available. Please load a schema file."
    schema_context = "\n".join(
        f"{table}: {', '.join(fields.keys())}"
        for table, fields in list(schema_data.items())[:5]
    )
    full_query = f"{query}\nSchema: {schema_context}"
    return run_chain_minimal(plain_chain, full_query, session_id)

# =============================================================================
# MAIN CHAT LOOP
# =============================================================================
def main():
    print("\n🔒 Limited Memory RAG Chatbot Ready!")
    session_id = "user-1"
    industry_type = input("\n🏭 Industry Type (or press Enter for General): ").strip()
    if not industry_type:
        industry_type = "General"
    print(f"✅ Context set to: {industry_type}")
    print("\n" + "=" * 50)

    while True:
        try:
            memory_manager.print_status("📊 Memory Status: ")
            query = input("\nYou: ").strip()
            if not query:
                continue
            if query.lower() in ["exit", "quit", "bye"]:
                print("👋 Goodbye! Thanks for using the RAG chatbot!")
                break
            use_json = (query.lower().startswith("json:") or
                        "json" in query.lower() and "format" in query.lower())
            if query.lower().startswith("json:"):
                query = query[5:].strip()
            if not query:
                print("⚠️  Please provide a question after 'json:'")
                continue
            full_query = f"Industry context: {industry_type}. Question: {query}"
            print("\n🔄 please wait for few seconds...")
            if use_json:
                response = run_chain_minimal(json_chain, full_query, session_id)
                json_response = extract_json(response)
                if json_response:
                    print(f"\n🤖 JSON Response:")
                    print(json.dumps(json_response, indent=2))
                else:
                    print(f"\n🤖 Response: {response}")
                    print("⚠️  Note: Response may not be in valid JSON format")
            else:
                response = run_chain_minimal(plain_chain, full_query, session_id)
                print(f"\n🤖 Answer: {response}")
            safe_cleanup()
        except KeyboardInterrupt:
            print("\n👋 Interrupted by user. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Unexpected error: {e}")
            print("🔄 Performing cleanup and continuing...")
            safe_cleanup()
            continue
    print("\n🧹 Performing final cleanup...")
    safe_cleanup()
    print("✅ Cleanup complete. Goodbye!")

# =============================================================================
# APPLICATION ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"❌ Critical error in main application: {e}")
        print("🔄 Performing emergency cleanup...")
        safe_cleanup()
        exit(1)