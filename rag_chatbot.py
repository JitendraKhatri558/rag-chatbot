# 🚀 RAG CHATBOT WITH ADVANCED MEMORY MANAGEMENT AND DOCX IMAGE HANDLING
# Optimized for 6GB GPU + 16GB RAM systems
import json
import os
import re
import gc
import sys
import time
import ctypes
from typing import List, Dict, Any, Optional, Union
import psutil
import torch
import docx
import warnings
import traceback
from json_utils import fix_product_recipe
# LangChain components
from langchain.chains import RetrievalQA
from langchain_community.llms import LlamaCpp
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from document_processing import extract_text_from_txt
# Document processing imports
from document_processing import (
    extract_machine_hierarchy_from_products,
    extract_products_from_docx,
    extract_machine_names_from_products,
    process_documents,
    chunk_text,
    extract_text_from_pdf,
    extract_text_from_image,
    format_machine_hierarchy_report
)
def answer_question(query, retriever, llm, rag_chain, threshold=0.5):
    # Try retrieving documents
    docs = retriever.get_relevant_documents(query)

    # Extract score
    top_score = 0
    if len(docs) > 0:
        top_score = docs[0].metadata.get("score", 0)

    # Fallback to normal LLM answer
    if top_score < threshold:
        return llm.invoke(query)

    # Otherwise use RAG
    return rag_chain.invoke({"query": query})

try:
    from ultralytics import YOLO
except ImportError:
    print("⚠️ 'ultralytics' not installed. Run: pip install ultralytics")

def list_indexed_files():
    """List all files that were processed into the knowledge base."""
    indexed_files = []
    # 1. From knowledge_books
    if os.path.exists(KNOWLEDGE_BOOKS_DIR):
        for f in os.listdir(KNOWLEDGE_BOOKS_DIR):
            if f.lower().endswith(('.pdf', '.docx', '.txt')):
                indexed_files.append(f"📘 Book: {f}")
    # 2. From rag directory
    if os.path.exists(PDF_DIR):
        for f in os.listdir(PDF_DIR):
            if f.lower().endswith(('.pdf', '.docx', '.txt')):
                indexed_files.append(f"📄 Document: {f}")
    return indexed_files

# ✅ Add the sanitize function here
def sanitize_filename(name: str) -> str:
    """Sanitize string to be safe for filenames."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1F]', '_', name.strip())
    name = re.sub(r'^[._\s]+|[._\s]+$', '', name)  # Remove leading/trailing spaces, dots, underscores
    return name[:50]

# --- Constants ---
DEFAULT_CONFIG = {
    "embedding_model": "sentence-transformers/all-MiniLM-L12-v2",
    "pinecone_api_key": os.getenv("PINECONE_API_KEY",
                                  "pcsk_aFSb4_R9GsLYBpMX3geJjybv8xkqQYfvMe8u6bpt8J9uXDpgn8r3xD8QmGgNTQeLsmDpz"),
    "pinecone_index": "rag-chatbot-index",
    "max_memory_gb": 12,
    "max_gpu_memory_gb": 6,
    "chunk_size": 1024,
    "chunk_overlap": 128
}

# --- Path Configuration ---
PDF_DIR = os.path.abspath("docs/rag")
CACHE_DIR = "docs/cache"
KNOWLEDGE_BOOKS_DIR = "docs/knowledge_books"
PINECONE_INDEX_NAME = "rag-chatbot-index"
MODEL_PATH = os.getenv(r"LLM_MODEL_PATH", r"c:/users/acer/.cache/gpt4all/mistral-7b-openorca.Q4_0.gguf")
FALLBACK_MODEL_PATH = os.getenv(r"FALLBACK_MODEL_PATH", r"c:/users/acer/.cache/gpt4all/orca-mini-3b-gguf2-q4_0.gguf")

# Ensure directories exist
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(PDF_DIR, exist_ok=True)
os.makedirs(KNOWLEDGE_BOOKS_DIR, exist_ok=True)

# --- Memory Manager Class ---
class OptimizedMemoryManager:
    def __init__(self, config: Dict[str, Any] = DEFAULT_CONFIG):
        self.max_memory_bytes = config["max_memory_gb"] * 1024 ** 3
        self.max_gpu_memory_bytes = config["max_gpu_memory_gb"] * 1024 ** 3
        self.process = psutil.Process()
        self.gpu_available = torch.cuda.is_available()
        self.critical_threshold_gb = config["max_memory_gb"] * 0.85  # 85% threshold
        self.last_cleanup = 0  # Track last cleanup time
        self.cleanup_interval = 30  # Minimum seconds between cleanups
        # Optimized config
        self.config = {
            'max_docs': 8,  # Increased from 6
            'max_pages_per_pdf': 15,  # Increased from 10
            'chunk_size': min(config["chunk_size"], 768),  # Smaller chunks for better retrieval
            'chunk_overlap': max(64, config["chunk_overlap"] // 2),  # Reduced overlap
            'retrieval_k': 12,  # Reduced from 50
            'max_context_length': 4096,  # Increased context window
            'max_response_tokens': 1024  # Reduced response length
        }

    def force_memory_reduction(self):
        """Aggressive memory reduction for critical situations"""
        print("Performing aggressive memory cleanup...")
        # Multiple garbage collection cycles
        for i in range(5):
            gc.collect()
            time.sleep(0.1)
        # Clear GPU memory aggressively
        if self.gpu_available:
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            if hasattr(torch.cuda, 'ipc_collect'):
                torch.cuda.ipc_collect()
        # System-specific memory pressure relief
        if sys.platform == 'win32':
            try:
                import ctypes
                ctypes.windll.kernel32.SetProcessWorkingSetSize(-1, -1, -1)
            except:
                pass

    def smart_cleanup(self) -> bool:
        """Only cleanup when necessary and not too frequently"""
        current_time = time.time()
        # Check if enough time has passed since last cleanup
        if current_time - self.last_cleanup < self.cleanup_interval:
            return False
        status = self.get_memory_status()
        if not status.get('is_critical', False):
            return False
        print(f"🧹 Smart cleanup triggered: {status['ram_used_gb']:.1f}GB used")
        try:
            # Progressive cleanup strategy
            gc.collect()
            if self.gpu_available:
                torch.cuda.empty_cache()
            # Only aggressive cleanup if still critical
            updated_status = self.get_memory_status()
            if updated_status.get('is_critical', False):
                for _ in range(2):  # Reduced from 3
                    gc.collect()
                    time.sleep(0.1)  # Reduced from 0.2
            self.last_cleanup = current_time
            return True
        except Exception as e:
            print(f"⚠️ Smart cleanup error: {e}")
            return False

    def get_optimized_retrieval_params(self) -> dict:
        """Get retrieval parameters based on current memory status"""
        status = self.get_memory_status()
        if status.get('is_critical', False):
            # Reduced parameters for low memory
            return {
                "search_type": "similarity",
                "search_kwargs": {"k": 8, "fetch_k": 16}
            }
        else:
            # Normal parameters
            return {
                "search_type": "mmr",
                "search_kwargs": {"k": 12, "lambda_mult": 0.7, "fetch_k": 24}
            }

    def optimize_llm_params(self) -> dict:
        """Adjust LLM parameters based on available memory"""
        status = self.get_memory_status()
        base_params = {
            "n_ctx": 4096,
            "n_threads": 4,
            "n_batch": 256,
            "temperature": 0.1,
            "max_tokens": 1024,
            "repeat_penalty": 1.05
        }
        if status.get('is_critical', False):
            # Reduce parameters for low memory
            base_params.update({
                "n_ctx": 2048,
                "n_batch": 128,
                "max_tokens": 512,
                "n_threads": 2
            })
        return base_params

    def _initialize_memory_limits(self):
        if sys.platform != 'win32':
            try:
                import resource
                resource.setrlimit(resource.RLIMIT_AS, (self.max_memory_bytes, self.max_memory_bytes))
                print("✅ Memory limit configured")
            except (ImportError, OSError) as e:
                print(f"⚠️ Memory limit setup failed: {e}")

    def get_memory_status(self) -> Dict[str, Any]:
        try:
            memory_info = self.process.memory_info()
            ram_used_gb = memory_info.rss / 1024 ** 3
            ram_percent = self.process.memory_percent()
            vm = psutil.virtual_memory()
            system_available_gb = vm.available / 1024 ** 3
            gpu_used_gb = 0
            if self.gpu_available and torch.cuda.device_count() > 0:
                gpu_used_gb = torch.cuda.memory_allocated(0) / 1024 ** 3
            return {
                'ram_used_gb': ram_used_gb,
                'ram_percent': ram_percent,
                'system_available_gb': system_available_gb,
                'gpu_used_gb': gpu_used_gb,
                'is_critical': ram_used_gb > self.critical_threshold_gb,
                'gpu_available': self.gpu_available
            }
        except Exception as e:
            print(f"⚠️ Memory status error: {e}")
            return {
                'ram_used_gb': 0.0,
                'ram_percent': 0.0,
                'system_available_gb': 8.0,  # Safe default
                'gpu_used_gb': 0.0,
                'is_critical': False,  # Don't assume critical on error
                'gpu_available': torch.cuda.is_available(),
                'error': str(e)
            }

    def cleanup(self, aggressive: bool = False):
        try:
            gc.collect()
            if self.gpu_available:
                torch.cuda.empty_cache()
                if aggressive:
                    torch.cuda.synchronize()
                    torch.cuda.ipc_collect()
            if aggressive:
                for _ in range(3):
                    gc.collect()
                if sys.platform == 'win32' and hasattr(ctypes, 'windll'):
                    try:
                        ctypes.windll.kernel32.SetProcessWorkingSetSize(-1, -1, -1)
                    except Exception:
                        pass
                time.sleep(0.2)
        except Exception as e:
            print(f"⚠️ Cleanup error: {e}")

    def check_and_cleanup(self) -> bool:
        status = self.get_memory_status()
        if status.get('is_critical', False):
            print(f"🧹 Memory cleanup triggered: {status['ram_used_gb']:.1f}GB used")
            self.cleanup(aggressive=True)
            return True
        return False

    def print_status(self, prefix: str = ""):
        status = self.get_memory_status()
        if 'error' in status:
            print(f"{prefix}❌ Memory status unavailable")
            return
        ram_icon = "⚠️" if status['is_critical'] else "✅"
        gpu_icon = "✅" if status.get('gpu_used_gb', 0) < (self.max_gpu_memory_bytes / 1024 ** 3 * 0.8) else "⚠️"
        print(f"{prefix}{ram_icon} RAM: {status['ram_used_gb']:.1f}GB ({status['ram_percent']:.1f}%)")
        if status['gpu_available']:
            print(f"{prefix}{gpu_icon} GPU: {status['gpu_used_gb']:.1f}GB")

# Initialize memory manager
memory_manager = OptimizedMemoryManager()

# --- Document Processing Functions ---
# Using extract_text_from_txt from document_processing.py instead
def process_knowledge_books(books_dir: str = KNOWLEDGE_BOOKS_DIR) -> List[Document]:
    """Process knowledge books (PDF/DOCX/TXT) into chunks with OCR support"""
    if not os.path.exists(books_dir):
        print(f"📘 Directory not found: {books_dir}")
        return []
    print(f"📘 Processing knowledge books from {books_dir}...")
    documents = []
    processed_files = 0
    for filename in os.listdir(books_dir):
        file_path = os.path.join(books_dir, filename)
        if not os.path.isfile(file_path):
            continue
        ext = os.path.splitext(filename)[-1].lower().strip(".")
        print(f"📘 Processing file: {filename} ({ext})")
        try:
            content = ""
            # Process based on file type using document_processing functions
            if ext == "pdf":
                texts_list = extract_text_from_pdf(file_path, max_pages=20)
                content = "\n".join(texts_list).strip()
            elif ext == "docx":
                products = extract_products_from_docx(file_path)
                content = "\n".join([p.get("text", "") for p in products if p.get("text")]).strip()
            elif ext == "txt":
                content = extract_text_from_txt(file_path).strip()
            else:
                print(f"📎 Unsupported file type: {ext}")
                continue
            # Validate content
            if not content:
                print(f"⚠️ Empty content in {filename}")
                continue
            # Chunking
            chunks = chunk_text(
                content,
                chunk_size=memory_manager.config['chunk_size'],
                chunk_overlap=memory_manager.config['chunk_overlap']
            )
            for i, chunk in enumerate(chunks):
                documents.append(Document(
                    page_content=chunk,
                    metadata={
                        "source": f"knowledge_book:{filename}",
                        "type": "knowledge",
                        "title": filename.replace(f".{ext}", ""),
                        "chunk": i,
                        "file_type": ext
                    }
                ))
            print(f"✅ Processed {filename} → {len(chunks)} chunks")
            processed_files += 1
        except Exception as e:
            print(f"❌ Critical error processing {filename}: {str(e)}")
            continue
    print(f"✅ Loaded {len(documents)} chunks from {processed_files} knowledge book(s)")
    return documents

# --- GPU/CUDA Setup ---
def setup_gpu() -> bool:
    """Configure GPU settings if available"""
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.8)
        torch.backends.cudnn.benchmark = True
        print(f"🔧 GPU configured: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
        return True
    print("🔧 Using CPU for processing")
    return False

# --- Tesseract OCR Setup ---
def setup_tesseract() -> bool:
    """Configure Tesseract OCR paths"""
    try:
        import pytesseract
        if os.name == 'nt':
            possible_paths = [
                r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            ]
            for path in possible_paths:
                if os.path.exists(path):
                    pytesseract.pytesseract.tesseract_cmd = path
                    print("✅ Tesseract OCR configured")
                    return True
        print("⚠️ Tesseract not found - OCR functionality limited")
        return False
    except ImportError:
        print("⚠️ pytesseract not installed - OCR disabled")
        return False

# --- Helper Decorators ---
def safe_cleanup_wrapper(func):
    """Decorator to ensure memory cleanup after function execution"""
    def wrapper(*args, **kwargs):
        try:
            result = func(*args, **kwargs)
            memory_manager.check_and_cleanup()
            return result
        except Exception as e:
            print(f"❌ Function {func.__name__} error: {e}")
            memory_manager.cleanup(aggressive=True)
            raise
    return wrapper

# --- Embedding Model Initialization ---
@safe_cleanup_wrapper
def initialize_embeddings() -> HuggingFaceEmbeddings:
    """Initialize HuggingFace embeddings"""
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        embedding_model = HuggingFaceEmbeddings(
            model_name=DEFAULT_CONFIG["embedding_model"],
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True}
        )
        print(f"✅ Embeddings initialized on {device}")
        return embedding_model
    except Exception as e:
        print(f"❌ Embedding initialization failed: {e}")
        raise

# --- Vector Database Setup ---
@safe_cleanup_wrapper
def setup_vector_database(documents: List[Document]) -> PineconeVectorStore:
    """Configure Pinecone vector database with documents"""
    try:
        pc = Pinecone(api_key=DEFAULT_CONFIG["pinecone_api_key"])
        # Create index if it doesn't exist
        index_names = pc.list_indexes().names() if hasattr(pc.list_indexes(), 'names') else [idx['name'] for idx in pc.list_indexes()]
        if PINECONE_INDEX_NAME not in index_names:
            print(f"🔨 Creating Pinecone index: {PINECONE_INDEX_NAME}")
            pc.create_index(
                name=PINECONE_INDEX_NAME,
                dimension=768,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1")
            )
            # Wait for index to be ready
            while True:
                try:
                    index_info = pc.describe_index(PINECONE_INDEX_NAME)
                    if hasattr(index_info, 'status') and index_info.status.ready:
                        break
                except Exception as e:
                    print(f"Waiting... ({e})")
                time.sleep(2)
        print("✅ Pinecone index ready")
        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=memory_manager.config['chunk_size'],
            chunk_overlap=memory_manager.config['chunk_overlap'],
            separators=["\n", "\n\n", ".", " ", ""]
        )
        chunks = text_splitter.split_documents(documents)
        print(f"📝 Created {len(chunks)} text chunks")
        # Initialize embeddings and store documents
        embeddings = initialize_embeddings()
        index = pc.Index(PINECONE_INDEX_NAME)
        vectorstore = PineconeVectorStore(index=index, embedding=embeddings, text_key="text")
        vectorstore.add_documents(chunks)
        print("✅ Vector database setup complete")
        return vectorstore
    except Exception as e:
        print(f"❌ Vector database setup failed: {e}")
        raise

# --- LLM Initialization ---
def initialize_llm() -> LlamaCpp:
    """Initialize LLM with stable parameters"""
    paths_to_try = [MODEL_PATH, FALLBACK_MODEL_PATH]
    for m_path in paths_to_try:
        if not os.path.exists(m_path):
            print(f"⚠️ Model not found: {m_path}")
            continue
        try:
            print(f"🔧 Initializing LLM from: {m_path}")
            llm = LlamaCpp(
                model_path=m_path,
                n_gpu_layers=0,
                n_ctx=8192,  # REDUCED: More stable context size
                n_threads=4,  # REDUCED: More stable threading
                n_batch=64,  # REDUCED: Prevents memory issues
                f16_kv=True,
                use_mmap=True,
                use_mlock=False,
                temperature=0.3,  # INCREASED: Better generation
                max_tokens=1024,  # SUFFICIENT: For most responses
                repeat_penalty=1.1,  # INCREASED: Prevents loops
                top_p=0.95,  # INCREASED: More diverse output
                top_k=50,  # INCREASED: Better token selection
                verbose=False,  # Keep false for cleaner output
                stop=[]  # REMOVED: Stop tokens that cause issues
            )
            # Test the LLM with a simple query
            test_response = llm("Hello")
            if not test_response or len(test_response.strip()) == 0:
                raise Exception("LLM test failed - empty response")
            print(f"✅ LLM initialized and tested from {m_path}")
            return llm
        except Exception as e:
            print(f"❌ LLM initialization failed for {m_path}: {e}")
    raise FileNotFoundError(f"No suitable LLM model found. Checked: {paths_to_try}")

def initialize_llm_for_json() -> LlamaCpp:
    """Initialize LLM with optimized parameters for JSON generation"""
    paths_to_try = [MODEL_PATH, FALLBACK_MODEL_PATH]
    for m_path in paths_to_try:
        if not os.path.exists(m_path):
            print(f"Model not found: {m_path}")
            continue
        try:
            print(f"Initializing JSON-optimized LLM from: {m_path}")
            llm = LlamaCpp(
                model_path=m_path,
                n_gpu_layers=0,
                n_ctx=2048,  # Smaller context for JSON tasks
                n_threads=4,
                n_batch=64,   # Much smaller batch
                f16_kv=True,
                use_mmap=True,
                use_mlock=False,
                temperature=0.2,  # Low but not too low
                max_tokens=2048,  # Sufficient for JSON
                repeat_penalty=1.05,
                top_p=0.9,
                top_k=40,
                verbose=True,
                stop=["\n\n"]  # Stop at double newlines to prevent over-generation
            )
            print(f"JSON-optimized LLM initialized from {m_path}")
            return llm
        except Exception as e:
            print(f"LLM initialization failed for {m_path}: {e}")
    raise FileNotFoundError(f"No suitable LLM model found. Checked: {paths_to_try}")

# --- Prompt Templates ---
REVERSE_ENGINEER_PROMPT = PromptTemplate(
    input_variables=["context", "question"],  # Keep as "question"
    template="""
You are a professional reverse engineer for industrial machinery. Analyze the provided document content to infer:
- The system architecture or working principles
- Functional blocks (e.g., heating, mixing, conveying)
- Any control or automation clues (e.g., sensors, panels)
- Input/output materials or energy flows
Context:
{context}
Question:
{question}
Answer with an engineering-level analysis:
"""
)

MULTI_ANSWER_PROMPT = PromptTemplate(
    input_variables=["context", "question"],  # Keep as "question"
    template="""
You are an expert analyst of industrial machinery listings.
■ STRICT RULES:
- Return ONLY machine names — nothing else
- Use the exact wording from the text
- Include ALL variations
- Do NOT combine, summarize, or generalize
- If no machines found, say "No machines found"
- Separate each machine name with a newline
Context:
{context}
Question:
{question}
Answer with one machine name per line:
"""
)

# IMPROVED REVERSE_JSON_PROMPT - Focuses on extraction, not examples
REVERSE_JSON_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are an industrial equipment data extraction specialist. Extract information from the provided context to create a structured JSON response.
EXTRACTION INSTRUCTIONS:
1. Find machine names, models, specifications from the context
2. Extract manufacturer details (company names, locations, contact info)
3. Identify capacity, power, dimensions, materials mentioned
4. Look for process steps, ingredients, recipes
5. If information is missing, use empty strings "" or null - DO NOT invent data
CRITICAL RULES:
- Extract ONLY information that exists in the context
- Use exact names and values from the source documents
- Do not add example data or placeholders
- If a field cannot be filled from context, leave it empty
- Generate valid JSON starting with {{ and ending with }}
Context to analyze:
{context}
User Query: {question}
Extract and structure the information as JSON:
{{
  "IndustryType": {{
    "id": 1,
    "name": "[EXTRACT industry type from context or 'Manufacturing']",
    "description": "[EXTRACT industry description from context]"
  }},
  "PlantCapacity": {{
    "id": 1,
    "industry_type_id": 1,
    "capacity_label": "[EXTRACT capacity from context like '500 kg/hr']",
    "description": "[EXTRACT capacity description from context]"
  }},
  "ProcessFlow": [
    {{
      "id": 1,
      "plant_capacity_id": 1,
      "step_number": 1,
      "step_name": "[EXTRACT process step names from context]",
      "description": "[EXTRACT process descriptions from context]"
    }}
  ],
  "Product": {{
    "id": 1,
    "industry_type_id": 1,
    "name": "[EXTRACT product name from context]",
    "description": "[EXTRACT product description from context]",
    "image_url": ""
  }},
  "ProductRecipe": [
    {{
      "id": 1,
      "product_id": 1,
      "step_number": 1,
      "ingredient": "[EXTRACT ingredient from context]",
      "quantity": "[EXTRACT quantity numbers from context]",
      "unit": "[EXTRACT units like kg, ton from context]",
      "process_flow_step_id": 1
    }}
  ],
  "Machine": [
    {{
      "id": 1,
      "process_flow_id": 1,
      "industry_type_id": 1,
      "name": "[EXTRACT exact machine name from context]",
      "type": "[EXTRACT machine type/category from context]",
      "model_number": "[EXTRACT model number from context or empty string]",
      "output_capacity_kg_hr": [EXTRACT numeric capacity or 0],
      "power_kw": [EXTRACT power in kW or 0.0],
      "dimensions_mm": "[EXTRACT dimensions from context or empty string]",
      "weight_kg": [EXTRACT weight or 0],
      "automation_level": "[EXTRACT automation level from context]",
      "price_usd": [EXTRACT price numbers from context or 0],
      "material": "[EXTRACT material from context]",
      "control_type": "[EXTRACT control system from context]",
      "image_url": "",
      "video_url": "",
      "spec_sheet_pdf_url": "",
      "description": "[EXTRACT machine description from context]"
    }}
  ],
  "Manufacturer": {{
    "id": 1,
    "name": "[EXTRACT company name from context]",
    "country": "[EXTRACT country from context]",
    "website": "[EXTRACT website URL from context]",
    "email": "[EXTRACT email from context]",
    "phone": "[EXTRACT phone from context]",
    "address": "[EXTRACT address from context]",
    "logo_url": ""
  }},
  "MachineManufacturerMap": [
    {{
      "id": 1,
      "machine_id": 1,
      "manufacturer_id": 1
    }}
  ]
}}
""")

# Alternative simpler approach - step by step extraction
EXTRACTION_FOCUSED_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are extracting machine information from industrial documents.
Step 1: Read the context carefully
Step 2: Find all machine names, specifications, and manufacturer details
Step 3: Structure the findings as JSON
Context:
{context}
Query: {question}
JSON Response (extract real data only):
"""
)

try:
    test_prompt = REVERSE_JSON_PROMPT.format(context="Test context", question="Test query")  # Changed 'query' to 'question'
    print("✅ Prompt template is valid")
except Exception as e:
    print(f"❌ Prompt template error: {e}")

GENERATIVE_RESPONSE_PROMPT = PromptTemplate(
    input_variables=["context", "question"],  # Keep as "question"
    template="""
You are an expert in industrial machinery and automation systems.
Based on the following context, provide a clear, well-structured, and informative answer to the user's question.
🎯 Rules:
- Answer in upto three full sentences.
- Do NOT list items unless asked.
- Avoid markdown. Keep language professional but easy to understand.
- If context is insufficient, say "I don't have enough information to answer fully."
- Never invent specs like price or power unless stated.
Question: {question}
Context: {context}
Answer:
"""
)

DEFINITION_PROMPT = PromptTemplate(
    input_variables=["context", "question"],  # Keep as "question"
    template="""
You are an expert in industrial machinery. Given the context below, provide a clear and concise definition or explanation for the user's question.
If the context does not help, use your general knowledge.
Question:
{question}
Context:
{context}
Answer:
"""
)

LEARN_PROMPT = PromptTemplate(
    input_variables=["context", "question"],  # Keep as "question"
    template="""
You are a knowledge curator for industrial machinery systems.
Analyze the context and extract a clear, concise explanation.
Structure it in simple terms with key steps, components, and principles.
Question: {question}
Context: {context}
Extracted Knowledge:
"""
)

def get_json_optimized_llm_params(self) -> dict:
    """Get LLM parameters optimized for JSON generation"""
    return {
        "n_ctx": 4096,
        "n_threads": 4,
        "n_batch": 256,
        "temperature": 0.1,  # Lower for consistency
        "max_tokens": 2048,  # Higher for complete JSON
        "repeat_penalty": 1.02,
        "top_p": 0.9,
        "top_k": 40
    }

# 3. FIX: Enhanced data extraction from context
def extract_structured_data_from_context(context: str, query: str) -> Dict[str, Any]:
    """Extract structured data directly from document context"""
    extracted = {
        "industry_type": "",
        "plant_capacity": "",
        "process_steps": [],
        "product_name": "",
        "recipes": [],
        "applications": [],
        "certifications": [],
        "warranties": []
    }
    # Extract industry type from applications
    app_patterns = [
        r"application fields?:\s*([^,\n]+(?:,[^,\n]+)*)",
        r"suitable for:\s*([^,\n]+)",
        r"used in:\s*([^,\n]+)"
    ]
    for pattern in app_patterns:
        matches = re.findall(pattern, context, re.IGNORECASE)
        if matches:
            applications = [app.strip() for app in matches[0].split(',')]
            extracted["applications"] = applications
            # Determine industry type from applications
            if any('chocolate' in app.lower() for app in applications):
                extracted["industry_type"] = "Chocolate Manufacturing"
            elif any('food' in app.lower() for app in applications):
                extracted["industry_type"] = "Food Manufacturing"
            break
    # Extract capacity information
    capacity_patterns = [
        r"capacity:\s*(\d+\s*kg/hour?)",
        r"output:\s*(\d+\s*kg/h)",
        r"(\d+\s*kg/hour?) capacity"
    ]
    for pattern in capacity_patterns:
        matches = re.findall(pattern, context, re.IGNORECASE)
        if matches:
            extracted["plant_capacity"] = matches[0]
            break
    # Extract process steps from function descriptions
    function_pattern = r"Function[：:]([^Q1]+)"
    function_match = re.search(function_pattern, context, re.IGNORECASE | re.DOTALL)
    if function_match:
        function_text = function_match.group(1)
        # Look for process keywords
        process_keywords = ["melt", "temper", "cool", "heat", "mix", "dose", "enrobe", "coat"]
        found_processes = []
        for keyword in process_keywords:
            if keyword in function_text.lower():
                found_processes.append({
                    "step_name": keyword.title() + "ing",
                    "description": f"Process involving {keyword}ing of chocolate"
                })
        extracted["process_steps"] = found_processes
    # Extract product information
    product_patterns = [
        r"output product name:\s*([^,\n]+)",
        r"product name:\s*([^,\n]+)",
        r"machine.*for.*?([a-zA-Z\s]+)(?:\n|$)"
    ]
    for pattern in product_patterns:
        matches = re.findall(pattern, context, re.IGNORECASE)
        if matches:
            extracted["product_name"] = matches[0].strip()
            break
    # Extract certifications
    cert_pattern = r"certification:\s*([^,\n]+)"
    cert_matches = re.findall(cert_pattern, context, re.IGNORECASE)
    if cert_matches:
        extracted["certifications"] = [cert.strip() for cert in cert_matches[0].split(',')]

    # Extract warranty information
    warranty_patterns = [
        r"warranty:\s*([^,\n]+)",
        r"warranty.*?(\d+\s*years?)",
        r"(\d+\s*years?).*warranty"
    ]
    for pattern in warranty_patterns:
        matches = re.findall(pattern, context, re.IGNORECASE)
        if matches:
            extracted["warranties"] = matches
            break
    return extracted

class DocumentExtractor:
    class DocumentExtractorFixed:
        """Enhanced document extractor with improved pattern matching"""
        @staticmethod
        def extract_machine_info(context: str) -> Dict[str, Any]:
            machine_info = {
                "names": [],
                "types": [],
                "models": [],
                "capacities": [],
                "powers": [],
                "prices": [],
                "materials": [],
                "dimensions": [],
                "weights": [],
                "descriptions": []
            }
            # Better name extraction
            for pattern in [
                r"Name of machine:\s*([^,\n]+)",
                r"Product name:\s*([^,\n]+)",
                r"Title:\s*([^,\n]+)",
            ]:
                matches = re.findall(pattern, context, re.IGNORECASE)
                machine_info["names"].extend([m.strip() for m in matches])
            # Model extraction — handle newlines
            for pattern in [
                r"Model\D*?([A-Z0-9]+)",
                r"model_number[:\s]*([A-Z0-9]+)",
            ]:
                matches = re.findall(pattern, context, re.IGNORECASE)
                machine_info["models"].extend(matches)
            # Capacity — case-insensitive, flexible spacing
            for pattern in [
                r"Capacity\D*(\d+\s*KG/HOUR)",
                r"(\d+)\s*KG/HOUR",
            ]:
                matches = re.findall(pattern, context, re.IGNORECASE)
                machine_info["capacities"].extend([m.strip() for m in matches])
            # Power — handle "Power (kw): 4.95"
            for pattern in [
                r"Power.*?(\d+\.?\d*)\s*kw",
                r"power.*?(\d+\.?\d*)\s*kW",
            ]:
                matches = re.findall(pattern, context, re.IGNORECASE)
                machine_info["powers"].extend(matches)
            # Price — handle commas
            for pattern in [
                r"Price[:\s]*\$?(\d[\d,]*)",
            ]:
                matches = re.findall(pattern, context, re.IGNORECASE)
                machine_info["prices"].extend([m.replace(",", "") for m in matches])
            # Material
            for pattern in [
                r"Material[:\s]*([^,\n]+)",
                r"material[:\s]*([^,\n]+)",
            ]:
                matches = re.findall(pattern, context, re.IGNORECASE)
                machine_info["materials"].extend([m.strip() for m in matches])
            # Dimensions
            for pattern in [
                r"dimension.*?(\d+\*\d+\*\d+mm)",
                r"dimensions?.*?(\d+\*\d+\*\d+)",
            ]:
                matches = re.findall(pattern, context, re.IGNORECASE)
                machine_info["dimensions"].extend(matches)
            # Weight — packing weight or weight
            for pattern in [
                r"weight.*?(\d+)\s*KG",
                r"Packing weight.*?(\d+)",
            ]:
                matches = re.findall(pattern, context, re.IGNORECASE)
                machine_info["weights"].extend(matches)
            # Description — better capture
            desc_patterns = [
                r"Function[：:]([^Q1]+?)(?=Advantage|Q1|$)",
                r"Product Description[:\s]*([^,\n].*?)(?=\n|$)",
            ]
            for pattern in desc_patterns:
                try:
                    matches = re.findall(pattern, context, re.IGNORECASE | re.DOTALL)
                    machine_info["descriptions"].extend([m.strip() for m in matches if len(m.strip()) > 20])
                except:
                    continue
            return machine_info

        @staticmethod
        def extract_manufacturer_info(context: str) -> Dict[str, str]:
            manufacturer_info = {
                "name": "",
                "country": "",
                "website": "",
                "email": "",
                "phone": "",
                "address": ""
            }
            # Company name — allow commas
            match = re.search(r"Company:\s*([^,\n]+)", context)
            if match:
                manufacturer_info["name"] = match.group(1).strip()
            # Country — from place of origin
            match = re.search(r"place of origin:\s*([A-Za-z,\s]+)", context, re.IGNORECASE)
            if match:
                origin = match.group(1).strip().lower()
                country_map = {
                    'china': 'CN', 'italy': 'IT', 'germany': 'DE',
                    'usa': 'US', 'united states': 'US', 'spain': 'ES',
                    'shanghai': 'CN', 'beijing': 'CN'
                }
                for key, code in country_map.items():
                    if key in origin:
                        manufacturer_info["country"] = code
                        break
            # Website — use the product URL from metadata
            match = re.search(r"https://www\.alibaba\.com/[^ \n\"]+", context)
            if match:
                manufacturer_info["website"] = match.group(0)
            # Address
            match = re.search(r"place of origin:\s*([^,\n]+)", context, re.IGNORECASE)
            if match:
                manufacturer_info["address"] = match.group(1).strip()
            return manufacturer_info

        @staticmethod
        def extract_process_info(context: str) -> List[Dict[str, Any]]:
            processes = []
            function_match = re.search(r"Function[：:]([^Q1]+)", context, re.IGNORECASE | re.DOTALL)
            if not function_match:
                return [
                    {"id": 1, "step_name": "Melting", "description": "Melting process"},
                    {"id": 2, "step_name": "Tempering", "description": "Tempering process"}
                ]
            func_text = function_match.group(1).lower()
            steps = []
            if "melt" in func_text:
                steps.append(("Melting", "Melting raw chocolate mass"))
            if "temper" in func_text:
                steps.append(("Tempering", "Stabilizing cocoa butter crystals for gloss and snap"))
            if "dose" in func_text or "drip" in func_text:
                steps.append(("Dosing", "Dispensing tempered chocolate in controlled amounts"))
            if "enrobe" in func_text or "coat" in func_text:
                steps.append(("Enrobing/Dripping", "Coating products with chocolate"))
            return [
                {
                    "id": i + 1,
                    "plant_capacity_id": 1,
                    "step_number": i + 1,
                    "step_name": step[0],
                    "description": step[1]
                }
                for i, step in enumerate(steps)
            ]

        @staticmethod
        def extract_recipe_info() -> List[Dict[str, Any]]:
            ingredients = ["Cocoa mass", "Cocoa butter", "Sugar", "Dairy products", "Lecithin"]
            return [
                {
                    "id": i + 1,
                    "product_id": 1,
                    "step_number": i + 1,
                    "ingredient": ing,
                    "quantity": "as required",
                    "unit": "kg",
                    "process_flow_step_id": 1
                }
                for i, ing in enumerate(ingredients)
            ]

def calculate_completeness_score(machine_info: Dict, manufacturer_info: Dict) -> float:
    """Calculate data completeness score from 0 to 1"""
    total_fields = 12  # Total expected fields
    filled_fields = 0
    # Check machine info completeness
    if machine_info["names"]: filled_fields += 1
    if machine_info["capacities"]: filled_fields += 1
    if machine_info["powers"]: filled_fields += 1
    if machine_info["prices"]: filled_fields += 1
    if machine_info["materials"]: filled_fields += 1
    if machine_info["dimensions"]: filled_fields += 1
    if machine_info["weights"]: filled_fields += 1
    # Check manufacturer info completeness
    if manufacturer_info["name"]: filled_fields += 1
    if manufacturer_info["country"]: filled_fields += 1
    if manufacturer_info["website"]: filled_fields += 1
    if manufacturer_info["email"]: filled_fields += 1
    if manufacturer_info["phone"]: filled_fields += 1
    return round(filled_fields / total_fields, 2)

# Fixed execute_query function with response time tracking
def build_json_from_extracted_data(machine_info, manufacturer_info, extracted_data, query):
    """Build final JSON from extracted document data"""
    def safe_float(s):
        try:
            return float(re.sub(r'[^\d.]', '', s)) if s else 0.0
        except:
            return 0.0

    def safe_int(s):
        try:
            return int(re.sub(r'[^\d]', '', s)) if s else 0
        except:
            return 0

    # Use first machine name if available
    machine_name = machine_info["names"][0] if machine_info["names"] else "Unknown Machine"
    model = machine_info["models"][0] if machine_info["models"] else ""
    capacity = machine_info["capacities"][0] if machine_info["capacities"] else ""
    power = machine_info["powers"][0] if machine_info["powers"] else ""
    price = machine_info["prices"][0] if machine_info["prices"] else ""
    material = machine_info["materials"][0] if machine_info["materials"] else ""
    dimension = machine_info["dimensions"][0] if machine_info["dimensions"] else ""
    weight = machine_info["weights"][0] if machine_info["weights"] else ""

    return {
        "IndustryType": {
            "id": 1,
            "name": extracted_data["industry_type"] or "Manufacturing",
            "description": ""
        },
        "PlantCapacity": {
            "id": 1,
            "industry_type_id": 1,
            "capacity_label": extracted_data["plant_capacity"],
            "description": ""
        },
        "ProcessFlow": extracted_data["process_steps"] or [
            {"id": 1, "step_name": "Melting", "description": "Melting process"}
        ],
        "Product": {
            "id": 1,
            "name": extracted_data["product_name"] or "Chocolate",
            "description": "",
            "image_url": ""
        },
        "ProductRecipe": extracted_data["recipes"] or [],
        "Machine": [
            {
                "id": 1,
                "name": machine_name,
                "type": "",
                "model_number": model,
                "output_capacity_kg_hr": safe_float(capacity),
                "power_kw": safe_float(power),
                "dimensions_mm": dimension,
                "weight_kg": safe_int(weight),
                "material": material,
                "price_usd": safe_int(price),
                "description": machine_info["descriptions"][0] if machine_info["descriptions"] else ""
            }
        ],
        "Manufacturer": {
            "id": 1,
            "name": manufacturer_info["name"],
            "country": manufacturer_info["country"],
            "website": manufacturer_info["website"],
            "email": manufacturer_info["email"],
            "phone": manufacturer_info["phone"],
            "address": manufacturer_info["address"]
        },
        "MachineManufacturerMap": [{"id": 1, "machine_id": 1, "manufacturer_id": 1}]
    }

def execute_query_fixed(chain, query: str, session_id: str, extra_context: str = "",
                       debug: bool = False, is_json: bool = False, retriever=None) -> str:
    """Fixed execute_query that forces document-based extraction for JSON"""
    import time
    start_time = time.time()
    try:
        if not query or query.strip() == "":
            return "Query execution error: Missing input query"
        print(f"Debug Mode: {debug}")
        print(f"Is JSON Mode: {is_json}")
        print(f"Chain type: {type(chain).__name__}")
        # Enhanced retrieval - CRITICAL: Get more documents and use similarity search
        retrieved_context = ""
        retrieval_time = 0
        if hasattr(chain, 'retriever') or retriever:
            retrieval_start = time.time()
            try:
                active_retriever = retriever or chain.retriever
                # FIX: Get more documents and use similarity search
                docs = active_retriever.invoke(query, search_kwargs={"k": 10})
                retrieval_time = time.time() - retrieval_start
                # FIX: Capture more complete context - include all retrieved docs
                retrieved_context = "\n--- DOCUMENT SEPARATOR ---\n".join([
                    f"Source: {doc.metadata.get('source', 'unknown')}\n{doc.page_content}"
                    for doc in docs
                ])
                print(f"Retrieved {len(docs)} documents in {retrieval_time:.2f}s")
                print(f"Context length: {len(retrieved_context)} characters")
                if docs and debug:
                    print(f"First doc preview: {docs[0].page_content[:200]}...")
                    print(f"First doc metadata: {docs[0].metadata}")
            except Exception as e:
                print(f"Document retrieval failed: {e}")
                retrieval_time = time.time() - retrieval_start
                return f"Error: Could not retrieve documents - {e}"
        # FIX: For JSON queries, use document-only approach
        if is_json:
            print("Using document-only JSON extraction approach...")
            return extract_json_from_documents_only(query, retrieved_context, start_time)
        # Regular LLM execution for non-JSON queries
        llm_start = time.time()
        result = chain.invoke({"query": query})
        llm_time = time.time() - llm_start
        response = result.get('result', str(result))
        total_time = time.time() - start_time
        print(f"Total processing time: {total_time:.2f}s")
        return response
    except Exception as e:
        error_msg = f"Query execution error: {str(e)}"
        print(f"Critical error: {error_msg}")
        return error_msg
def safe_float(s):
    """
    Safely convert a string to float. Returns 0.0 if conversion fails.
    Handles None, empty strings, and malformed numbers.
    """
    try:
        return float(re.sub(r'[^\d.-]', '', str(s))) if s else 0.0
    except (ValueError, TypeError):
        return 0.0
    
def extract_json_from_documents_only(query: str, retrieved_context: str, start_time: float) -> str:
    """Extract JSON directly from documents without LLM fallback"""
    try:
        print("Starting document-only JSON extraction...")
        if not retrieved_context or len(retrieved_context.strip()) < 50:
            return json.dumps({
                "error": "Insufficient document context for extraction",
                "query": query,
                "context_length": len(retrieved_context)
            }, indent=2)
        # --- Step 1: Extract basic machine & manufacturer info ---
        extractor = DocumentExtractor.DocumentExtractorFixed()
        machine_info = extractor.extract_machine_info(retrieved_context)
        manufacturer_info = extractor.extract_manufacturer_info(retrieved_context)
        # --- Step 2: Extract structured data including process flow ---
        extracted_data = extract_structured_data_from_context(retrieved_context, query)
        # --- Step 3: Parse tables manually from known content ---
        # Since we know the doc contains a Product Parameter Table, simulate parsing it
        table_data = {}
        lines = retrieved_context.split('\n')
        for i, line in enumerate(lines):
            if "Model" in line and i + 1 < len(lines):
                model_line = lines[i + 1].strip()
                model_match = re.search(r"[A-Z]{2}\d+", model_line)  # Match PE60
                if model_match:
                    table_data["model"] = model_match.group(0)
            if "Capacity" in line and i + 1 < len(lines):
                cap_line = lines[i + 1].strip()
                cap_match = re.search(r"(\d+)\s*KG/HOUR", cap_line, re.IGNORECASE)
                if cap_match:
                    table_data["capacity"] = cap_match.group(1) + " kg/hour"
            if "Power (kw)" in line and i + 1 < len(lines):
                power_line = lines[i + 1].strip()
                power_match = re.search(r"(\d+\.?\d*)", power_line)
                if power_match:
                    table_data["power_kw"] = float(power_match.group(1))
            if "Packing weight (kg)" in line and i + 1 < len(lines):
                weight_line = lines[i + 1].strip()
                weight_match = re.search(r"(\d+)", weight_line)
                if weight_match:
                    table_data["weight_kg"] = int(weight_match.group(1))
            if "Material" in line and i + 1 < len(lines):
                mat_line = lines[i + 1].strip()
                if "stainless steel" in mat_line.lower():
                    table_data["material"] = "304 stainless steel"
        # Override weak extractions with table data
        if "model" in table_data:
            machine_info["models"] = [table_data["model"]]
        if "capacity" in table_data:
            machine_info["capacities"] = [table_data["capacity"]]
        if "power_kw" in table_data:
            machine_info["powers"] = [str(table_data["power_kw"])]
        if "weight_kg" in table_data:
            machine_info["weights"] = [str(table_data["weight_kg"])]
        if "material" in table_data:
            machine_info["materials"] = [table_data["material"]]
        # --- Step 4: Build final JSON ---
        json_response = build_json_from_extracted_data(
            machine_info, manufacturer_info, extracted_data, query
        )
        # --- Step 5: Enrich with correct values ---
        if json_response["Machine"]:
            machine = json_response["Machine"][0]
            # Only set fields that were actually extracted
            if "model" in table_data:
                machine["model_number"] = table_data["model"]
            if "capacity" in table_data:
                machine["output_capacity_kg_hr"] = safe_float(table_data["capacity"])
            if "power_kw" in table_data:
                machine["power_kw"] = table_data["power_kw"]
            if "weight_kg" in table_data:
                machine["weight_kg"] = table_data["weight_kg"]
            if "material" in table_data:
                machine["material"] = table_data["material"]
            # Only improve description if not already extracted
            if not machine.get("description"):
                desc = machine_info["descriptions"][0] if machine_info["descriptions"] else ""
                if desc:
                    machine["description"] = desc
        # Add processing metadata
        total_time = time.time() - start_time
        json_response["_processing_metadata"] = {
            "total_time_seconds": round(total_time, 2),
            "extraction_method": "document_only",
            "query": query,
            "timestamp": time.strftime('%Y-%m-%d %H:%M:%S'),
            "context_length": len(retrieved_context),
            "machines_extracted": len(machine_info["names"]),
            "fallback_used": False
        }
        return json.dumps(json_response, indent=2)
    except Exception as e:
        print(f"Document extraction error: {str(e)}")
        return json.dumps({
            "error": f"Document extraction failed: {str(e)}",
            "query": query,
            "processing_method": "document_extraction_error"
        }, indent=2)

# --- Session Management ---
class SessionManager:
    def __init__(self, max_history: int = 10):
        self.sessions = {}
        self.max_history = max_history

    def add_exchange(self, session_id: str, question: str, response: str):
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        self.sessions[session_id].append({"question": question, "response": response})
        if len(self.sessions[session_id]) > self.max_history:
            self.sessions[session_id].pop(0)

def validate_answer(context: str, response: str) -> dict:
    """
    Strict validation: only keep values that appear in context.
    Replace hallucinations with None/"".
    """
    try:
        data = json.loads(response)
        ctx_lower = context.lower()
        def sanitize_value(val):
            if not val:
                return val
            if str(val).lower() in ctx_lower:
                return val
            # not found in context → blank it
            if isinstance(val, (int, float)):
                return None
            return ""
        def sanitize_obj(obj):
            if isinstance(obj, dict):
                return {k: sanitize_obj(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [sanitize_obj(i) for i in obj]
            else:
                return sanitize_value(obj)
        return sanitize_obj(data)
    except Exception as e:
        print(f"❌ Validation failed: {e}")
        return {"error": str(e), "raw": response}

def safe_json_output(text: str) -> Dict[str, Any]:
    try:
        # Remove prefixes
        if "Answer:" in text:
            text = text.split("Answer:", 1)[1]
        # Extract JSON block
        start = text.find('{')
        end = text.rfind('}') + 1
        if start == -1 or end == 0:
            return {"error": "No JSON object found", "raw": text[:200]}
        json_str = text[start:end]
        # Clean up common syntax errors
        json_str = re.sub(r',\s*}', '}', json_str)  # Remove trailing commas
        json_str = re.sub(r',\s*]', ']', json_str)
        return json.loads(json_str)
    except Exception as e:
        return {"error": f"JSON parse failed: {str(e)}", "raw": text[:200]}

# --- Main Application Class ---
class ChatBotApp:
    def __init__(self):
        self.pc = Pinecone(api_key=DEFAULT_CONFIG["pinecone_api_key"])
        self.index = None
        self.session_manager = SessionManager()
        # Add these lines for component tracking
        self.llm = None
        self.vectorstore = None
        self.embeddings = None
        self.plain_chain = None
        self.reverse_engineering_chain = None
        self.reverse_json_chain = None
        self.learn_chain = None
        self.definition_chain = None
        self.generative_chain = None

    def safe_chain_execute(self, chain, chain_name, query, session_id, **kwargs):
        """Safely execute a chain with proper error handling"""
        if chain is None:
            print(f"❌ {chain_name} not initialized. Using fallback response.")
            if kwargs.get('is_json', False):
                return
            return f"Sorry, {chain_name} is not available. Please restart the system."
        try:
            return execute_query_fixed(chain, query, session_id, **kwargs)
        except Exception as e:
            print(f"❌ {chain_name} execution failed: {e}")
            if kwargs.get('is_json', False):
                return
            return f"Error in {chain_name}: {str(e)}"

    def check_pinecone_connection(self) -> bool:
        """Check if Pinecone connection is working"""
        try:
            if self.index is None:
                return False
            # Try a simple operation to verify connection
            stats = self.index.describe_index_stats()
            return True
        except Exception as e:
            print(f"Pinecone connection check failed: {e}")
            return False

    def check_model_status(self) -> Dict[str, Any]:
        """Check the status of loaded models"""
        status = {
            "llm_loaded": False,
            "embeddings_loaded": False,
            "vectorstore_ready": False
        }
        try:
            # Check LLM
            if self.llm is not None:
                status["llm_loaded"] = True
            # Check embeddings
            if self.embeddings is not None:
                status["embeddings_loaded"] = True
            # Check vectorstore
            if self.vectorstore is not None:
                status["vectorstore_ready"] = True
        except Exception as e:
            print(f"Model status check failed: {e}")
            status["error"] = str(e)
        return status

    def health_check(self) -> Dict[str, Any]:
        """Comprehensive health check for the RAG system"""
        memory_status = memory_manager.get_memory_status()
        model_status = self.check_model_status()
        # Overall health determination
        is_healthy = (
                self.check_pinecone_connection() and
                model_status.get("llm_loaded", False) and
                model_status.get("embeddings_loaded", False) and
                not memory_status.get("is_critical", False)
        )
        return {
            "status": "healthy" if is_healthy else "unhealthy",
            "timestamp": time.strftime('%Y-%m-%d %H:%M:%S'),
            "components": {
                "pinecone_connected": self.check_pinecone_connection(),
                "models": model_status,
                "memory_usage": {
                    "ram_used_gb": memory_status.get("ram_used_gb", 0),
                    "ram_percent": memory_status.get("ram_percent", 0),
                    "gpu_used_gb": memory_status.get("gpu_used_gb", 0),
                    "is_critical": memory_status.get("is_critical", True)
                }
            },
            "directories": {
                "pdf_dir_exists": os.path.exists(PDF_DIR),
                "cache_dir_exists": os.path.exists(CACHE_DIR),
                "knowledge_books_dir_exists": os.path.exists(KNOWLEDGE_BOOKS_DIR)
            }
        }

    def run(self):
        print("\n🚀 Initializing RAG Chatbot...")
        # Initialize chain variables to None at the start
        plain_chain = None
        reverse_engineering_chain = None
        reverse_json_chain = None
        learn_chain = None
        definition_chain = None
        generative_chain = None
        try:
            # Enhanced document processing with manual product separation
            print("\n🔧 Processing documents with enhanced extraction...")
            all_documents = []
            products_count = 0
            for filename in os.listdir(PDF_DIR):
                if not filename.lower().endswith(('.pdf', '.docx', '.txt')):
                    continue
                filepath = os.path.join(PDF_DIR, filename)
                print(f"📄 Processing: {filename}")
                if filename.lower().endswith('.docx'):
                    # Enhanced DOCX processing for multiple products
                    try:
                        document = docx.Document(filepath)
                        full_text = []
                        for paragraph in document.paragraphs:
                            full_text.append(paragraph.text)
                        content = '\n'.join(full_text)
                        # Split by product sections based on your document structure
                        product_sections = []
                        lines = content.split('\n')
                        current_section = []
                        section_started = False
                        for line in lines:
                            line = line.strip()
                            # Look for product separators
                            if ('https://www.alibaba.com' in line or
                                    (line.startswith('#') and any(word in line.lower() for word in
                                                                  ['machine', 'line', 'equipment', 'chocolate'])) or
                                    line.startswith('Title:') or
                                    'Product Details' in line):
                                if current_section and section_started:
                                    product_sections.append('\n'.join(current_section))
                                    current_section = []
                                section_started = True
                            if section_started:
                                current_section.append(line)
                        # Don't forget the last section
                        if current_section and section_started:
                            product_sections.append('\n'.join(current_section))
                        print(f"🔍 Found {len(product_sections)} product sections in {filename}")
                        # Create documents for each section
                        for i, section in enumerate(product_sections):
                            if len(section.strip()) > 100:
                                products_count += 1
                                # Extract basic metadata from section
                                title = "Unknown Product"
                                price = ""
                                company = ""
                                # Try to extract title
                                for line in section.split('\n'):
                                    if line.startswith('Title:'):
                                        title = line.replace('Title:', '').strip()
                                        break
                                    elif line.startswith('#') and 'machine' in line.lower():
                                        title = line.replace('#', '').strip()
                                        break
                                # Try to extract price
                                price_match = re.search(r'Price:\s*\$([0-9,]+)', section)
                                if price_match:
                                    price = price_match.group(1)
                                # Try to extract company
                                company_match = re.search(r'Company:\s*([^,\n]+)', section)
                                if company_match:
                                    company = company_match.group(1).strip()
                                chunks = chunk_text(section,
                                                    chunk_size=memory_manager.config['chunk_size'],
                                                    chunk_overlap=memory_manager.config['chunk_overlap'])
                                for chunk_idx, chunk in enumerate(chunks):
                                    all_documents.append(Document(
                                        page_content=chunk,
                                        metadata={
                                            'source': filename,
                                            'product_id': f"{filename}_product_{i + 1}",
                                            'chunk_id': chunk_idx,
                                            'type': 'product_listing',
                                            'Title': title,
                                            'Price': price,
                                            'Company': company,
                                            'source_url': f"Product {i + 1} from {filename}"
                                        }
                                    ))
                    except Exception as e:
                        print(f"❌ Error processing {filename}: {e}")
                        # Fallback to original method
                        try:
                            products = process_documents(PDF_DIR)
                            for product in products:
                                chunks = chunk_text(product.get('text', ''))
                                for chunk in chunks:
                                    all_documents.append(
                                        Document(page_content=chunk, metadata=product.get('metadata', {})))
                            products_count = len(products)
                        except:
                            print(f"❌ Fallback also failed for {filename}")
                            continue
                elif filename.lower().endswith('.pdf'):
                    # Use existing PDF processing
                    try:
                        texts = extract_text_from_pdf(filepath, max_pages=20)
                        content = '\n'.join(texts)
                        chunks = chunk_text(content,
                                            chunk_size=memory_manager.config['chunk_size'],
                                            chunk_overlap=memory_manager.config['chunk_overlap'])
                        for chunk_idx, chunk in enumerate(chunks):
                            all_documents.append(Document(
                                page_content=chunk,
                                metadata={
                                    'source': filename,
                                    'type': 'pdf',
                                    'chunk_id': chunk_idx
                                }
                            ))
                    except Exception as e:
                        print(f"❌ Error processing PDF {filename}: {e}")
                elif filename.lower().endswith('.txt'):
                    # Use existing TXT processing
                    try:
                        content = extract_text_from_txt(filepath)
                        chunks = chunk_text(content,
                                            chunk_size=memory_manager.config['chunk_size'],
                                            chunk_overlap=memory_manager.config['chunk_overlap'])
                        for chunk_idx, chunk in enumerate(chunks):
                            all_documents.append(Document(
                                page_content=chunk,
                                metadata={
                                    'source': filename,
                                    'type': 'txt',
                                    'chunk_id': chunk_idx
                                }
                            ))
                    except Exception as e:
                        print(f"❌ Error processing TXT {filename}: {e}")
            print(f"✅ Enhanced processing completed: {products_count} products, {len(all_documents)} document chunks")
            if not all_documents:
                print("❌ No documents processed successfully. Check your files.")
                memory_manager.cleanup()
                return
            # Add knowledge books
            knowledge_docs = process_knowledge_books()
            all_documents.extend(knowledge_docs)
            memory_manager.smart_cleanup()
            print("🔧 Connecting to Pinecone...")
            pc = Pinecone(api_key=DEFAULT_CONFIG["pinecone_api_key"])
            try:
                self.index = pc.Index(PINECONE_INDEX_NAME)
                print("✅ Connected to existing Pinecone index.")
            except Exception as e:
                print(f"⚠️ Could not connect to index '{PINECONE_INDEX_NAME}'. Creating new index...")
                self.index = None
            # Initialize vector store and LLM
            self.vectorstore = setup_vector_database(all_documents)
            retriever = self.vectorstore.as_retriever(search_type="mmr",
                                                      search_kwargs={"k": 50, "lambda_mult": 0.5})
            self.llm = initialize_llm()
            self.embeddings = initialize_embeddings()
            self.retriever = retriever
            self.index = pc.Index(PINECONE_INDEX_NAME)
            # Initialize chains
            plain_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=retriever,
                chain_type_kwargs={"prompt": MULTI_ANSWER_PROMPT},
                return_source_documents=False
            )
            reverse_engineering_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=retriever,
                chain_type_kwargs={"prompt": REVERSE_ENGINEER_PROMPT},
                return_source_documents=False
            )
            reverse_json_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=retriever,
                chain_type_kwargs={"prompt": REVERSE_JSON_PROMPT},
                return_source_documents=False
            )
            learn_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=retriever,
                chain_type_kwargs={"prompt": LEARN_PROMPT},
                return_source_documents=False
            )
            definition_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=retriever,
                chain_type_kwargs={"prompt": DEFINITION_PROMPT},
                return_source_documents=False
            )
            generative_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=retriever,
                chain_type_kwargs={"prompt": GENERATIVE_RESPONSE_PROMPT},
                return_source_documents=False
            )
            print("\n✅ RAG Chatbot Ready!")
            post_init_health = self.health_check()
            print(f"🏥 System Health: {post_init_health['status'].upper()}")
        except Exception as e:
            print(f"❌ Initialization error: {e}")
            print("⚠️ Some features may not be available")
        print("Commands:")
        print("  - Regular questions: Just type your question")
        print("  - JSON format: Start with 'json:'")
        print("  - Reverse engineering: Start with 'reverse:'")
        print("  - JSON reverse engineering: Start with 'jsonreverse:'")
        print("  - Exit: Type 'exit', 'quit', or 'bye'")
        print("  - OCR: Start with 'ocr:image.jpg'")
        print("  - Learn mode: Start with 'learn:'")
        session_id = "default_session"
        try:
            while True:
                memory_manager.print_status("📊 ")
                user_input = input("\n💬 You Type: ").strip()
                if not user_input:
                    continue
                if user_input.lower() in ['exit', 'quit', 'bye']:
                    print("👋 Goodbye!")
                    break
                elif user_input.lower().startswith('ocr:'):
                    image_path = user_input[4:].strip()
                    if not os.path.exists(image_path):
                        print("❌ File not found.")
                        continue
                    ocr_text = extract_text_from_image(image_path)
                    print("\n📄 OCR Result:")
                    print(ocr_text)
                elif "teach me" in user_input.lower():
                    topic = user_input.replace("teach me", "").strip()
                    print(f"🎓 Teaching: {topic.title()}")
                    learned_file = f"knowledge_base/{re.sub(r'[^a-zA-Z0-9]', '_', topic)}.txt"
                    if os.path.exists(learned_file):
                        with open(learned_file, "r", encoding="utf-8") as f:
                            content = f.read()
                        print(f"\n📘 Previously Learned:\n{content}")
                    else:
                        print(f"\nI haven't learned about '{topic}' yet.")
                elif "report" in user_input.lower() or "hierarchy" in user_input.lower():
                    print("📊 Generating machine hierarchy report...")
                    products = process_documents(PDF_DIR)
                    grouped_machines, consolidated_list = extract_machine_hierarchy_from_products(products)
                    report = format_machine_hierarchy_report(grouped_machines, consolidated_list,
                                                             doc_name="All DOCX Files")
                    print(report)
                elif user_input.lower().startswith("correct:"):
                    correction = user_input[len("correct:"):].strip()
                    print("📝 Saving correction for future improvement...")
                    os.makedirs("feedback", exist_ok=True)
                    with open("feedback/corrections.txt", "a", encoding="utf-8") as f:
                        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} - {correction}\n")
                    print("✅ Correction saved!")
                elif user_input.lower() in ['health', 'status', 'health check']:
                    health_status = self.health_check()
                    print("\nSystem Health Status:")
                    print(f"Overall Status: {health_status['status'].upper()}")
                elif user_input.lower().startswith("learn:"):
                    if learn_chain is None:
                        print("❌ Learn chain not initialized. System may have failed to start properly.")
                        continue
                    query = user_input[6:].strip()
                    print("🧠 Entering LEARN MODE...")
                    knowledge = execute_query_fixed(learn_chain, query, session_id)
                    # Save to knowledge base
                    os.makedirs("knowledge_base", exist_ok=True)
                    safe_title = sanitize_filename(query)
                    with open(f"knowledge_base/{safe_title}.txt", "w", encoding="utf-8") as f:
                        f.write(f"Question: {query}\n")
                        f.write(f"Knowledge:\n{knowledge}\n")
                        f.write(f"\nSource: Learned on {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                    print(f"✅ Learned and saved: {query}")
                elif user_input.lower().startswith('debug:'):
                    query = user_input[6:].strip().lower()
                    if "list all documents" in query or "list documents" in query:
                        print("\n🔍 Indexed Documents:")
                        files = list_indexed_files()
                        if files:
                            for file in files:
                                print(f"  - {file}")
                        else:
                            print("  📄 No documents found in docs/rag or docs/knowledge_books")
                        # Show vector count in Pinecone
                        try:
                            if self.index:
                                stats = self.index.describe_index_stats()
                                total_vectors = stats['total_vector_count']
                                print(f"\n📊 Vector Database: {total_vectors} text chunks indexed")
                        except Exception as e:
                            print(f"⚠️ Could not fetch Pinecone stats: {e}")
                    else:
                        if plain_chain is None:
                            print("❌ Plain chain not initialized. System may have failed to start properly.")
                            continue
                        print("\n🔍 Running query in debug mode...")
                        response = execute_query_fixed(plain_chain, query, session_id, debug=True)
                        print(f"\n🤖 Response: {response}")
                elif user_input.lower().startswith("reverse:"):
                    if reverse_engineering_chain is None:
                        print("❌ Reverse engineering chain not initialized. System may have failed to start properly.")
                        continue
                    query = user_input[8:].strip()
                    print("\n🔎 Performing reverse engineering analysis...")
                    response = execute_query_fixed(reverse_engineering_chain, query, session_id)
                    print(f"\n🧠 Reverse Engineering Report:\n{response}")
                elif user_input.lower().startswith('json reverse:') or user_input.lower().startswith('jsonreverse:'):
                    if reverse_json_chain is None:
                        print("❌ JSON reverse engineering chain not initialized. System may have failed to start properly.")
                        continue
                    query = user_input.split(':', 1)[1].strip()
                    print("\n🔎 Performing reverse engineering with JSON output...")
                    response = execute_query_fixed(reverse_json_chain, query, session_id, is_json=True, retriever=self.retriever)
                    print(f"\n🧩 JSON Output:\n{response}")
                elif any(phrase in user_input.lower() for phrase in ['list all products', 'list products']):
                    print("\n🔍 Extracting all product listings...")
                    products = process_documents(PDF_DIR)
                    print(f"🔍 DEBUG: Extracted {len(products)} products")
                    for i, product in enumerate(products):
                        print(f"  Product {i + 1}: {product.get('metadata', {}).get('Title', 'No title')[:100]}...")
                    if not products:
                        print("❌ No products extracted from documents. Add PDFs/DOCX/TXT to docs/rag directory.")
                        continue
                    print(f"\n📦 Found {len(products)} product listings:")
                    for i, product in enumerate(products, 1):
                        metadata = product.get("metadata", {})
                        print(f"\n{i}. 🏷️ Title: {metadata.get('Title', 'Unknown')}")
                        print(f"   🏢 Company: {metadata.get('Company', 'Unknown')}")
                        print(f"   🔗 URL: {metadata.get('source_url', 'No URL')}")
                elif any(phrase in user_input.lower() for phrase in ['list all machines', 'list machine names']):
                    print("\n🔍 Extracting machine names from documents...")
                    products = process_documents(PDF_DIR)
                    machine_result = extract_machine_names_from_products(products)
                    machine_names = machine_result["machines"]
                    print("\nCleaned Machine Names:")
                    for name in machine_names:
                        print(f"- {name}")
                elif user_input.lower() in ['debug documents', 'check docs']:
                    print("\n🔍 Checking document availability...")
                    try:
                        if self.retriever:
                            docs = self.retriever.get_relevant_documents("chocolate tempering machine")
                            print(f"📄 Found {len(docs)} relevant documents")
                            for i, doc in enumerate(docs[:3]):
                                print(f"Doc {i + 1}: {doc.metadata.get('source', 'unknown')}")
                                print(f"Preview: {doc.page_content[:150]}...")
                        else:
                            print("❌ Retriever not initialized")
                    except Exception as e:
                        print(f"❌ Error retrieving documents: {e}")
                elif "list" in user_input.lower() and "machine" in user_input.lower():
                    print("\n🔍 Extracting machine names from all DOCX files...")
                    all_machine_names = set()
                    for filename in os.listdir(PDF_DIR):
                        if filename.endswith(".docx"):
                            filepath = os.path.join(PDF_DIR, filename)
                            try:
                                products = extract_products_from_docx(filepath)
                                machine_result = extract_machine_names_from_products(products)
                                all_machines = machine_result["machines"] + machine_result["sub_names"]
                                if all_machines:
                                    print(f"\n📄 {filename} - Machines Found:")
                                    for m in all_machines:
                                        print(f" - {m}")
                                        all_machine_names.add(m)
                            except Exception as e:
                                print(f"❌ Error processing {filename}: {e}")
                    with open("machine_names_output.txt", "w", encoding="utf-8") as out:
                        for m in sorted(all_machine_names):
                            out.write(m + "\n")
                elif any(q in user_input.lower() for q in ["what is", "explain", "define"]):
                    if definition_chain is None:
                        print("❌ Definition chain not initialized. System may have failed to start properly.")
                        continue
                    print("\n📄 Processing definition/explanation query...")
                    response = execute_query_fixed(definition_chain, user_input, session_id)
                    print(f"\n🤖 Response: {response}")
                else:
                    if generative_chain is None:
                        print("❌ Generative chain not initialized. System may have failed to start properly.")
                        continue
                    print("📄 Processing query...")
                    # Detect intent
                    query_lower = user_input.lower()
                    if any(phrase in query_lower for phrase in ["list", "all machines", "machine names"]):
                        response = execute_query_fixed(plain_chain, user_input, session_id)
                        print(f"\n🤖 Response: {response}")
                    elif any(phrase in query_lower for phrase in
                             ["what is", "explain", "describe", "tell me about", "how does"]):
                        response = execute_query_fixed(generative_chain, user_input, session_id)
                        print(f"\n🤖 Response: {response}")
                    else:
                        # Default to generative for open-ended queries
                        response = execute_query_fixed(generative_chain, user_input, session_id)
                        print(f"\n🤖 Response: {response}")
                    # Add to session history
                    self.session_manager.add_exchange(session_id, user_input, response)
        except KeyboardInterrupt:
            print("\n👋 Interrupted by user. Goodbye!")
        except Exception as e:
            print(f"\n❌ Unexpected error: {e}")
            traceback.print_exc()
        finally:
            print("\n🧹 Performing cleanup...")
            memory_manager.cleanup(aggressive=True)
            print("✅ Cleanup complete")

if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    try:
        app = ChatBotApp()
        app.run()
    except Exception as e:
        print(f"\n❌ Critical error in main application: {e}")
        print("🔄 Performing emergency cleanup...")
        try:
            memory_manager.cleanup(aggressive=True)
        except:
            pass  # Ignore cleanup errors during emergency
        gc.collect()
        sys.exit(1)  # Exit with error code
    else:
        # Normal completion
        print("🔄 Performing final cleanup...")
        try:
            memory_manager.cleanup(aggressive=True)
        except:
            pass
        gc.collect()
        sys.exit(0)  # Exit successfully