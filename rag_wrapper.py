# rag_wrapper.py
"""Wrapper module for RAG system initialization"""
import os
from pathlib import Path
from typing import Dict, Any

# LangChain components
from langchain.chains import RetrievalQA
from langchain_community.llms import LlamaCpp
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_pinecone import PineconeVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

# Document processing
from document_processing import process_documents

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

# --- Prompt Template ---
from langchain.prompts import PromptTemplate

MULTI_ANSWER_PROMPT = PromptTemplate.from_template("""
❗ STRICT RULES:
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
""")


def load_rag_chain() -> Dict[str, Any]:
    """
    Initialize and return the RAG chain.

    Returns:
        Dict with status, chain, vectorstore, and message
    """
    try:
        # Define paths
        DOCS_PATH = Path("docs/rag")
        MODEL_PATH = os.getenv("LLM_MODEL_PATH", r"c:/users/acer/.cache/gpt4all/mistral-7b-openorca.Q4_0.gguf")

        # Process documents
        products = process_documents(str(DOCS_PATH))

        if not products:
            return {
                "status": "error",
                "message": "No documents processed successfully",
                "chain": None,
                "vectorstore": None
            }

        # Create documents for vector store
        documents = []
        for product in products:
            text = product.get('text', '')
            metadata = product.get('metadata', {}) or {}
            if text.strip():
                documents.append(Document(page_content=text, metadata=metadata))

        if not documents:
            return {
                "status": "error",
                "message": "No text chunks created from documents",
                "chain": None,
                "vectorstore": None
            }

        # Initialize embeddings
        try:
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L12-v2"
            )
        except Exception as e:
            return {
                "status": "error",
                "message": f"Failed to initialize embeddings: {str(e)}",
                "chain": None,
                "vectorstore": None
            }

        # Create text splitter and split documents
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=128)
        split_docs = text_splitter.split_documents(documents)

        # Initialize Pinecone
        try:
            from pinecone import Pinecone, ServerlessSpec

            pinecone_api_key = os.getenv("PINECONE_API_KEY", "pcsk_aFSb4_R9GsLYBpMX3geJjybv8xkqQYfvMe8u6bpt8J9uXDpgn8r3xD8QmGgNTQeLsmDpz")
            if not pinecone_api_key:
                return {
                    "status": "error",
                    "message": "PINECONE_API_KEY environment variable not set",
                    "chain": None,
                    "vectorstore": None
                }

            pc = Pinecone(api_key=pinecone_api_key)
            index_name = os.getenv("PINECONE_INDEX", "rag-chatbot-index")

            # Recreate index with correct dimension
            if index_name in pc.list_indexes().names():
                desc = pc.describe_index(index_name)
                if desc.dimension != 384:
                    print("⚠️ Deleting Pinecone index with incorrect dimension")
                    pc.delete_index(index_name)

            if index_name not in pc.list_indexes().names():
                print(f"Creating Pinecone index: {index_name}")
                pc.create_index(
                    name=index_name,
                    dimension=384,
                    metric="cosine",
                    spec=ServerlessSpec(cloud="aws", region="us-east-1")
                )
                while not pc.describe_index(index_name).status.ready:
                    import time
                    time.sleep(1)

            index = pc.Index(index_name)
            vectorstore = PineconeVectorStore(index=index, embedding=embeddings, text_key="text")
            vectorstore.add_documents(split_docs)
            retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

        except Exception as e:
            # Fallback to FAISS
            try:
                from langchain_community.vectorstores import FAISS
                vectorstore = FAISS.from_documents(split_docs, embeddings)
                retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
                print("✅ Using FAISS as fallback vector store")
            except Exception as faiss_error:
                return {
                    "status": "error",
                    "message": f"Vectorstore failed: {str(e)}, FAISS failed: {str(faiss_error)}",
                    "chain": None,
                    "vectorstore": None
                }

        # Initialize LLM
        if not os.path.exists(MODEL_PATH):
            return {
                "status": "error",
                "message": f"LLM model not found at {MODEL_PATH}",
                "chain": None,
                "vectorstore": None
            }

        try:
            gpu_available = False
            try:
                import torch
                gpu_available = torch.cuda.is_available()
            except:
                pass

            llm = LlamaCpp(
                model_path=MODEL_PATH,
                n_gpu_layers=35 if gpu_available else 0,
                n_ctx=8192,
                n_batch=512,
                temperature=0.1,
                max_tokens=512,
                verbose=False,
                use_mmap=True,
                use_mlock=False,
            )
        except Exception as e:
            return {
                "status": "error",
                "message": f"Failed to initialize LLM: {str(e)}",
                "chain": None,
                "vectorstore": None
            }

        # Create the chain
        chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": MULTI_ANSWER_PROMPT},
            return_source_documents=True
        )

        # --- Hybrid answering logic: normal LLM + RAG ---
        def answer_query(query, threshold=0.5):
            """
            Hybrid answer system:
            - If retrieved documents are irrelevant → normal LLM answer
            - If relevant → use RAG
            """
            try:
                docs = retriever.get_relevant_documents(query)

                # Read similarity score safely
                top_score = 0
                if len(docs) > 0:
                    top_score = docs[0].metadata.get("score", 0)

                # If similarity score too low → normal LLM answer
                if top_score < threshold:
                    return {
                        "mode": "normal",
                        "answer": llm.invoke(query),
                        "sources": []
                    }

                # Otherwise → RAG mode
                rag_result = chain.invoke({"query": query})
                return {
                    "mode": "rag",
                    "answer": rag_result["result"],
                    "sources": rag_result["source_documents"]
                }

            except Exception as e:
                return {
                    "mode": "error",
                    "answer": f"Error: {str(e)}",
                    "sources": []
                }

        # FINAL return — now includes hybrid answer function
        return {
            "status": "success",
            "message": "RAG chain loaded successfully",
            "chain": chain,
            "vectorstore": vectorstore,
            "retriever": retriever,
            "llm": llm,
            "answer_query": answer_query
        }

    except Exception as e:
        return {
            "status": "error",
            "message": f"Unexpected error: {str(e)}",
            "chain": None,
            "vectorstore": None
        }


