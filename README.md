# 🤖 AI Chatbot using RAG (Retrieval-Augmented Generation)

## 📌 Overview
This project is an AI-powered chatbot that answers user queries based on documents using RAG architecture. It combines LangChain, vector databases, and local LLMs to provide accurate responses.

## 🚀 Features
- Document-based Question Answering
- RAG (Retrieval-Augmented Generation)
- FAISS & Pinecone vector database support
- Local LLM integration (Llama.cpp)
- OCR support for PDFs (Tesseract)
- CLI-based chatbot interface

## 🛠️ Tech Stack
- Python
- LangChain
- FAISS / Pinecone
- Llama.cpp
- HuggingFace Embeddings
- Tesseract OCR

## 📂 Project Structure

app.py  
rag_chatbot.py  
rag_wrapper.py  
document_processing.py  
streamlit_ui.py  

## ⚙️ Installation

```bash
git clone https://github.com/JitendraKhatri558/rag-chatbot
cd rag-chatbot
pip install -r requirements.txt
## ▶️ Usage

Run the chatbot:

```bash
python app.py
````
## Run Streamlit UI:

```bash
streamlit run streamlit_ui.py
````
## 📸 Screenshot

![Chatbot Output](chatbot_response.png)
```
