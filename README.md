# 📄 PDF Analyzer

A production-ready Retrieval-Augmented Generation (RAG) application built to extract, embed, and query information from PDF documents using Google's Gemini API and ChromaDB.

## 🚀 Overview
The **PDF Analyzer** is designed to act as an intelligent, hallucination-free document assistant. By leveraging high-dimensional vector embeddings and strict prompt engineering, the application allows users to upload complex PDFs and ask natural language questions, receiving accurate answers backed by exact source citations.

## ✨ Core Features
* **Stateless Document Ingestion:** Processes PDFs entirely in-memory using `PyPDF` without relying on risky local disk I/O operations.
* **Semantic Vector Search:** Utilizes `ChromaDB` and Google's `gemini-embedding-001` model for rapid, highly accurate semantic chunk retrieval.
* **Anti-Hallucination Guardrails:** Strict contextual prompt engineering ensures the LLM relies *only* on the provided document chunks, politely refusing to answer if the required data is missing.
* **Persistent Conversational Memory:** A custom `SQLite` integration maintains chat history and citation metadata across browser refreshes and session reruns.
* **Precise Source Citations:** The UI dynamically reveals the exact document chunk and file metadata used to generate the AI's response, ensuring complete transparency.

## 🛠️ Tech Stack
* **Frontend:** Streamlit
* **LLM & Embeddings:** Google GenAI SDK (`gemini-2.5-flash`, `gemini-embedding-001`)
* **Vector Database:** ChromaDB
* **Relational Database:** SQLite
* **Document Processing:** PyPDF, python-dotenv

## ⚙️ Local Development Setup

### 1. Clone the repository
```bash
git clone [https://github.com/YOUR_USERNAME/pdf-analyzer.git](https://github.com/YOUR_USERNAME/pdf-analyzer.git)
cd pdf-analyzer


python -m venv venv
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate

pip install -r requirements.txt

GEMINI_API_KEY=your_actual_api_key_here

streamlit run app.py




