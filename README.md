# Strict-RAG-PDF-QA

A lightweight, end-to-end **Retrieval-Augmented Generation (RAG)** pipeline that ingests any PDF, embeds its contents into a vector store, and answers user questions using **only** the retrieved text — with full page citations.

Built as a strict context-grounded Q&A system: if the answer isn't in the PDF, it says so explicitly.

---

## 🚀 Features

- **PDF Ingestion** — Extracts and chunks text from any PDF
- **Semantic Search** — Embeds chunks using `all-MiniLM-L6-v2` and stores in FAISS
- **Strict Grounding** — Answers only from retrieved chunks; no hallucination
- **Page Citations** — Every claim is traceable to `[Document, Page X]`
- **Persistent Storage** — Saves embeddings to disk; skip re-processing on restart
- **Interactive Chat** — Terminal-based Q&A session

---

## 🛠️ Tech Stack

| Component | Tool |
|-----------|------|
| PDF Parsing | PyPDF2 |
| Embeddings | sentence-transformers (MiniLM-L6-v2) |
| Vector Store | FAISS (with numpy fallback) |
| Language | Python 3.9+ |

---

## ⚡ Quick Start

```bash
# 1. Clone & setup
git clone https://github.com/YOUR_USERNAME/Strict-RAG-PDF-QA.git
cd Strict-RAG-PDF-QA
python -m venv venv
venv\Scripts\activate  # Windows
pip install PyPDF2 sentence-transformers faiss-cpu numpy

# 2. Place your PDF
#Download it from https://www.howacarworks.com/download_pdf
# Rename it to `howacarworks.pdf` or edit `PDF_PATH` in the script

# 3. Run
python rag_pipelinee.py
