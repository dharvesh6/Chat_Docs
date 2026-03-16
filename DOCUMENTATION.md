# Document RAG Assistant - Technical Documentation 📘

This document provides a comprehensive analysis of the **Document RAG Assistant**, its architecture, data workflows, and operational procedures.

---

## 1. Project Overview
The **Document RAG Assistant** is a local, privacy-first Retrieval-Augmented Generation (RAG) platform. It allows users to upload documents (PDFs, Images, Scanned PDFs) and interact with them using a Large Language Model (LLM) without sending data to the cloud.

### Key Capabilities:
- **Intelligent Extraction**: Uses Tesseract OCR and PIL image enhancement for low-quality scans.
- **Context Isolation**: Uses unique Qdrant collections for every document to ensure no data leakage between conversations.
- **Optimized Performance**: Automatically leverages NVIDIA GPUs via CUDA for both embeddings and LLM inference.
- **Concise Accuracy**: Hardcoded system prompts ensure the LLM only answers based on provided document context.

---

## 2. System Architecture
The project follows a standard decoupled RAG architecture, utilizing Django as the orchestration layer.

```mermaid
graph TD
    subgraph Client_Layer [Frontend]
        UI[Chat Interface / Sidebar]
    end

    subgraph Orchestration_Layer [Django]
        V_UP[Upload View]
        V_CHAT[Chat View]
        PL[RAG Pipeline Class]
    end

    subgraph Data_Layer [ML & Storage]
        LC[LangChain]
        HF[HuggingFace Embeddings]
        QD[(Qdrant Vector DB)]
        QW[[Qwen 2.5 LLM]]
        TS[Tesseract OCR]
    end

    UI -- "PDF/Image" --> V_UP
    V_UP --> PL
    PL --> TS
    PL -- "Chunks" --> HF
    HF -- "Vectors" --> QD
    
    UI -- "Question" --> V_CHAT
    V_CHAT --> PL
    PL -- "Search" --> QD
    QD -- "Context" --> PL
    PL -- "Context + Prompt" --> QW
    QW -- "Answer" --> V_CHAT
    V_CHAT --> UI
```

---

## 3. Core Logic & Implementation Analysis

### A. Document Processing Workflow (`process_document`)
1.  **Identity Generation**: A unique `collection_name` is created using the filename + a hash of the file path.
2.  **Collection Cleanup**: Checks if more than 10 collections exist in Qdrant; if so, deletes the oldest to save disk space.
3.  **Extraction**:
    *   **Normal PDF**: Uses `PyPDFLoader`.
    *   **Scanned PDF/Image**: Converts to grayscale and enhances contrast/sharpness before running Tesseract OCR.
4.  **Chunking**: Uses `RecursiveCharacterTextSplitter` with 500-character chunks and 50-character overlap.
5.  **Embedding**: Transforms text into vectors using `sentence-transformers/all-MiniLM-L6-v2`.
6.  **Storage**: Vectors are pushed to the isolated Qdrant collection.

### B. Retrieval & Inference Workflow (`query`)
1.  **LLM Lazy Loading**: The `Qwen/Qwen2.5-1.5B-Instruct` model is only loaded into memory when the first query is made.
2.  **Vector Search**: Performs a similarity search in the specific document's collection, retrieving the top 3 most relevant chunks (`k=3`).
3.  **Prompt Construction**: 
    *   Injects a strict "System Role" defining the AI as a "Document Data Extractor".
    *   Rules forbid bolding, guessing, or using internal knowledge.ś
4.  **Inference**: Generates a concise answer based solely on the retrieved context.

---

## 4. Component Breakdown

| File | Purpose |
| :--- | :--- |
| `core/rag_pipeline.py` | The "Brain" of the project. Contains the `RAGPipeline` class handling OCR, Embeddings, Qdrant, and LLM logic. |
| `core/views.py` | Handles HTTP requests. Manages global state of the pipeline and routes `/upload/` and `/chat/` requests. |
| `core/templates/core/index.html` | The user interface. Manages chat history, file uploads, and session-based `collection_name` tracking. |
| `media/qdrant_db/` | The persistent storage directory for the local vector database. |

---

## 5. Development & Maintenance Workflow

### Documentation Updates
If the code logic changes (e.g., swapping the LLM or changing chunk size), this `DOCUMENTATION.md` should be updated to reflect the new architecture.

### Maintenance
- **Qdrant Cleanup**: The system handles common cleanup automatically. However, manually clearing the `media/qdrant_db` folder will reset all stored document knowledge.
- **Model Cache**: Models are cached in the default HuggingFace cache directory (usually `~/.cache/huggingface`).

---

## 6. Setup & Execution Summary

1.  **Environment**: Create venv and install `requirements.txt`.
2.  **Environment Variables**: Configure `TESSERACT_CMD` in `.env`.
3.  **Initialization**: Run `python manage.py migrate`.
4.  **Execution**: `python manage.py runserver`.
5.  **Verification**: Confirm CUDA availability to ensure the specialized GPU logic is active.
