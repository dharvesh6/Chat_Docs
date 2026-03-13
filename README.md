# Document RAG Assistant 🤖

A powerful, entirely local Retrieval-Augmented Generation (RAG) application built with Django. This application allows users to upload PDF documents or images, instantly generate a local vector knowledge base, and ask natural language questions based directly on the uploaded content.

![image](https://img.shields.io/badge/Django-092E20?style=for-the-badge&logo=django&logoColor=white) ![image](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)

---

## 🌟 Core Features

- **Multi-Format Support**: Handles text-based PDFs, scanned PDFs (via OCR), and standard images (PNG, JPG, JPEG).
- **100% Local Privacy**: Runs entirely on your local machine. No data is sent to OpenAI or any cloud provider.
- **GPU Acceleration**: Built-in CUDA support for drastically faster embedding generation and LLM inference.
- **Dynamic Isolation**: Creates a dedicated, isolated Qdrant vector collection for every uploaded document to prevent cross-contamination of answers.
- **OCR Pre-processing**: Uses PIL ImageEnhance and Tesseract OCR to automatically extract text from poor-quality scans.

---

## 🏗️ Architecture & Workflow

The system follows an isolated RAG pipeline to guarantee context accuracy.

```mermaid
graph TD
    A[User Uploads Doc/Image] --> B(Django View: /upload/)
    B --> C{File Type?}
    C -->|PDF Text| D[PyPDFLoader]
    C -->|Scanned PDF / Image| E[Image Pre-Processing + Tesseract OCR]
    D --> F[RecursiveCharacterTextSplitter]
    E --> F
    F --> G[HuggingFace Embeddings]
    G --> H[(Qdrant Vector DB: Isolated Collection)]
    H --> I[Return Collection ID to Frontend]

    J[User Asks Question] --> K(Django View: /chat/)
    K --> L[Retrieve Context from Specific Qdrant Collection]
    L --> M[Pass Context to Local LLM]
    M --> N[Qwen2.5-1.5B Instruct Generates Rules-Based Answer]
    N --> O[Display Answer in Chat UI]
```

---

## 🛠️ Technology Stack

- **Backend Framework**: Django 6.x
- **Frontend UI**: HTML5, Vanilla JS, CSS (Custom styling)
- **Vector Database**: Qdrant (Local instance via `qdrant-client`)
- **Embeddings Model**: `sentence-transformers/all-MiniLM-L6-v2`
- **Large Language Model (LLM)**: `Qwen/Qwen2.5-1.5B-Instruct` (Configured via HuggingFace `pipeline`)
- **OCR Engine**: Tesseract + PyMuPDF / `pdf2image`
- **Orchestration**: LangChain (`langchain-community`, `langchain-huggingface`, `langchain-qdrant`)

---

## 💻 Hardware Requirements

- **GPU (Highly Recommended)**: NVIDIA GPU with CUDA support (e.g., RTX 4050/3060 or better) and at least 6GB VRAM.
- **RAM**: Minimum 16GB System RAM.
- **OS**: Windows / Linux / macOS (Windows instructions provided below).

---

## 📁 Project Structure

```text
Documentconvorag/
├── core/                       # Main Django App
│   ├── templates/core/         # Contains index.html (Frontend UI)
│   ├── static/core/css/        # Stylesheets
│   ├── rag_pipeline.py         # 🧠 Core RAG logic, LLM loading, Text Splitting
│   ├── views.py                # API endpoints (/upload/, /chat/)
│   └── urls.py                 # App routing
├── rag_project/                # Django Project Config
│   ├── settings.py             # App settings, DB setup, Media paths
│   └── urls.py                 # Main routing
├── media/                      # Stores uploaded documents temporarily
│   └── qdrant_db/              # Local Qdrant Vector Storage directory
├── .env                        # Environment variables (Tesseract path, Model configurations)
└── requirements.txt            # Python dependencies
```

---

## 🚀 Setup & Installation Guide

### 1. Prerequisites (Tesseract & Poppler)

Required to process Images and Scanned PDFs.

**Tesseract OCR (Windows):**
1. Download the installer from the [UB Mannheim Wiki](https://github.com/UB-Mannheim/tesseract/wiki).
2. Install to the default path (e.g., `C:\Program Files\Tesseract-OCR\tesseract.exe`).
3. Create a `.env` file in the project root and add:
   ```env
   TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
   ```

**Poppler (Windows):**
1. Download from [poppler-windows releases](https://github.com/oschwartz10612/poppler-windows/releases).
2. Extract the zip file and add the `bin/` folder to your system `PATH` environment variable.

### 2. Environment Setup

```bash
# Clone or navigate to the repository
cd Documentconvorag

# Create a virtual environment
python -m venv env

# Activate the virtual environment
# On Windows:
.\env\Scripts\activate
# On Linux/macOS:
source env/bin/activate

# Install dependencies (This includes PyTorch with CUDA 12.1 support)
pip install -r requirements.txt
```

### 3. Run the Application

```bash
# Apply initial database migrations
python manage.py migrate

# Start the Django development server
python manage.py runserver
```
Visit `http://localhost:8000` in your web browser.

---

## 📖 Usage Instructions

1. **Access the UI**: Open the app in your browser.
2. **Upload Knowledge**: Click or drag a `.pdf`, `.png`, or `.jpg` into the sidebar.
3. **Wait for Processing**: The app will extract the text, split it into chunks, embed it via the GPU, and store it in Qdrant. You'll see a success message.
4. **Chat**: Use the input box to ask direct questions about the uploaded document. E.g., *"What is the invoice total?"* or *"Who is the author of this report?"*

> **Note on Initial Load**: The very first time you ask a question, the backend will download the Qwen Instruct Model (approx. 3-4 GB) from HuggingFace to your local cache. This will take a few minutes depending on your internet connection. Subsequent queries will be nearly instantaneous.

---

## 🔌 API Endpoints

- `GET /` : Returns the main chat interface.
- `POST /upload/` : Accepts a `document` file (PDF/Image). Returns a JSON payload containing a unique `collection_name` for that specific document.
- `POST /chat/` : Accepts a `question` (string) and a `collection_name` (string). Returns the LLM-generated `answer`.

---

## 🧹 Maintenance Workflow

The application includes an automatic cleanup protocol in `rag_pipeline.py`. To ensure the local Qdrant database doesn't consume infinite disk space, the `verify_or_create_collection` function enforces a **Collection Limit (Max 10)**. If an 11th document is uploaded, the oldest vector collection is safely purged from the database.
