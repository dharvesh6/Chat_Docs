import os
import torch
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
import pytesseract
from pdf2image import convert_from_path
from PIL import Image, ImageOps, ImageEnhance

# Configure Tesseract path if provided in environment
tesseract_cmd = os.getenv('TESSERACT_CMD')
if tesseract_cmd:
    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

class RAGPipeline:
    def __init__(self, media_root):
        self.media_root = Path(media_root)
        
        # Initialize Embeddings
        embeddings_model = os.getenv('EMBEDDINGS_MODEL_ID', 'sentence-transformers/all-MiniLM-L6-v2')
        print(f"Loading embeddings model: {embeddings_model}...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embeddings_model,
            model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
        )
        
        # Initialize Vector DB (Connect to Docker Qdrant or local)
        qdrant_url = os.getenv('QDRANT_URL', 'http://localhost:6333')
        if qdrant_url.startswith('http'):
            print(f"Connecting to Qdrant server at {qdrant_url}...")
            self.qdrant_client = QdrantClient(url=qdrant_url)
        else:
            print("Using local Qdrant storage...")
            self.qdrant_client = QdrantClient(path=os.path.join(self.media_root, "qdrant_db"))
        
        # Try to initialize LLM, but load lazily or carefully as it requires GPU memory
        self.tokenizer = None
        self.llm_pipeline = None

    def initialize_llm(self):
        if self.llm_pipeline is None:
            model_id = os.getenv('LLM_MODEL_ID', 'Qwen/Qwen2.5-1.5B-Instruct')
            print(f"Loading LLM {model_id}...")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                device_map="auto" if device == "cuda" else None,
                trust_remote_code=True,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32
            )
            
            self.llm_pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                max_new_tokens=256,
                device_map="auto" if device == "cuda" else None
            )

    def verify_or_create_collection(self, collection_name):
        # 1. Cleanup old collections if we exceed max limit (e.g., 10)
        try:
            collections_info = self.qdrant_client.get_collections()
            collections = collections_info.collections
            
            # Sort collections if possible or just use count
            if len(collections) >= 10:
                print(f"Warning: Collection limit (10) reached. Cleaning up...")
                # In Qdrant, we don't have a direct 'created' timestamp on the collection object itself easily,
                # but we can implement a FIFO (First In First Out) by picking the first ones in the list
                # or just keeping the most recent one.
                # For now, we will delete the oldest one found until we are under the limit.
                while len(collections) >= 10:
                    old_col = collections.pop(0).name
                    # Avoid deleting the one we just tried to create or critical ones
                    if old_col != collection_name:
                        print(f"Deleting old collection to save memory: {old_col}")
                        self.qdrant_client.delete_collection(old_col)
        except Exception as e:
            print(f"Cleanup error (non-critical): {e}")

        # 2. Create collection if it doesn't exist
        if not self.qdrant_client.collection_exists(collection_name):
            print(f"Creating new isolated collection: {collection_name}")
            self.qdrant_client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=384, distance=Distance.COSINE),
            )

    def extract_text_from_image(self, image_path):
        """Extract text from a standard image file with pre-processing for better accuracy"""
        img = Image.open(image_path)
        
        # Pre-processing: Grayscale -> Enhanced Contrast -> Sharpening
        img = ImageOps.grayscale(img)
        img = ImageEnhance.Contrast(img).enhance(2.0)
        img = ImageEnhance.Sharpness(img).enhance(1.5)
        
        return pytesseract.image_to_string(img)

    def extract_text_tesseract(self, pdf_path):
        """Fallback for scanned PDFs using tesseract with pre-processing"""
        images = convert_from_path(pdf_path)
        text = ""
        for img in images:
            # Pre-processing for each page image
            img = ImageOps.grayscale(img)
            img = ImageEnhance.Contrast(img).enhance(2.0)
            text += pytesseract.image_to_string(img) + "\n"
        return text

    def process_document(self, file_path):
        # Generate a unique collection name based on the filename
        # Qdrant collection names must be alphanumeric or underscore
        base_name = os.path.basename(file_path).lower()
        clean_name = "".join([c if c.isalnum() else "_" for c in base_name])
        # Add a short hash to ensure uniqueness even if names repeat
        import hashlib
        short_hash = hashlib.md5(file_path.encode()).hexdigest()[:8]
        collection_name = f"col_{clean_name}_{short_hash}"

        self.verify_or_create_collection(collection_name)
        file_ext = os.path.splitext(file_path)[1].lower()
        documents = []

        if file_ext == '.pdf':
            # 1. Document Loader (PDF)
            try:
                loader = PyPDFLoader(file_path)
                documents = loader.load()
                # Use normalized absolute path for metadata
                clean_path = os.path.abspath(file_path)
                for doc in documents:
                    doc.metadata["source"] = clean_path
            except Exception as e:
                print(f"PyPDFLoader failed, falling back to OCR: {e}")
                documents = []
            
            # 2. Check if text was extracted. If empty, it might be a scanned PDF so fallback to Tesseract
            is_scanned = len(documents) == 0 or all(not doc.page_content.strip() for doc in documents)
            if is_scanned:
                print("Scanned PDF detected, using Tesseract OCR...")
                raw_text = self.extract_text_tesseract(file_path)
                from langchain_core.documents import Document
                clean_path = os.path.abspath(file_path)
                documents = [Document(page_content=raw_text, metadata={"source": clean_path})]
        
        elif file_ext in ['.png', '.jpg', '.jpeg']:
            print(f"Image detected ({file_ext}), using Tesseract OCR...")
            raw_text = self.extract_text_from_image(file_path)
            from langchain_core.documents import Document
            clean_path = os.path.abspath(file_path)
            documents = [Document(page_content=raw_text, metadata={"source": clean_path})]
        
        else:
            print(f"Unsupported file format: {file_ext}")
            return 0

        # 3. Text Chunking
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            length_function=len
        )
        chunks = text_splitter.split_documents(documents)
        
        # 4. Generate Embeddings and store in Qdrant Local VectorDB
        if chunks:
            try:
                from langchain_qdrant import QdrantVectorStore
                
                # Get existing vector store or initialize one
                qdrant = QdrantVectorStore(
                    client=self.qdrant_client,
                    collection_name=collection_name,
                    embedding=self.embeddings
                )
                qdrant.add_documents(chunks)
            except Exception as e:
                print(f"Error indexing to Qdrant: {e}")
        return len(chunks), collection_name

    def query(self, question, collection_name=None):
        if not collection_name:
            return "Please upload a document first before asking questions."

        self.initialize_llm()
        
        # Retrieve context from isolated Qdrant collection
        from langchain_qdrant import QdrantVectorStore
        qdrant = QdrantVectorStore(
            client=self.qdrant_client, 
            collection_name=collection_name, 
            embedding=self.embeddings
        )
        
        # We search the whole collection (which only has this one document)
        retriever = qdrant.as_retriever(search_kwargs={"k": 3})
        relevant_docs = retriever.invoke(question)
        
        context = "\n".join([doc.page_content for doc in relevant_docs])
        
        if not context.strip():
            return "I'm sorry, but I cannot find any information related to your question in the uploaded document. I am only allowed to answer questions based on the current file."

        # Use Qwen LLM Pipeline with prompt
        messages = [
            {"role": "system", "content": "You are a highly restricted Document Data Extractor. \n\nCORE RULES: \n1. You can ONLY use the text provided in the 'Context' block below. \n2. If the user asks for a specific detail (like a PAN Number, Name, or Date) and that EXACT detail is not present in the Context, you must say: 'I'm sorry, but this information is not available in the uploaded document.' \n3. DO NOT guess based on other numbers or dates. \n4. DO NOT use any internal knowledge (e.g., if you know who Gandhi is, ignore it). Only look at the text provided. \n5. NO MARKDOWN BOLDING. \n6. Be extremely concise."},
            {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}"}
        ]
        
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        terminators = [
            self.tokenizer.eos_token_id,
            self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        ]

        outputs = self.llm_pipeline(
            prompt,
            max_new_tokens=512,
            eos_token_id=terminators,
            do_sample=True,
            temperature=0.6,
            top_p=0.9,
        )
        
        result = outputs[0]["generated_text"][len(prompt):]
        return result
