import os
from django.shortcuts import render
from django.conf import settings
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile
from .rag_pipeline import RAGPipeline

# Initialize RAG Pipeline globally to avoid reloading models on every request
# In production, this might be handled via a background worker (Celery) or a separate service
rag = None

def get_rag():
    global rag
    if rag is None:
        media_path = os.path.join(settings.MEDIA_ROOT, 'qdrant_db')
        os.makedirs(media_path, exist_ok=True)
        rag = RAGPipeline(media_path)
    return rag


def index(request):
    return render(request, 'core/index.html')

@csrf_exempt
def upload_file(request):
    if request.method == 'POST' and request.FILES.get('document'):
        document = request.FILES['document']
        file_path = default_storage.save(f"uploads/{document.name}", ContentFile(document.read()))
        full_path = os.path.join(settings.MEDIA_ROOT, file_path)
        
        try:
            rag_system = get_rag()
            # Process document
            # PDF / Document (pypdfloader) -> Text Extraction (tesseract) -> Text Chunking -> Embeddings Model (sentence-transformers/all-MiniLM-L6-v2) -> Vector Database (qdrant)
            chunks_created, collection_name = rag_system.process_document(full_path)
            
            return JsonResponse({
                'status': 'success',
                'message': 'Document processed successfully.',
                'filename': full_path,
                'collection': collection_name
            })
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
    
    return JsonResponse({'status': 'error', 'message': 'Invalid request'}, status=400)

@csrf_exempt
def chat(request):
    if request.method == 'POST':
        question = request.POST.get('question')
        if not question:
            return JsonResponse({'status': 'error', 'message': 'Question is required'}, status=400)
        
        try:
            rag_system = get_rag()
            collection_name = request.POST.get('collection_name')
            # LLM generates answer (Qwen/Qwen2.5-1.5B-Instruct)
            answer = rag_system.query(question, collection_name=collection_name)
            return JsonResponse({'status': 'success', 'answer': answer})
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
            
    return JsonResponse({'status': 'error', 'message': 'Invalid request'}, status=400)
