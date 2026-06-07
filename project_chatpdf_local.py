
import os
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

from groq import Groq
from dotenv import load_dotenv
import chromadb
from chromadb.utils import embedding_functions
import PyPDF2
from pathlib import Path

load_dotenv()

# --- INITIALIZE CLIENTS ---

# 1. Menggunakan Groq (Super Cepat & Kuota Longgar)
# Pastikan Anda sudah menambahkan GROQ_API_KEY di file .env
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# 2. Setup ChromaDB dengan LOCAL EMBEDDINGS (Gratis & Offline)
local_ef = embedding_functions.DefaultEmbeddingFunction()
chroma_client = chromadb.PersistentClient('./pdf_db_local')


def extract_text_from_pdf(pdf_path):
    """Extract text from PDF file"""
    try:
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            text = ""
            
            for page_num, page in enumerate(pdf_reader.pages):
                page_text = page.extract_text()
                if page_text:
                    text += f"\n--- Page {page_num + 1} ---\n{page_text}"
            
            return text
    except Exception:
        return None


def load_pdfs_from_path(path_input):
    """Load all PDFs from given folder or single file path"""
    path = Path(path_input.strip('"').strip("'"))
    
    if not path.exists():
        print(f"Error: Path {path} tidak ditemukan.")
        return []
    
    pdf_files = []
    if path.is_file():
        if path.suffix.lower() == '.pdf':
            pdf_files = [path]
    else:
        pdf_files = list(path.glob("*.pdf"))
    
    documents = []
    for pdf_path in pdf_files:
        text = extract_text_from_pdf(pdf_path)
        if text:
            documents.append({
                'filename': pdf_path.name,
                'content': text
            })
    
    return documents


def chunk_text(text, chunk_size=800, overlap=150):
    """Split text into overlapping chunks"""
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    
    return chunks


def load_documents_to_db(folder_path, collection):
    """Load PDFs and add to ChromaDB"""
    documents = load_pdfs_from_path(folder_path)
    
    if not documents:
        return False
    
    all_chunks = []
    all_ids = []
    all_metadatas = []
    
    chunk_counter = 0
    
    for doc in documents:
        chunks = chunk_text(doc['content'])
        
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_ids.append(f"chunk_{chunk_counter}")
            all_metadatas.append({
                'source': doc['filename'],
                'chunk_id': i
            })
            chunk_counter += 1
    
    # Add in batches
    batch_size = 100
    for i in range(0, len(all_chunks), batch_size):
        batch_end = min(i + batch_size, len(all_chunks))
        collection.add(
            documents=all_chunks[i:batch_end],
            ids=all_ids[i:batch_end],
            metadatas=all_metadatas[i:batch_end]
        )
    
    return True


def detect_indonesian(text):
    """Detect if query is in Indonesian"""
    indonesian_words = [
        'apa', 'berapa', 'bagaimana', 'mengapa', 'kapan', 'dimana', 'siapa',
        'saya', 'kamu', 'kalian', 'kami', 'yang', 'ini', 'itu', 'dan',
        'untuk', 'dari', 'ke', 'di', 'pada', 'adalah', 'bisa', 'dapat'
    ]
    
    text_lower = text.lower()
    count = sum(1 for word in indonesian_words if word in text_lower)
    return count >= 2


def translate_to_english(query):
    """Translate Indonesian query to English using Groq"""
    try:
        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "Translate to English. Output only translation."},
                {"role": "user", "content": query}
            ],
            temperature=0,
        )
        return completion.choices[0].message.content.strip()
    except Exception:
        return query


def search_documents(query, collection, n_results=3):
    """Search for relevant chunks"""
    try:
        search_query = query
        if detect_indonesian(query):
            search_query = translate_to_english(query)
        
        results = collection.query(
            query_texts=[search_query],
            n_results=n_results
        )
        
        relevant_chunks = []
        for i in range(len(results['documents'][0])):
            relevant_chunks.append({
                'text': results['documents'][0][i],
                'source': results['metadatas'][0][i]['source'],
                'distance': results['distances'][0][i]
            })
        
        return relevant_chunks
    except Exception:
        return []


def generate_answer(query, relevant_chunks, history):
    """Generate answer using Groq (Llama 3.1)"""
    try:
        context_parts = []
        for i, chunk in enumerate(relevant_chunks, 1):
            context_parts.append(
                f"[{i}] Source: {chunk['source']}\n{chunk['text']}"
            )
        
        context = "\n\n".join(context_parts)
        
        user_prompt = f"""Gunakan konteks PDF di bawah ini untuk menjawab pertanyaan user dalam Bahasa Indonesia.

KONTEKS PDF:
{context}

PERTANYAAN USER: {query}"""
        
        history.append({'role': 'user', 'content': user_prompt})
        
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=history,
            temperature=0.5,
            max_tokens=1024,
        )
        
        answer = completion.choices[0].message.content
        history[-1] = {'role': 'user', 'content': query}
        history.append({'role': 'assistant', 'content': answer})
        
        return answer, history
    except Exception as e:
        print(f"Error Groq: {e}")
        return "Maaf, terjadi kesalahan saat menghubungi Groq. Periksa koneksi atau API Key Anda.", history


def cleanup_collection(collection_name):
    """Delete collection and cleanup"""
    try:
        chroma_client.delete_collection(collection_name)
    except Exception:
        pass


def main():
    print("\n" + "="*60)
    print("PDF Q&A System (GROQ EDITION + LOCAL EMBEDDINGS)")
    print("="*60)
    
    path_input = input("\nEnter PDF folder or file path: ").strip()
    
    if not path_input:
        print("Invalid path")
        return
    
    collection_name = f"pdf_local_{int(os.times().elapsed * 1000)}"
    collection = chroma_client.get_or_create_collection(
        name=collection_name,
        embedding_function=local_ef
    )
    
    print("\nLoading and indexing documents...")
    success = load_documents_to_db(path_input, collection)
    
    if not success:
        print("No PDF files found atau error saat membaca dokumen.")
        cleanup_collection(collection_name)
        return
    
    print(f"Documents loaded successfully.\n")
    
    history = [{'role': 'system', 'content': 'Kamu adalah asisten AI yang menjawab berdasarkan PDF dalam Bahasa Indonesia.'}]
    
    print("Type 'exit' to quit.")
    while True:
        try:
            query = input("You: ").strip()
            if not query or query.lower() == 'exit': break
            
            results = search_documents(query, collection, n_results=3)
            
            if not results:
                print("AI: Maaf, tidak ditemukan informasi relevan.\n")
                continue
            
            answer, history = generate_answer(query, results, history)
            print(f"\nAI: {answer}\n")
            
        except KeyboardInterrupt: break
        except Exception: print("AI: Terjadi kesalahan.\n")
    
    print("\nCleaning up...")
    cleanup_collection(collection_name)
    print("Session ended\n")


if __name__ == "__main__":
    main()
