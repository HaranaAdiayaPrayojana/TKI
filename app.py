import os
import shutil
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from dotenv import load_dotenv
import chromadb
from chromadb.utils import embedding_functions
from groq import Groq
import PyPDF2

load_dotenv()

# ========== KONFIGURASI ==========
PDF_FOLDER = os.getenv("PDF_FOLDER", "./pdfs")  # Folder tempat file PDF
COLLECTION_NAME = "pdf_local_static"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
SEARCH_RESULTS = 3

# ========== INIT CLIENTS ==========
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
local_ef = embedding_functions.DefaultEmbeddingFunction()
chroma_client = chromadb.PersistentClient('./pdf_db_local')

# ========== FUNGSI UTAMA (dari kode Anda, dimodifikasi) ==========
def extract_text_from_pdf(pdf_path):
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

def load_pdfs_from_folder(folder_path):
    path = Path(folder_path)
    if not path.exists():
        return []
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

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def load_documents_to_collection(collection, folder_path):
    documents = load_pdfs_from_folder(folder_path)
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
            all_ids.append(f"{doc['filename']}_chunk_{chunk_counter}")
            all_metadatas.append({
                'source': doc['filename'],
                'chunk_id': i
            })
            chunk_counter += 1

    # Batch add
    batch_size = 100
    for i in range(0, len(all_chunks), batch_size):
        collection.add(
            documents=all_chunks[i:i+batch_size],
            ids=all_ids[i:i+batch_size],
            metadatas=all_metadatas[i:i+batch_size]
        )
    return True

def detect_indonesian(text):
    indonesian_words = [
        'apa', 'berapa', 'bagaimana', 'mengapa', 'kapan', 'dimana', 'siapa',
        'saya', 'kamu', 'kalian', 'kami', 'yang', 'ini', 'itu', 'dan',
        'untuk', 'dari', 'ke', 'di', 'pada', 'adalah', 'bisa', 'dapat'
    ]
    text_lower = text.lower()
    count = sum(1 for word in indonesian_words if word in text_lower)
    return count >= 2

def translate_to_english(query):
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

def search_documents(query, collection, n_results=SEARCH_RESULTS):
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

def generate_answer(query, relevant_chunks):
    try:
        context_parts = []
        for i, chunk in enumerate(relevant_chunks, 1):
            context_parts.append(f"[{i}] Source: {chunk['source']}\n{chunk['text']}")
        context = "\n\n".join(context_parts)

        messages = [
            {"role": "system", "content": "Kamu adalah asisten AI yang menjawab berdasarkan PDF dalam Bahasa Indonesia."},
            {"role": "user", "content": f"""Gunakan konteks PDF di bawah ini untuk menjawab pertanyaan user dalam Bahasa Indonesia.

KONTEKS PDF:
{context}

PERTANYAAN USER: {query}"""}
        ]

        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=0.5,
            max_tokens=1024,
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"Maaf, terjadi kesalahan saat menghubungi Groq: {str(e)}"

# ========== SETUP COLLECTION PADA STARTUP ==========
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: buat/ambil collection dan load dokumen jika kosong
    global collection
    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=local_ef
    )
    # Cek apakah collection kosong
    if collection.count() == 0:
        print(f" Loading PDFs dari folder: {PDF_FOLDER}")
        success = load_documents_to_collection(collection, PDF_FOLDER)
        if success:
            print(f" {collection.count()} chunks berhasil diindeks.")
        else:
            print(f" Tidak ada file PDF ditemukan di {PDF_FOLDER}. Silakan tambahkan file PDF ke folder tersebut.")
    else:
        print(f" Menggunakan collection yang sudah ada ({collection.count()} chunks).")
    yield
    # Shutdown: tidak perlu cleanup (persistent)

app = FastAPI(lifespan=lifespan, title="PDF Q&A API", description="Tanya jawab dengan dokumen PDF Anda menggunakan Groq + ChromaDB")

# CORS agar frontend dapat memanggil API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ========== PYDANTIC MODELS ==========
class AskRequest(BaseModel):
    query: str

class AskResponse(BaseModel):
    answer: str
    sources: list

# ========== ENDPOINTS ==========
@app.get("/", response_class=HTMLResponse)
async def root():
    """Halaman UI/UX"""
    return HTML_CONTENT

@app.post("/ask", response_model=AskResponse)
async def ask(question: AskRequest):
    """Terima pertanyaan, cari di PDF, dan kembalikan jawaban"""
    if not question.query or not question.query.strip():
        raise HTTPException(status_code=400, detail="Query tidak boleh kosong")
    
    # Cari chunk relevan
    results = search_documents(question.query, collection, n_results=SEARCH_RESULTS)
    if not results:
        return AskResponse(
            answer="Maaf, tidak ditemukan informasi yang relevan dalam dokumen PDF.",
            sources=[]
        )
    
    # Generate jawaban
    answer = generate_answer(question.query, results)
    
    # Ambil daftar sumber unik
    sources = list({r['source'] for r in results})
    
    return AskResponse(answer=answer, sources=sources)

@app.get("/status")
async def status():
    """Cek status koleksi"""
    return {
        "collection": COLLECTION_NAME,
        "total_chunks": collection.count(),
        "pdf_folder": PDF_FOLDER
    }

HTML_CONTENT = """
<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>PDF Q&A · Groq + ChromaDB</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, sans-serif;
            background: linear-gradient(135deg, #f5f7fc 0%, #e9eef5 100%);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 2rem;
        }

        .container {
            max-width: 1000px;
            width: 100%;
            background: rgba(255,255,255,0.9);
            backdrop-filter: blur(2px);
            border-radius: 2rem;
            box-shadow: 0 20px 35px -12px rgba(0,0,0,0.2), 0 1px 2px rgba(0,0,0,0.05);
            overflow: hidden;
            transition: all 0.2s ease;
        }

        .header {
            background: #1a2a3f;
            color: white;
            padding: 1.5rem 2rem;
            text-align: center;
        }

        .header h1 {
            font-weight: 600;
            font-size: 1.8rem;
            letter-spacing: -0.3px;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 0.5rem;
        }

        .header p {
            opacity: 0.8;
            margin-top: 0.5rem;
            font-size: 0.9rem;
        }

        .badge {
            background: #2dd4bf20;
            backdrop-filter: blur(4px);
            padding: 0.2rem 0.7rem;
            border-radius: 40px;
            font-size: 0.7rem;
            font-weight: 500;
            display: inline-block;
            margin-top: 0.75rem;
        }

        .chat-area {
            padding: 2rem;
            background: #ffffffcc;
        }

        .question-card {
            background: white;
            border-radius: 1.5rem;
            box-shadow: 0 4px 12px rgba(0,0,0,0.03);
            border: 1px solid #e2e8f0;
            margin-bottom: 2rem;
            transition: box-shadow 0.2s;
        }

        .question-card:focus-within {
            box-shadow: 0 8px 20px rgba(0,0,0,0.08);
            border-color: #cbd5e1;
        }

        textarea {
            width: 100%;
            padding: 1.2rem 1.5rem;
            font-size: 1rem;
            font-family: inherit;
            border: none;
            border-radius: 1.5rem;
            resize: vertical;
            outline: none;
            background: transparent;
            line-height: 1.5;
        }

        .button-group {
            display: flex;
            justify-content: flex-end;
            padding: 0.75rem 1.5rem 1.5rem 1.5rem;
            border-top: 1px solid #edf2f7;
        }

        button {
            background: #1a2a3f;
            border: none;
            padding: 0.7rem 1.8rem;
            border-radius: 2rem;
            font-weight: 600;
            font-size: 0.9rem;
            color: white;
            cursor: pointer;
            transition: all 0.2s;
            display: flex;
            align-items: center;
            gap: 8px;
            box-shadow: 0 1px 2px rgba(0,0,0,0.05);
        }

        button:hover {
            background: #0f1c2b;
            transform: translateY(-1px);
            box-shadow: 0 6px 14px rgba(0,0,0,0.1);
        }

        button:active {
            transform: translateY(1px);
        }

        .answer-section {
            margin-top: 1rem;
            animation: fadeIn 0.3s ease;
        }

        .answer-card {
            background: white;
            border-radius: 1.5rem;
            border: 1px solid #e2e8f0;
            overflow: hidden;
            transition: all 0.2s;
        }

        .answer-header {
            background: #f8fafc;
            padding: 1rem 1.5rem;
            border-bottom: 1px solid #eef2f6;
            font-weight: 600;
            color: #0f172a;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .answer-content {
            padding: 1.5rem;
            line-height: 1.6;
            color: #1e293b;
            font-size: 1rem;
        }

        .answer-content p {
            margin-bottom: 1rem;
        }

        .sources {
            background: #fef9e3;
            border-top: 1px solid #fde68a;
            padding: 0.8rem 1.5rem;
            font-size: 0.8rem;
            color: #92400e;
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            align-items: center;
        }

        .source-tag {
            background: #fffbeb;
            border-radius: 30px;
            padding: 0.2rem 0.8rem;
            font-family: monospace;
            font-size: 0.7rem;
            font-weight: 500;
            border: 1px solid #fed7aa;
        }

        .loading {
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 12px;
            padding: 2rem;
            color: #1e293b;
        }

        .spinner {
            width: 28px;
            height: 28px;
            border: 3px solid #e2e8f0;
            border-top: 3px solid #1a2a3f;
            border-radius: 50%;
            animation: spin 0.8s linear infinite;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(8px);}
            to { opacity: 1; transform: translateY(0);}
        }

        .footer {
            padding: 1rem 2rem;
            text-align: center;
            font-size: 0.7rem;
            color: #4b5563;
            border-top: 1px solid #e2e8f0;
            background: #f9fbfd;
        }

        @media (max-width: 640px) {
            body { padding: 1rem; }
            .chat-area { padding: 1.2rem; }
            .header h1 { font-size: 1.4rem; }
        }
    </style>
</head>
<body>
<div class="container">
    <div class="header">
        <h1>PDF Q&A · Groq Edition</h1>
        <p>Chat dengan dokumenmu – cepat, super responsif</p>
        <div class="badge"> ChromaDB | Bahasa Indonesia</div>
    </div>

    <div class="chat-area">
        <div class="question-card">
            <textarea id="userQuery" rows="3" placeholder="Tanyakan sesuatu dari PDF... (contoh: 'Apa kesimpulan dari dokumen ini?' atau 'Jelaskan tentang strategi pemasaran di halaman 5')"></textarea>
            <div class="button-group">
                <button id="askButton">
                    Submit Pertanyaan
                </button>
            </div>
        </div>

        <div id="answerContainer" class="answer-section" style="display: none;">
            <!-- Dynamic answer will appear here -->
        </div>
    </div>
    <div class="footer">
         Pastikan alamat folder berisi file PDF | API menggunakan Groq & ChromaDB lokal
    </div>
</div>

<script>
    const askButton = document.getElementById('askButton');
    const userQuery = document.getElementById('userQuery');
    const answerContainer = document.getElementById('answerContainer');

    async function askQuestion() {
        const query = userQuery.value.trim();
        if (!query) {
            alert('Silakan masukkan pertanyaan terlebih dahulu.');
            return;
        }

        // Tampilkan loading
        answerContainer.style.display = 'block';
        answerContainer.innerHTML = `
            <div class="loading">
                <div class="spinner"></div>
                <span>Mencari jawaban di dalam PDF & menghubungi Groq...</span>
            </div>
        `;

        try {
            const response = await fetch('/ask', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ query: query })
            });

            if (!response.ok) {
                const errorText = await response.text();
                throw new Error(`Gagal: ${response.status} - ${errorText}`);
            }

            const data = await response.json();

            // Format answer dengan markdown sederhana (newline -> <br>)
            const formattedAnswer = data.answer.replace(/\\n/g, '<br>').replace(/\\*\\*(.*?)\\*\\*/g, '<strong>$1</strong>');

            // Tampilkan jawaban + sumber
            let sourcesHtml = '';
            if (data.sources && data.sources.length > 0) {
                sourcesHtml = `
                    <div class="sources">
                        <span>Sumber dokumen:</span>
                        ${data.sources.map(src => `<span class="source-tag">📄 ${escapeHtml(src)}</span>`).join('')}
                    </div>
                `;
            }

            answerContainer.innerHTML = `
                <div class="answer-card">
                    <div class="answer-header">
                         Jawaban
                    </div>
                    <div class="answer-content">
                        ${formattedAnswer}
                    </div>
                    ${sourcesHtml}
                </div>
            `;
        } catch (error) {
            console.error(error);
            answerContainer.innerHTML = `
                <div class="answer-card" style="border-left: 4px solid #ef4444;">
                    <div class="answer-content" style="color: #b91c1c;">
                        Terjadi kesalahan: ${escapeHtml(error.message)}<br>
                        Pastikan backend FastAPI berjalan dan Groq API key valid.
                    </div>
                </div>
            `;
        }
    }

    function escapeHtml(str) {
        if (!str) return '';
        return str.replace(/[&<>]/g, function(m) {
            if (m === '&') return '&amp;';
            if (m === '<') return '&lt;';
            if (m === '>') return '&gt;';
            return m;
        }).replace(/[\\uD800-\\uDBFF][\\uDC00-\\uDFFF]/g, function(c) {
            return c;
        });
    }

    askButton.addEventListener('click', askQuestion);
    userQuery.addEventListener('keypress', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            askQuestion();
        }
    });
</script>
</body>
</html>
"""

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)