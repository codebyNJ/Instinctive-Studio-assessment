from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import zipfile
import json
import os
import sqlite3
import PyPDF2
import re
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.tokenize import sent_tokenize
import time
import traceback
import uvicorn
import gradio as gr
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse

# Download NLTK data for sentence tokenization
nltk.download('punkt')

# Load sources.json
with open('sources.json', 'r') as f:
    sources = json.load(f)

# Pydantic models for request/response
class AskRequest(BaseModel):
    q: str
    k: int = 5
    mode: str = "answer"  # "answer" or "search"

class Context(BaseModel):
    text: str
    score: float
    title: str
    url: str
    vector_score: float
    keyword_score: float
    title_score: float
    hybrid_score: float
    cosine_score: float
    exact_matches: int

class AskResponse(BaseModel):
    answer: Optional[str] = None
    contexts: List[Context]
    reranker_used: bool = True

app = FastAPI(title="Industrial Safety Retrieval API",
              description="API for retrieving industrial safety information from PDF documents")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files for Gradio
app.mount("/static", StaticFiles(directory="static"), name="static")

class IndustrialSafetyRetrievalSystem:
    def __init__(self):
        print("Loading sentence transformer model...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        print("Model loaded successfully!")
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.db_path = 'safety_docs.db'
        self.chunk_id_mapping = []  # Maps FAISS index to database chunk ID
        self.setup_database()

    def get_db_connection(self):
        """Get a new database connection with proper settings"""
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn

    def setup_database(self):
        """Create database tables for chunks and metadata"""
        print("Setting up database...")
        conn = self.get_db_connection()
        cursor = conn.cursor()

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS sources (
                id INTEGER PRIMARY KEY,
                title TEXT,
                url TEXT,
                file_path TEXT
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY,
                source_id INTEGER,
                chunk_text TEXT,
                page_number INTEGER,
                chunk_index INTEGER,
                FOREIGN KEY (source_id) REFERENCES sources (id)
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS embeddings (
                chunk_id INTEGER PRIMARY KEY,
                embedding BLOB,
                FOREIGN KEY (chunk_id) REFERENCES chunks (id)
            )
        ''')

        conn.commit()
        conn.close()
        print("Database setup complete!")

    def clear_database(self):
        """Clear existing data from database"""
        max_retries = 5
        for attempt in range(max_retries):
            try:
                conn = self.get_db_connection()
                cursor = conn.cursor()

                # Disable foreign keys temporarily for faster deletion
                cursor.execute("PRAGMA foreign_keys = OFF")

                # Clear tables in reverse order to avoid foreign key constraints
                cursor.execute("DELETE FROM embeddings")
                cursor.execute("DELETE FROM chunks")
                cursor.execute("DELETE FROM sources")

                # Re-enable foreign keys
                cursor.execute("PRAGMA foreign_keys = ON")

                conn.commit()
                conn.close()
                print("Database cleared successfully")

                # Clear the mapping as well
                self.chunk_id_mapping = []
                return True

            except sqlite3.OperationalError as e:
                print(f"Database locked (attempt {attempt + 1}/{max_retries}), retrying...")
                time.sleep(2)  # Wait before retrying
                if attempt == max_retries - 1:
                    print(f"Failed to clear database after {max_retries} attempts: {e}")
                    return False

    def get_source_info(self, file_name):
        """Get proper source info from sources.json"""
        # Try to match the filename with sources.json entries
        file_key = file_name.replace('.pdf', '').replace('_', ' ').replace('-', ' ').lower()

        for source in sources:
            source_title = source.get('title', '').lower()
            if file_key in source_title or any(word in source_title for word in file_key.split() if len(word) > 3):
                return source.get('title', file_name), source.get('url', 'unknown')

        # Fallback to filename
        return file_name.replace('.pdf', ''), 'unknown'

    def extract_text_from_pdf(self, file_path):
        """Extract text from PDF file"""
        text = ""
        try:
            print(f"  Opening PDF: {os.path.basename(file_path)}")
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)

                if pdf_reader.is_encrypted:
                    print("  PDF is encrypted, trying to decrypt...")
                    try:
                        pdf_reader.decrypt('')
                        print("  PDF decrypted successfully!")
                    except:
                        print("  Could not decrypt PDF")
                        return text

                total_pages = len(pdf_reader.pages)
                print(f"  Total pages: {total_pages}")

                successful_pages = 0
                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        page_text = page.extract_text()
                        if page_text and page_text.strip():
                            text += f"\n--- PAGE {page_num + 1} ---\n"
                            text += page_text
                            successful_pages += 1
                        else:
                            text += f"\n--- PAGE {page_num + 1} (No text content) ---\n"
                    except Exception as page_error:
                        print(f"  Error on page {page_num + 1}: {page_error}")
                        text += f"\n--- PAGE {page_num + 1} (Error reading page) ---\n"

                print(f"  Successfully extracted text from {successful_pages}/{total_pages} pages")
                print(f"  Total text length: {len(text)} characters")

        except Exception as e:
            print(f"  Error reading PDF: {e}")
            print(f"  Traceback: {traceback.format_exc()}")
            return ""

        return text

    def chunk_text(self, text, max_chunk_size=500):
        """Split text into sensible chunks"""
        chunks = []

        if not text or not text.strip():
            print("  No text to chunk")
            return chunks

        # Clean the text
        text = re.sub(r'--- PAGE \d+ ---', '', text)
        text = re.sub(r'\(No text content\)', '', text)
        text = re.sub(r'\(Error reading page\)', '', text)
        text = text.strip()

        if not text:
            print("  Text is empty after cleaning")
            return chunks

        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        print(f"  Found {len(paragraphs)} paragraphs")

        for paragraph in paragraphs:
            if len(paragraph) <= max_chunk_size:
                chunks.append(paragraph)
            else:
                try:
                    sentences = sent_tokenize(paragraph)
                    current_chunk = ""
                    for sentence in sentences:
                        if len(current_chunk) + len(sentence) <= max_chunk_size:
                            current_chunk += " " + sentence if current_chunk else sentence
                        else:
                            if current_chunk:
                                chunks.append(current_chunk)
                            current_chunk = sentence
                    if current_chunk:
                        chunks.append(current_chunk)
                except:
                    # Fallback: split by words
                    words = paragraph.split()
                    current_chunk = []
                    current_length = 0

                    for word in words:
                        if current_length + len(word) + 1 <= max_chunk_size:
                            current_chunk.append(word)
                            current_length += len(word) + 1
                        else:
                            if current_chunk:
                                chunks.append(" ".join(current_chunk))
                            current_chunk = [word]
                            current_length = len(word)

                    if current_chunk:
                        chunks.append(" ".join(current_chunk))

        print(f"  Created {len(chunks)} chunks")
        if chunks:
            print(f"  Sample chunk: {chunks[0][:100]}...")
        return chunks

    def get_pdf_files(self):
        """Get all PDF files from the pdf_docs directory"""
        pdf_files = []
        pdf_dir = 'pdf_docs'

        if not os.path.exists(pdf_dir):
            print(f"Error: Directory '{pdf_dir}' not found!")
            return pdf_files

        for file_name in os.listdir(pdf_dir):
            if file_name.endswith('.pdf'):
                file_path = os.path.join(pdf_dir, file_name)
                pdf_files.append({
                    'file_path': file_path,
                    'file_name': file_name
                })

        return pdf_files

    def debug_database_state(self):
        """Debug function to check database state"""
        conn = self.get_db_connection()
        cursor = conn.cursor()

        print("\n=== DATABASE DEBUG INFO ===")

        # Check sources
        cursor.execute("SELECT COUNT(*) FROM sources")
        source_count = cursor.fetchone()[0]
        print(f"Sources in database: {source_count}")

        # Check chunks
        cursor.execute("SELECT COUNT(*) FROM chunks")
        chunk_count = cursor.fetchone()[0]
        print(f"Chunks in database: {chunk_count}")

        # Check embeddings
        cursor.execute("SELECT COUNT(*) FROM embeddings")
        embedding_count = cursor.fetchone()[0]
        print(f"Embeddings in database: {embedding_count}")

        # Check mapping
        print(f"Chunk ID mapping length: {len(self.chunk_id_mapping)}")

        # Show sample data
        if chunk_count > 0:
            cursor.execute("SELECT chunk_text FROM chunks LIMIT 1")
            sample_chunk = cursor.fetchone()
            if sample_chunk:
                print(f"Sample chunk text: {sample_chunk[0][:100]}...")

        conn.close()
        print("===========================\n")

    def process_documents(self):
        """Process all PDF documents and store in database"""
        print("Starting document processing...")

        # Clear database first
        if not self.clear_database():
            print("Warning: Could not clear database, proceeding anyway...")

        # Get all PDF files
        pdf_files = self.get_pdf_files()

        if not pdf_files:
            print("No PDF files found in pdf_docs directory!")
            return

        print(f"Found {len(pdf_files)} PDF files to process")

        all_embeddings = []
        processed_files = 0

        # Process each PDF file
        for pdf_info in pdf_files:
            file_path = pdf_info['file_path']
            file_name = pdf_info['file_name']

            if not os.path.exists(file_path):
                print(f"File not found: {file_path}")
                continue

            print(f"\n=== Processing: {file_name} ===")

            # Get a new database connection for this file
            conn = self.get_db_connection()
            cursor = conn.cursor()

            try:
                # Get proper source info from sources.json
                title, url = self.get_source_info(file_name)

                # Insert source into database
                cursor.execute(
                    "INSERT INTO sources (title, url, file_path) VALUES (?, ?, ?)",
                    (title, url, file_path)
                )
                source_id = cursor.lastrowid

                # Extract and chunk text
                text = self.extract_text_from_pdf(file_path)
                if not text or not text.strip():
                    print(f"  No text extracted from {file_name}")
                    conn.close()
                    continue

                chunks = self.chunk_text(text)
                if not chunks:
                    print(f"  No chunks created from {file_name}")
                    conn.close()
                    continue

                # Store chunks and generate embeddings
                for chunk_idx, chunk_text in enumerate(chunks):
                    cursor.execute(
                        "INSERT INTO chunks (source_id, chunk_text, page_number, chunk_index) VALUES (?, ?, ?, ?)",
                        (source_id, chunk_text, 1, chunk_idx)
                    )
                    chunk_id = cursor.lastrowid

                    # Generate embedding
                    embedding = self.model.encode([chunk_text])[0]

                    # Store embedding in database
                    cursor.execute(
                        "INSERT INTO embeddings (chunk_id, embedding) VALUES (?, ?)",
                        (chunk_id, embedding.tobytes())
                    )

                    # Add to our collections for FAISS
                    all_embeddings.append(embedding)
                    self.chunk_id_mapping.append(chunk_id)  # Map FAISS index to chunk ID

                conn.commit()
                processed_files += 1
                print(f"  ✓ Successfully processed {file_name}")

            except Exception as e:
                print(f"  ✗ Error processing {file_name}:")
                print(f"    Error: {e}")
                print(f"    Traceback: {traceback.format_exc()}")
                conn.rollback()
            finally:
                conn.close()

        # Debug database state after processing
        self.debug_database_state()

        # Create FAISS index with all embeddings
        if all_embeddings:
            try:
                print(f"\nCreating FAISS index with {len(all_embeddings)} embeddings...")
                embeddings_array = np.array(all_embeddings).astype('float32')
                print(f"Embeddings array shape: {embeddings_array.shape}")
                print(f"Chunk ID mapping length: {len(self.chunk_id_mapping)}")

                # Normalize embeddings for better cosine similarity
                faiss.normalize_L2(embeddings_array)

                # Use Inner Product index for normalized vectors (equivalent to cosine similarity)
                self.faiss_index = faiss.IndexFlatIP(embeddings_array.shape[1])
                self.faiss_index.add(embeddings_array)
                print(f"FAISS index created with {self.faiss_index.ntotal} vectors (using cosine similarity)")

            except Exception as e:
                print(f"Error creating FAISS index: {e}")
                print(f"FAISS traceback: {traceback.format_exc()}")
        else:
            print("No embeddings were generated!")

        print(f"\nProcessing complete: {processed_files}/{len(pdf_files)} files with {len(all_embeddings)} chunks")

    def search(self, query, top_k=10):
        """Search for relevant chunks with improved scoring"""
        print(f"\nSearching for: '{query}'")

        if not hasattr(self, 'faiss_index') or self.faiss_index.ntotal == 0:
            print("No FAISS index available!")
            return []

        print(f"FAISS index has {self.faiss_index.ntotal} vectors")
        print(f"Chunk ID mapping has {len(self.chunk_id_mapping)} entries")

        # Vector similarity search with normalized query
        query_embedding = self.model.encode([query])[0].astype('float32').reshape(1, -1)
        faiss.normalize_L2(query_embedding)  # Normalize query for cosine similarity
        scores, indices = self.faiss_index.search(query_embedding, min(top_k * 3, self.faiss_index.ntotal))

        print(f"FAISS search returned {len(indices[0])} results")

        # Get chunk details using the mapping
        conn = self.get_db_connection()
        cursor = conn.cursor()
        results = []

        for faiss_idx, score in zip(indices[0], scores[0]):
            # Skip invalid indices
            if faiss_idx >= len(self.chunk_id_mapping) or faiss_idx < 0:
                print(f"Skipping invalid FAISS index: {faiss_idx}")
                continue

            # Get the actual chunk ID from our mapping
            chunk_id = self.chunk_id_mapping[faiss_idx]

            cursor.execute('''
                SELECT c.id, c.chunk_text, s.title, s.url
                FROM chunks c
                JOIN sources s ON c.source_id = s.id
                WHERE c.id = ?
            ''', (chunk_id,))

            row = cursor.fetchone()
            if row:
                chunk_id, chunk_text, title, url = row

                # Vector score is now cosine similarity (0 to 1, higher is better)
                vector_score = max(0, float(score))  # Ensure non-negative

                # Enhanced keyword scoring
                query_terms = [term.lower().strip() for term in query.split() if len(term.strip()) > 2]
                chunk_text_lower = chunk_text.lower()

                # Exact matches
                exact_matches = sum(1 for term in query_terms if term in chunk_text_lower)

                # Partial matches (stemming-like)
                partial_matches = 0
                for term in query_terms:
                    if len(term) > 4:  # Only for longer terms
                        stem = term[:4]  # Simple stemming
                        if stem in chunk_text_lower and term not in chunk_text_lower:
                            partial_matches += 0.5

                # Calculate keyword score with bonuses
                if query_terms:
                    keyword_score = (exact_matches + partial_matches) / len(query_terms)
                    # Bonus for multiple matches in close proximity
                    if exact_matches > 1:
                        keyword_score *= 1.2
                else:
                    keyword_score = 0

                # Context relevance score (title matching)
                title_score = 0
                if title and query_terms:
                    title_lower = title.lower()
                    title_matches = sum(1 for term in query_terms if term in title_lower)
                    title_score = title_matches / len(query_terms)

                # Combined hybrid score with better weighting
                # Increase vector weight since embeddings are generally more reliable
                hybrid_score = (0.6 * vector_score +
                                0.3 * keyword_score +
                                0.1 * title_score)

                # Boost score for very relevant chunks
                if keyword_score > 0.5:  # High keyword match
                    hybrid_score *= 1.15
                if vector_score > 0.8:  # High semantic similarity
                    hybrid_score *= 1.1

                # Ensure score doesn't exceed 1.0
                hybrid_score = min(hybrid_score, 1.0)

                results.append({
                    'chunk_id': chunk_id,
                    'chunk_text': chunk_text,
                    'title': title,
                    'url': url,
                    'vector_score': vector_score,
                    'keyword_score': keyword_score,
                    'title_score': title_score,
                    'hybrid_score': hybrid_score,
                    'cosine_score': score,
                    'exact_matches': exact_matches
                })
            else:
                print(f"No chunk found for ID {chunk_id}")

        conn.close()

        print(f"Found {len(results)} matching chunks")

        # Show top results for debugging
        if results:
            print("Top 5 results with improved scoring:")
            for i, result in enumerate(results[:5]):
                print(f"  {i + 1}. Hybrid: {result['hybrid_score']:.3f} | Vector: {result['vector_score']:.3f} | "
                      f"Keyword: {result['keyword_score']:.3f} | Exact: {result['exact_matches']}")
                print(f"      Cosine: {result['cosine_score']:.3f}")
                print(f"      Text: {result['chunk_text'][:100]}...")
                print()

        results.sort(key=lambda x: x['hybrid_score'], reverse=True)
        return results[:top_k]

    def answer_question(self, question, top_k=5, confidence_threshold=0.4):
        """Generate answer based on retrieved chunks with abstention logic"""
        print(f"\nAnswering question: '{question}'")
        relevant_chunks = self.search(question, top_k)

        if not relevant_chunks:
            return "I couldn't find any relevant information in the industrial safety documents to answer this question. Please try rephrasing your question or asking about a different safety topic."

        # Check if we should abstain based on confidence
        best_score = relevant_chunks[0]['hybrid_score']
        avg_score = sum(chunk['hybrid_score'] for chunk in relevant_chunks[:3]) / min(3, len(relevant_chunks))

        print(f"Best score: {best_score:.3f}, Average top-3 score: {avg_score:.3f}")

        if best_score < confidence_threshold:
            return f"I found some potentially related content (confidence: {best_score:.3f}), but I'm not confident it adequately addresses your question about '{question}'. The retrieved information may not be specific enough. Please try a more specific question or different keywords related to industrial safety."

        print(f"Found {len(relevant_chunks)} relevant chunks with good confidence")

        # Create grounded answer
        answer_parts = []
        citations = []
        seen_sources = set()

        # Use top 3 chunks for answer
        for i, chunk in enumerate(relevant_chunks[:3]):
            # Add chunk content
            chunk_text = chunk['chunk_text'].strip()
            if chunk_text:
                answer_parts.append(f"According to the safety documentation: {chunk_text}")

            # Add unique citations
            source_key = f"{chunk['title']}|{chunk['url']}"
            if source_key not in seen_sources:
                citations.append(f"[{len(citations) + 1}] {chunk['title']} - {chunk['url']}")
                seen_sources.add(source_key)

        if not answer_parts:
            return "I found potentially relevant documents but couldn't extract clear information to answer your question. Please try rephrasing with more specific safety-related terms."

        # Construct final answer
        answer = f"Based on the industrial safety documentation:\n\n"
        answer += "\n\n".join(answer_parts)

        if citations:
            answer += f"\n\nSources:\n" + "\n".join(citations)

        # Add confidence note for borderline cases
        if best_score < 0.6:
            answer += f"\n\nNote: Answer confidence is moderate ({best_score:.2f}). Please verify with additional sources if this is for critical safety decisions."

        return answer


# Global system instance
safety_system = None

@app.on_event("startup")
async def startup_event():
    """Initialize the system on startup"""
    global safety_system
    print("Setting up industrial safety retrieval system...")
    safety_system = IndustrialSafetyRetrievalSystem()
    print("Processing documents...")
    safety_system.process_documents()
    print("System ready!")

@app.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest):
    """Endpoint to ask questions about industrial safety"""
    global safety_system

    if safety_system is None:
        raise HTTPException(status_code=503, detail="System not initialized yet")

    try:
        if request.mode == "search":
            # Return search results only
            results = safety_system.search(request.q, request.k)
            contexts = [
                Context(
                    text=result['chunk_text'],
                    score=result['hybrid_score'],
                    title=result['title'],
                    url=result['url'],
                    vector_score=result['vector_score'],
                    keyword_score=result['keyword_score'],
                    title_score=result['title_score'],
                    hybrid_score=result['hybrid_score'],
                    cosine_score=result['cosine_score'],
                    exact_matches=result['exact_matches']
                )
                for result in results
            ]
            return AskResponse(answer=None, contexts=contexts, reranker_used=True)

        else:  # answer mode
            # Generate answer with contexts
            results = safety_system.search(request.q, request.k)
            answer = safety_system.answer_question(request.q, request.k)

            contexts = [
                Context(
                    text=result['chunk_text'],
                    score=result['hybrid_score'],
                    title=result['title'],
                    url=result['url'],
                    vector_score=result['vector_score'],
                    keyword_score=result['keyword_score'],
                    title_score=result['title_score'],
                    hybrid_score=result['hybrid_score'],
                    cosine_score=result['cosine_score'],
                    exact_matches=result['exact_matches']
                )
                for result in results
            ]

            return AskResponse(answer=answer, contexts=contexts, reranker_used=True)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    global safety_system
    if safety_system is None or not hasattr(safety_system, 'faiss_index'):
        return {"status": "initializing"}

    return {
        "status": "ready",
        "documents_processed": len(safety_system.chunk_id_mapping) if safety_system else 0,
        "faiss_index_size": safety_system.faiss_index.ntotal if hasattr(safety_system, 'faiss_index') else 0
    }

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Industrial Safety Retrieval API",
        "endpoints": {
            "POST /ask": "Ask questions about industrial safety",
            "GET /health": "Check system health status",
            "GET /": "This information page"
        },
        "parameters": {
            "q": "Question to ask",
            "k": "Number of results to return (default: 5)",
            "mode": "'answer' for full answer or 'search' for contexts only (default: 'answer')"
        }
    }

# Gradio Interface
def create_gradio_interface():
    """Create Gradio interface for the safety retrieval system"""
    
    def gradio_ask_question(question, num_results=5, mode="answer"):
        """Wrapper function for Gradio interface"""
        if safety_system is None:
            return "System not initialized yet. Please wait...", []
        
        try:
            response = safety_system.search(question, num_results)
            
            if mode == "answer":
                answer = safety_system.answer_question(question, num_results)
                contexts = [
                    {
                        "text": result['chunk_text'],
                        "score": result['hybrid_score'],
                        "title": result['title'],
                        "url": result['url'],
                        "confidence": f"{result['hybrid_score']:.3f}"
                    }
                    for result in response
                ]
                return answer, contexts
            else:
                contexts = [
                    {
                        "text": result['chunk_text'],
                        "score": result['hybrid_score'],
                        "title": result['title'],
                        "url": result['url'],
                        "confidence": f"{result['hybrid_score']:.3f}"
                    }
                    for result in response
                ]
                return "Search results:", contexts
                
        except Exception as e:
            return f"Error: {str(e)}", []
    
    # Create Gradio interface
    with gr.Blocks(title="Industrial Safety Q&A", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🛡️ Industrial Safety Document Q&A")
        gr.Markdown("Ask questions about industrial safety standards and procedures")
        
        with gr.Row():
            with gr.Column(scale=2):
                question = gr.Textbox(
                    label="Question",
                    placeholder="e.g., What are the electrical safety requirements?",
                    lines=2
                )
                
                with gr.Row():
                    num_results = gr.Slider(
                        minimum=1,
                        maximum=10,
                        value=5,
                        step=1,
                        label="Number of results"
                    )
                    mode = gr.Radio(
                        choices=["answer", "search"],
                        value="answer",
                        label="Response Mode"
                    )
                
                submit_btn = gr.Button("Ask Question", variant="primary")
            
            with gr.Column(scale=3):
                answer_output = gr.Textbox(
                    label="Answer",
                    lines=6,
                    interactive=False
                )
                
                contexts_output = gr.JSON(
                    label="Supporting Contexts",
                    interactive=False
                )
        
        # Examples
        gr.Examples(
            examples=[
                ["What are the electrical safety requirements in industrial settings?", 5, "answer"],
                ["How should lockout tagout procedures be implemented?", 3, "answer"],
                ["What PPE is required for chemical handling?", 4, "search"],
                ["What are the emergency procedures for fire incidents?", 5, "answer"]
            ],
            inputs=[question, num_results, mode]
        )
        
        # Event handling
        submit_btn.click(
            fn=gradio_ask_question,
            inputs=[question, num_results, mode],
            outputs=[answer_output, contexts_output]
        )
        
        question.submit(
            fn=gradio_ask_question,
            inputs=[question, num_results, mode],
            outputs=[answer_output, contexts_output]
        )
    
    return demo

# Create Gradio app
gradio_app = create_gradio_interface()

# Mount Gradio interface
app = gr.mount_gradio_app(app, gradio_app, path="/gradio")

@app.get("/gradio_redirect")
async def gradio_redirect():
    """Redirect to Gradio interface"""
    return HTMLResponse("""
    <html>
        <head>
            <meta http-equiv="refresh" content="0; url='/gradio'" />
        </head>
        <body>
            <p>Redirecting to <a href="/gradio">Gradio Interface</a></p>
        </body>
    </html>
    """)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)