# Industrial Safety RAG System

A Retrieval-Augmented Generation (RAG) system for industrial safety documentation, built with FastAPI, FAISS, and Sentence Transformers. This system allows users to query a knowledge base of industrial safety standards and regulations.

## Features

- **Document Processing**: Automatically processes PDF documents from the `pdf_docs` directory
- **Vector Search**: Uses FAISS for efficient similarity search with sentence embeddings
- **Hybrid Search**: Combines vector similarity with keyword matching for improved results
- **REST API**: FastAPI-based endpoints for searching and question answering
- **SQLite Storage**: Persists document chunks and metadata for efficient retrieval

## Setup

1. **Prerequisites**:
   - Python 3.8+
   - pip (Python package manager)

2. **Install dependencies**:
   ```bash
   pip install fastapi uvicorn python-multipart sentence-transformers faiss-cpu scikit-learn nltk PyPDF2
   ```

3. **Download NLTK data**:
   ```bash
   python -c "import nltk; nltk.download('punkt')"
   ```

4. **Add PDFs**:
   - Place your PDF documents in the `pdf_docs` directory
   - The system will automatically process them on first run

## Running the System

1. **Start the API server**:
   ```bash
   uvicorn app:app --reload --host 0.0.0.0 --port 8000
   ```

2. **Access the API**
You can test the API at: [https://codenj-instinctive-studio-assessment.hf.space](https://codenj-instinctive-studio-assessment.hf.space)

## API Endpoints

- `GET /`: API information and version
- `GET /health`: Health check endpoint
- `POST /ask`: Ask a question to the system

## Example Requests

### Simple Query
```bash
curl -X 'POST' \
  'http://localhost:8000/ask' \
  -H 'Content-Type: application/json' \
  -d '{
    "q": "What are the key requirements for machine safety?",
    "k": 3,
    "mode": "answer"
  }'
```

### Complex Query with Specific Requirements
```bash
curl -X 'POST' \
  'http://localhost:8000/ask' \
  -H 'Content-Type: application/json' \
  -d '{
    "q": "Compare the safety requirements between EN ISO 13849-1:2023 and the previous version regarding performance levels",
    "k": 5,
    "mode": "search"
  }'
```

## Project Structure

- `app.py`: Main FastAPI application with all endpoints and core logic
- `sources.json`: List of source documents with titles and URLs
- `safety_docs.db`: SQLite database storing document chunks and metadata
- `pdf_docs/`: Directory containing source PDF documents

## Results

The system provides results with the following scoring metrics:
- `vector_score`: Semantic similarity score from FAISS
- `keyword_score`: TF-IDF based keyword matching score
- `title_score`: Relevance based on document title
- `hybrid_score`: Combined score of all metrics
- `cosine_score`: Direct cosine similarity between query and chunk

## What I Learned

Building this RAG system provided valuable insights into several areas:

1. **Document Processing**: Learned effective techniques for chunking and processing technical PDFs while maintaining context and structure.

2. **Hybrid Search**: Implemented a combination of vector search and keyword matching to improve result relevance, especially for technical queries where both semantic meaning and specific terminology are important.

3. **Performance Optimization**: Gained experience with FAISS for efficient similarity search and learned strategies for balancing between search accuracy and response time.

4. **API Design**: Developed a clean, well-documented API that makes it easy to integrate the RAG system with other applications.

## License

This project is licensed under the MIT License - see the LICENSE file for details.
