# Project RAG-based Document Question Answering

A Django web application that lets users upload multiple documents (PDF, DOCX, TXT) and ask questions about their content.  
It uses a **hybrid retrieval** pipeline (dense embeddings with Chroma + BM25 lexical search) fused via **Reciprocal Rank Fusion**, then generates answers with an LLM from OpenRouter.

## Features

-  Upload, edit, and delete documents via admin panel   
-  Automatic text extraction and chunking  
-  Hybrid retrieval (Chroma vector store + BM25) for accurate context retrieval  
-  LLM-powered answer generation (OpenRouter) with source citations  
-  Fully Dockerized for easy deployment  
-  REST API for integration into other applications  

## Tech Stack

- **Backend:** Django 6.0, Django REST Framework  
- **Vector DB:** Chroma (persistent)  
- **Embeddings:** Sentence‑Transformers (`all-MiniLM-L6-v2`)  
- **LLM:** OpenRouter (`nvidia/nemotron-3-super-120b-a12b:free`)  
- **Text processing:** Pypdf, python-docx, LangChain  
- **Deployment:** Docker, Docker Compose 

## Setup & Running Locally

### Prerequisites
- Python 3.10+
- pip
- Git

## License

[MIT](LICENSE) .
