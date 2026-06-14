import os
import time
from typing import List, Dict, Tuple
from django.conf import settings

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents  import Document as LCDocument
from langchain_community.retrievers import BM25Retriever
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from .models import Document, Question

# Global singletons (safe for dev; for prod, manage lifecycle explicitly)
_embeddings = None
_vectorstore = None
_llm = None
_prompt = None
_chain = None

def reset_vectorstore():
    """Completely reset the Chroma vector store (delete collection + singleton)."""
    global _vectorstore
    if _vectorstore is not None:
        try:
            _vectorstore.delete_collection()
        except Exception:
            pass
    _vectorstore = None

def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL_NAME)
    return _embeddings

def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        os.makedirs(settings.CHROMA_DB_DIR, exist_ok=True)
        _vectorstore = Chroma(
            collection_name="docqa",
            embedding_function=get_embeddings(),
            persist_directory=settings.CHROMA_DB_DIR,
        )
    else:
        # Safety: if collection was deleted externally, force recreation
        try:
            _vectorstore._collection.count()   # quick health check
        except Exception:
            _vectorstore = None
            return get_vectorstore()
    return _vectorstore

def get_llm():
    global _llm
    if _llm is None:
        api_key = settings.OPENROUTER_API_KEY
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY missing in .env")
        _llm = ChatOpenAI(
            model=settings.OPENROUTER_MODEL,
            temperature=0.2,
            max_retries=3,
            timeout=60,
            api_key=api_key,
            base_url=settings.OPENROUTER_BASE_URL,
            default_headers={
                "HTTP-Referer": "http://localhost",
                "X-Title": "Django RAG DocQA",
            },
        )
    return _llm

def get_chain():
    global _prompt, _chain
    if _chain is None:
        _prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant. Use ONLY the provided context to answer. If the answer is not in the context, say: I don't know."),
            ("human", "Context:\n-----\n{context}\n-----\nQuestion: {question}\nAnswer:")
        ])
        _chain = _prompt | get_llm() | StrOutputParser()
    return _chain

def chunk_text(full_text: str) -> List[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP
    )
    if not full_text or not full_text.strip():
        return []
    return splitter.split_text(full_text)

def ingest_document(doc: Document):
    """
    Chunk and add a single Document instance into Chroma with metadata and stable IDs.
    """
    if not doc.full_text or doc.full_text.startswith("[Extraction error"):
        return []
    vs = get_vectorstore()
    chunks = chunk_text(doc.full_text)
    if not chunks:
        return []
    ids = [f"doc-{doc.id}-chunk-{i}" for i in range(len(chunks))]
    metadatas = [{"document_id": doc.id, "title": doc.title, "chunk_index": i} for i in range(len(chunks))]
    vs.add_texts(texts=chunks, metadatas=metadatas, ids=ids)
    #vs.persist()

def delete_document_chunks(document_id: int):
    """
    Delete all Chroma entries for a given document_id.
    """
    vs = get_vectorstore()
    # Where filter is supported by Chroma
    vs.delete(where={"document_id": document_id})
    vs.persist()

def get_all_docs_as_langchain_documents() -> List[LCDocument]:
    """
    For BM25 lexical retrieval, build an in-memory corpus from Chroma.
    """
    vs = get_vectorstore()
    data = vs.get(
        include=["documents", "metadatas"]
    )
    docs = []
    for text, meta, id in zip(data["documents"], data["metadatas"], data["ids"]):
        docs.append(LCDocument(page_content=text, metadata=meta))
    return docs


def hybrid_search(query: str, top_k: int = 6) -> List[Tuple[LCDocument, float]]:
    """
    Dense retrieval from Chroma + BM25 lexical retrieval, fused via Reciprocal Rank Fusion.
    Returns a list of (Document, fused_score) sorted descending by score.
    """
    vs = get_vectorstore()

    # Dense candidates (text + metadata)
    dense_docs = vs.similarity_search_with_relevance_scores(query, k=max(top_k, 10))
    # Convert to a uniform (doc, score) list
    dense_ranked = [(LCDocument(page_content=d[0].page_content, metadata=d[0].metadata), float(d[1])) for d in dense_docs]

    # Lexical candidates using BM25 on entire corpus 
    corpus = get_all_docs_as_langchain_documents()
    if corpus:
        bm25 = BM25Retriever.from_documents(corpus)
        bm25.k = max(top_k, 10)
        lexical_docs = bm25.invoke(query)
        # BM25 returns docs but not numeric scores in LangChain retriever; approximate by rank
        lexical_ranked = [(doc, 1.0) for doc in lexical_docs]
    else:
        lexical_ranked = []

    # Build ID keys to fuse (use stable id from metadata if present)
    def key_of(doc: LCDocument) -> str:
        m = doc.metadata or {}
        return f"doc-{m.get('document_id','na')}-chunk-{m.get('chunk_index','na')}"

    # Index by key with ranks
    rrf_scores = {}
    k_rrf = 60.0  # typical constant in literature
    # Dense: treat list order as rank
    for rank, (doc, _) in enumerate(dense_ranked):
        key = key_of(doc)
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (k_rrf + rank + 1)
    # Lexical: list order as rank
    for rank, (doc, _) in enumerate(lexical_ranked):
        key = key_of(doc)
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (k_rrf + rank + 1)

    # Merge documents by key (prefer dense text/metadata if duplicates)
    doc_by_key = {}
    for doc, _ in dense_ranked:
        doc_by_key[key_of(doc)] = doc
    for doc, _ in lexical_ranked:
        doc_by_key.setdefault(key_of(doc), doc)

    # Build fused ranked list
    fused = sorted([(doc_by_key[k], score) for k, score in rrf_scores.items()], key=lambda x: x[1], reverse=True)
    return fused[:top_k]

def build_context_and_citations(items: List[Tuple[LCDocument, float]]) -> Tuple[str, List[dict]]:
    parts = []
    cites = []
    for doc, score in items:
        meta = doc.metadata or {}
        parts.append(doc.page_content)
        cites.append({
            "document_id": meta.get("document_id"),
            "title": meta.get("title"),
            "chunk_index": meta.get("chunk_index"),
            "score": float(score),
        })
    context = "\n\n".join(parts)
    return context, cites

def generate_answer(question: str, context: str) -> str:
    chain = get_chain()
    out = chain.invoke({"context": context, "question": question}).strip()
    return out or "I don't know."

def answer_question(q: Question):
    """
    Retrieve, generate, and persist results for a Question.
    """
    q.status = "NEW"
    q.save(update_fields=["status"])

    t0 = time.time()
    retrieved = hybrid_search(q.question_text, top_k=max(2, q.top_k))
    context, citations = build_context_and_citations(retrieved)
    q.retrieved_context = context

    if not context.strip():
        q.answer_text = "I don't know."
        q.citations = []
        q.model_name = settings.OPENROUTER_MODEL
        q.status = "ANSWERED"
        q.latency_ms = int((time.time() - t0) * 1000)
        q.save(update_fields=["retrieved_context", "answer_text", "citations", "model_name", "status", "latency_ms"])
        return

    answer = generate_answer(q.question_text, context)
    q.answer_text = answer
    q.citations = citations
    q.model_name = settings.OPENROUTER_MODEL
    q.status = "ANSWERED"
    q.latency_ms = int((time.time() - t0) * 1000)
    q.save(update_fields=["retrieved_context", "answer_text", "citations", "model_name", "status", "latency_ms"])