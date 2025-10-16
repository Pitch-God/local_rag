"""
Configuration file for Local RAG System
Optimized for RTX 3080 Ti (16GB VRAM)
"""

import os
from pathlib import Path

# ==================== PATHS ====================

# Project root directory
PROJECT_ROOT = Path(__file__).parent

# Data directories
DOCUMENTS_DIR = PROJECT_ROOT / "documents"
CHROMA_DB_DIR = PROJECT_ROOT / "chroma_db"
CHUNKS_DIR = PROJECT_ROOT / "chunks"

# Ensure directories exist
DOCUMENTS_DIR.mkdir(exist_ok=True)
CHROMA_DB_DIR.mkdir(exist_ok=True)
CHUNKS_DIR.mkdir(exist_ok=True)

# ==================== COLLECTIONS ====================

# Active collection name
ACTIVE_COLLECTION = "flight-optimization"

# Collection definitions
COLLECTIONS = {
    "flight-optimization": {
        "name": "Charter Flight Optimization"
    },
    "ml-research": {
        "name": "ML Research Project"
    },
    "flexx": {
        "name": "FLEXX System"
    }
}

# ==================== MODELS ====================

# Embedding Model
EMBEDDING_MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
EMBEDDING_DEVICE = "cuda"  # or "cpu"
EMBEDDING_BATCH_SIZE = 32  # Optimal for RTX 3080 Ti

# Reranker Model
RERANKER_MODEL_NAME = "Qwen/Qwen3-Reranker-0.6B"
RERANKER_DEVICE = "cuda"  # or "cpu"

# LLM via Ollama
OLLAMA_MODEL = "phi4-mini:3.8b"
OLLAMA_TEMPERATURE = 0.2
OLLAMA_NUM_GPU = 1

# ==================== CHUNKING ====================

# Text Splitting Configuration
CHUNK_SIZE = 2048  # tokens
CHUNK_OVERLAP = 307  # ~15% overlap
# Removed chunk separators as requested - use default recursive splitting
CHUNK_SEPARATORS = ["\n\n\n\n"]  # Will use RecursiveCharacterTextSplitter defaults

# ==================== RETRIEVAL ====================

# Hybrid Search Configuration
BM25_K = 10  # Number of documents to retrieve with BM25
VECTOR_K = 10  # Number of documents to retrieve with vector search

# Ensemble Weights (must sum to 1.0)
BM25_WEIGHT = 0.4  # 40% weight for keyword search
VECTOR_WEIGHT = 0.6  # 60% weight for semantic search

# Query Expansion
ENABLE_QUERY_EXPANSION = True
NUM_QUERY_VARIATIONS = 2  # Number of query variations to generate
INCLUDE_ORIGINAL_QUERY = True

# Reranking
ENABLE_RERANKING = True
RERANK_TOP_N = 3  # Final number of documents after reranking
RERANK_INPUT_K = 20  # Number of documents to send to reranker (from retrieval)
RERANK_BATCH_SIZE = 8  # Process 8 documents at a time to avoid OOM
RERANK_MAX_LENGTH = 2048  # Qwen3-Reranker supports 2048 context length

# ==================== CHROMADB ====================

# Collection Configuration
COLLECTION_NAME = "qwen_rag"

# HNSW Parameters (Optimized for RTX 3080 Ti)
HNSW_M = 16  # Max connections per node (16-24 recommended)
HNSW_CONSTRUCTION_EF = 100  # Construction expansion factor (100-200)
HNSW_SEARCH_EF = 100  # Search expansion factor (100-150)
HNSW_BATCH_SIZE = 1000  # Batch size for indexing
HNSW_SPACE = "cosine"  # Distance metric: "cosine", "l2", or "ip"

# ==================== PROMPTS ====================

# Query Expansion Prompt
QUERY_EXPANSION_PROMPT = """You are a search query expert. Generate diverse query variations to improve document retrieval.

Original question: {query}

Generate exactly {n_variations} variations:

1. TECHNICAL: Use domain-specific terminology
2. SIMPLE: Use everyday language
3. SPECIFIC: Focus on details and edge cases

Rules:
- Keep the same intent as the original question
- Don't add assumptions or new information
- Make each variation unique and different
- Output only the questions, one per line

Variations:"""

# RAG Generation Prompt
RAG_PROMPT_TEMPLATE = """You are a helpful AI assistant. Use the following context to answer the question accurately and concisely.

Context:
{context}

Question: {question}

Instructions:
- Answer based ONLY on the provided context
- If the context doesn't contain enough information, say so
- Be specific and cite relevant parts when possible
- Keep your answer clear and well-structured

Answer:"""

# Metadata Extraction Prompt
METADATA_EXTRACTION_PROMPT = """Analyze this document and extract structured metadata.

Document filename: {filename}
Document content (first 2000 chars):
{document_preview}

Extract the following in JSON format:
{{
  "document_type": "pdf|technical_doc|chat_log|code|research|other",
  "title": "descriptive title (5-10 words)",
  "summary": "one sentence summary (max 50 words)",
  "topics": ["3-5 main topics or keywords"]
}}

Output only valid JSON, no additional text:"""

# ==================== PERFORMANCE ====================

# Memory Management
ENABLE_MEMORY_CLEANUP = True  # Clear CUDA cache between operations
MEMORY_CLEANUP_FREQUENCY = 5  # Clear every N operations

# Batch Processing
INDEXING_BATCH_SIZE = 500  # Documents per batch during indexing
MAX_WORKERS = 4  # For parallel processing

# ==================== LOGGING ====================

# Logging Configuration
LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR
ENABLE_PROGRESS_BARS = True
VERBOSE = True

# Performance Monitoring
TRACK_LATENCY = True
TRACK_VRAM_USAGE = True

# ==================== ADVANCED ====================

# Deduplication
DEDUP_METHOD = "content_hash"  # "content_hash" or "embedding_similarity"
EMBEDDING_SIMILARITY_THRESHOLD = 0.95  # For embedding-based dedup

# Query Processing
ENABLE_PARALLEL_RETRIEVAL = True  # Parallel retrieval for query variations
QUERY_TIMEOUT_SECONDS = 15  # Maximum time for query expansion
LLM_REQUEST_TIMEOUT = 15  # Timeout for individual LLM calls

# Document Processing
SUPPORTED_FILE_TYPES = [".pdf", ".txt", ".docx", ".csv"]
MAX_FILE_SIZE_MB = 50  # Maximum file size to process

# Metadata Extraction
ENABLE_METADATA_EXTRACTION = True  # Use LLM to extract document metadata
METADATA_PREVIEW_LENGTH = 2000  # Characters to send to LLM for metadata extraction
METADATA_EXTRACTION_TIMEOUT = 30  # Seconds

# ==================== GPU OPTIMIZATION ====================

# VRAM Optimization for RTX 3080 Ti (16GB)
USE_FP16_EMBEDDINGS = False  # Set to True if VRAM is limited
GRADIENT_CHECKPOINTING = False  # Not needed for inference

# Batch size optimization
# Adjust based on available VRAM
# Current settings: ~8-10GB VRAM usage
# Embeddings: ~6-8GB
# Reranker: ~2-3GB
# LLM: ~4-5GB (via Ollama, separate process)

# ==================== HELPER FUNCTIONS ====================

def get_chromadb_settings():
    """Get ChromaDB collection settings"""
    return {
        "hnsw:M": HNSW_M,
        "hnsw:construction_ef": HNSW_CONSTRUCTION_EF,
        "hnsw:search_ef": HNSW_SEARCH_EF,
        "hnsw:batch_size": HNSW_BATCH_SIZE,
        "hnsw:space": HNSW_SPACE
    }

def get_embedding_config():
    """Get embedding model configuration"""
    return {
        "model_name": EMBEDDING_MODEL_NAME,
        "model_kwargs": {"device": EMBEDDING_DEVICE},
        "encode_kwargs": {
            "batch_size": EMBEDDING_BATCH_SIZE,
            "normalize_embeddings": True
        }
    }

def get_text_splitter_config():
    """Get text splitter configuration"""
    config = {
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "length_function": len
    }
    # Only add separators if defined
    if CHUNK_SEPARATORS is not None:
        config["separators"] = CHUNK_SEPARATORS
    return config

def print_config():
    """Print current configuration"""
    print("=" * 60)
    print("LOCAL RAG SYSTEM CONFIGURATION")
    print("=" * 60)
    print(f"\nCollection: {ACTIVE_COLLECTION}")
    if ACTIVE_COLLECTION in COLLECTIONS:
        print(f"  Name: {COLLECTIONS[ACTIVE_COLLECTION]['name']}")
    print(f"\nModels:")
    print(f"  Embedding: {EMBEDDING_MODEL_NAME}")
    print(f"  Reranker: {RERANKER_MODEL_NAME}")
    print(f"  LLM: {OLLAMA_MODEL} (via Ollama)")
    print(f"\nChunking:")
    print(f"  Size: {CHUNK_SIZE} tokens")
    print(f"  Overlap: {CHUNK_OVERLAP} tokens")
    print(f"\nRetrieval:")
    print(f"  BM25 Top-K: {BM25_K}")
    print(f"  Vector Top-K: {VECTOR_K}")
    print(f"  Weights: {BM25_WEIGHT}/{VECTOR_WEIGHT} (BM25/Vector)")
    print(f"  Query Expansion: {ENABLE_QUERY_EXPANSION} ({NUM_QUERY_VARIATIONS} variations)")
    print(f"  Reranking: {ENABLE_RERANKING} (Top {RERANK_TOP_N})")
    print(f"\nChromaDB:")
    print(f"  M: {HNSW_M}")
    print(f"  Construction EF: {HNSW_CONSTRUCTION_EF}")
    print(f"  Search EF: {HNSW_SEARCH_EF}")
    print(f"  Distance: {HNSW_SPACE}")
    print(f"\nPerformance:")
    print(f"  Embedding Batch: {EMBEDDING_BATCH_SIZE}")
    print(f"  Indexing Batch: {INDEXING_BATCH_SIZE}")
    print(f"  Reranker Max Length: {RERANK_MAX_LENGTH}")
    print(f"  Device: {EMBEDDING_DEVICE}")
    print("=" * 60)

if __name__ == "__main__":
    print_config()