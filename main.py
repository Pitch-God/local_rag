"""
Enhanced Local RAG System
Features: Hybrid Search (BM25 + Vector) + Query Expansion + Reranking
Optimized for RTX 3080 Ti (16GB VRAM)
"""

import os
import pickle
import torch
import torch.nn.functional as F
from typing import List, Dict, Optional
import hashlib
import json
from datetime import datetime

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_core.prompts import PromptTemplate

# Use new packages to avoid deprecation warnings
try:
    from langchain_ollama import OllamaLLM
    from langchain_chroma import Chroma
except ImportError:
    # Fallback to deprecated versions if new packages not installed
    from langchain_community.llms import Ollama as OllamaLLM
    from langchain_community.vectorstores import Chroma
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel
import numpy as np
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

import config

# ==================== EMBEDDING WITH LAST TOKEN POOLING ====================

def last_token_pool(last_hidden_states, attention_mask):
    """
    Pool embeddings using the last token (EOS token) as recommended by Qwen3-Embedding
    """
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1, :]
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


class QwenEmbeddingsFlashAttention:
    """Qwen 3 Embeddings with Flash Attention 2 and proper last-token pooling"""

    def __init__(self, model_name=None, model_kwargs=None, encode_kwargs=None, cache_folder=None, **kwargs):
        # Extract configuration
        self.model_name = model_name or config.EMBEDDING_MODEL_NAME
        self.cache_folder = cache_folder
        self.model_kwargs = model_kwargs or {'device': 'cuda'}
        self.encode_kwargs = encode_kwargs or {}
        self.multi_process = kwargs.get('multi_process', False)

        print(f"Loading embedding model with Flash Attention 2: {self.model_name}")

        # Load tokenizer with left padding (required for batch encoding)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            padding_side='left',
            cache_dir=self.cache_folder
        )

        # Load model with Flash Attention 2
        try:
            self.client = AutoModel.from_pretrained(
                self.model_name,
                attn_implementation="flash_attention_2",
                torch_dtype=torch.float16,
                cache_dir=self.cache_folder
            ).cuda()
            print("✓ Flash Attention 2 enabled for embeddings")
        except Exception as e:
            print(f"⚠ Flash Attention 2 failed, falling back to standard: {e}")
            self.client = AutoModel.from_pretrained(
                self.model_name,
                cache_dir=self.cache_folder
            )
            if self.model_kwargs.get('device') == 'cuda':
                self.client = self.client.cuda()

        self.client.eval()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents using last-token pooling"""
        batch_size = self.encode_kwargs.get('batch_size', 32)
        all_embeddings = []

        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]

                # Tokenize with padding and truncation
                inputs = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=8192,  # Qwen3-Embedding supports 8192
                    return_tensors='pt'
                ).to('cuda')

                # Get model outputs
                outputs = self.client(**inputs)
                
                # Use last-token pooling instead of CLS token
                embeddings = last_token_pool(outputs.last_hidden_state, inputs['attention_mask'])
                embeddings = embeddings.cpu().numpy()

                # Normalize if requested (recommended for Qwen3-Embedding)
                if self.encode_kwargs.get('normalize_embeddings', True):
                    embeddings = F.normalize(torch.from_numpy(embeddings), p=2, dim=1).numpy()

                all_embeddings.extend(embeddings.tolist())

        return all_embeddings

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query"""
        return self.embed_documents([text])[0]


# ==================== RERANKER ====================

class QwenReranker:
    """Qwen 3 Reranker for document reranking with Flash Attention 2"""

    def __init__(self, model_name=None):
        model_name = model_name or config.RERANKER_MODEL_NAME
        print(f"Loading reranker with Flash Attention 2: {model_name}")

        # Tokenizer with left padding
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side='left')

        # Move to device
        self.device = config.RERANKER_DEVICE
        if self.device == "cuda" and not torch.cuda.is_available():
            print("⚠ CUDA not available, using CPU for reranker")
            self.device = "cpu"

        # Load model with Flash Attention 2 (using AutoModelForCausalLM as per Qwen3-Reranker spec)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                attn_implementation="flash_attention_2"
            ).cuda().eval()
            print("✓ Flash Attention 2 enabled for reranker")
        except Exception as e:
            print(f"⚠ Flash Attention 2 failed for reranker, falling back to standard: {e}")
            self.model = AutoModelForCausalLM.from_pretrained(model_name)
            self.model.eval()
            self.model.to(self.device)

        # Special tokens for scoring (yes/no classification)
        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.max_length = config.RERANK_MAX_LENGTH
        self.batch_size = config.RERANK_BATCH_SIZE

        # Prompt format for Qwen3-Reranker
        prefix = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n"
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.prefix_tokens = self.tokenizer.encode(prefix, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(suffix, add_special_tokens=False)

        print(f"✓ Reranker loaded on {self.device}")

    def _format_instruction(self, instruction: str, query: str, doc: str) -> str:
        """Format query-document pair with instruction"""
        return "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}".format(
            instruction=instruction, query=query, doc=doc
        )

    def _process_inputs(self, pairs: List[str]):
        """Process inputs with special prefix/suffix tokens"""
        inputs = self.tokenizer(
            pairs,
            padding=False,
            truncation='longest_first',
            return_attention_mask=False,
            max_length=self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens)
        )

        for i in range(len(inputs['input_ids'])):
            inputs['input_ids'][i] = self.prefix_tokens + inputs['input_ids'][i] + self.suffix_tokens

        inputs = self.tokenizer.pad(inputs, padding='max_length', return_tensors="pt", max_length=self.max_length)
        for key in inputs:
            inputs[key] = inputs[key].to(self.model.device)

        return inputs

    def _compute_logits(self, inputs):
        """Compute relevance scores from model logits using yes/no tokens"""
        batch_scores = self.model(**inputs).logits[:, -1, :]
        true_vector = batch_scores[:, self.token_true_id]
        false_vector = batch_scores[:, self.token_false_id]
        batch_scores = torch.stack([false_vector, true_vector], dim=1)
        batch_scores = torch.nn.functional.log_softmax(batch_scores, dim=1)
        scores = batch_scores[:, 1].exp().tolist()
        return scores

    def rerank(self, query: str, documents: List[str], top_n: int = 5):
        """Rerank documents based on relevance to query"""
        if not documents:
            return []

        # Default instruction for RAG
        instruction = 'Given a web search query, retrieve relevant passages that answer the query'

        # Format query-document pairs
        pairs = [self._format_instruction(instruction, query, doc) for doc in documents]

        # Process in batches to avoid OOM
        all_scores = []
        num_batches = (len(pairs) + self.batch_size - 1) // self.batch_size

        with torch.no_grad():
            for batch_idx in range(num_batches):
                start_idx = batch_idx * self.batch_size
                end_idx = min(start_idx + self.batch_size, len(pairs))
                batch_pairs = pairs[start_idx:end_idx]

                if batch_idx > 0:
                    print(f"    → Processing batch {batch_idx + 1}/{num_batches}...")

                # Process batch
                inputs = self._process_inputs(batch_pairs)
                batch_scores = self._compute_logits(inputs)
                all_scores.extend(batch_scores)

                # Clear cache after each batch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # Sort by score
        sorted_indices = sorted(
            range(len(all_scores)),
            key=lambda i: all_scores[i],
            reverse=True
        )

        # Return top N documents
        return [documents[i] for i in sorted_indices[:top_n]]


# ==================== MAIN RAG CLASS ====================

class EnhancedLocalRAG:
    """Enhanced Local RAG System with Hybrid Search & Query Expansion"""

    def __init__(self, collection_name=None):
        print("=" * 60)
        print("INITIALIZING ENHANCED LOCAL RAG SYSTEM")
        print("=" * 60)

        # Set collection
        self.collection_name = collection_name or config.ACTIVE_COLLECTION
        print(f"Collection: {self.collection_name}")

        # Check CUDA
        if torch.cuda.is_available():
            print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"✓ VRAM: {vram_gb:.2f} GB")
        else:
            print("⚠ Running on CPU (slower)")

        # Initialize embedding model with Flash Attention 2
        print(f"\nLoading embedding model: {config.EMBEDDING_MODEL_NAME}")
        self.embeddings = QwenEmbeddingsFlashAttention(**config.get_embedding_config())
        print("✓ Embedding model loaded")

        # Initialize reranker
        if config.ENABLE_RERANKING:
            self.reranker = QwenReranker()
        else:
            self.reranker = None

        # Initialize LLM via Ollama
        print(f"\nConnecting to Ollama LLM: {config.OLLAMA_MODEL}")
        self.llm = OllamaLLM(
            model=config.OLLAMA_MODEL,
            temperature=config.OLLAMA_TEMPERATURE
        )
        print("✓ LLM connection established")

        # Initialize components
        self.vectorstore = None
        self.chunks = None
        self.hybrid_retriever = None

        print("\n✓ Initialization complete!")

    def _get_document_id(self, content: str) -> str:
        """Generate stable document ID from content using SHA256 hash"""
        return hashlib.sha256(content.encode('utf-8')).hexdigest()[:16]

    def document_exists(self, document_id: str) -> bool:
        """Check if document already exists in the collection"""
        if not self.vectorstore:
            return False

        try:
            results = self.vectorstore.get(
                where={"document_id": document_id},
                limit=1
            )
            return len(results['ids']) > 0
        except Exception as e:
            print(f"⚠ Error checking document existence: {e}")
            return False

    def _extract_metadata(self, content: str, filename: str) -> Dict[str, any]:
        """Extract metadata from document using LLM"""
        if not config.ENABLE_METADATA_EXTRACTION:
            return {
                "document_type": "unknown",
                "title": filename,
                "summary": "",
                "topics": []
            }

        print(f"  → Extracting metadata with LLM...")

        # Prepare document preview
        preview = content[:config.METADATA_PREVIEW_LENGTH]

        # Format prompt
        prompt = config.METADATA_EXTRACTION_PROMPT.format(
            filename=filename,
            document_preview=preview
        )

        try:
            # Call LLM with timeout
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(self.llm.invoke, prompt)
                response = future.result(timeout=config.METADATA_EXTRACTION_TIMEOUT)

            # Parse JSON response
            # Sometimes LLM adds extra text, so extract JSON
            response = response.strip()

            # Find JSON in response (between { and })
            start_idx = response.find('{')
            end_idx = response.rfind('}')

            if start_idx != -1 and end_idx != -1:
                json_str = response[start_idx:end_idx+1]
                metadata = json.loads(json_str)
                print(f"  ✓ Metadata extracted: {metadata.get('document_type')}, {len(metadata.get('topics', []))} topics")
                return metadata
            else:
                raise ValueError("No JSON found in LLM response")

        except FuturesTimeoutError:
            print(f"  ⚠ Metadata extraction timed out, using defaults")
        except json.JSONDecodeError as e:
            print(f"  ⚠ Failed to parse metadata JSON: {e}")
        except Exception as e:
            print(f"  ⚠ Metadata extraction failed: {e}")

        # Return default metadata on failure
        return {
            "document_type": "unknown",
            "title": filename,
            "summary": "",
            "topics": []
        }

    def add_document(self,
                    file_path: Optional[str] = None,
                    text_content: Optional[str] = None,
                    user_metadata: Optional[Dict] = None,
                    collection_name: Optional[str] = None,
                    source: str = "manual") -> bool:
        """
        Add a single document to existing collection incrementally

        Args:
            file_path: Path to PDF/text file
            text_content: Raw text content (for Slack messages, etc)
            user_metadata: Additional user-provided metadata
            collection_name: Target collection (defaults to active collection)
            source: Source of document ('slack', 'upload', 'manual')

        Returns:
            bool: True if document was added, False if skipped (duplicate)
        """
        print("\n" + "=" * 60)
        print("ADDING SINGLE DOCUMENT")
        print("=" * 60)

        # Validate inputs
        if not file_path and not text_content:
            raise ValueError("Must provide either file_path or text_content")

        # Switch collection if needed
        target_collection = collection_name or self.collection_name
        if target_collection != self.collection_name:
            print(f"Switching to collection: {target_collection}")
            self.load_vectorstore(target_collection)

        # Ensure vectorstore is loaded
        if not self.vectorstore:
            # Initialize empty vectorstore for this collection
            print(f"Initializing new collection: {target_collection}")
            self.collection_name = target_collection
            self.vectorstore = Chroma(
                persist_directory=str(config.CHROMA_DB_DIR),
                embedding_function=self.embeddings,
                collection_name=self.collection_name
            )
            self.chunks = []

        # Load document content
        if file_path:
            print(f"Loading document from: {file_path}")
            filename = os.path.basename(file_path)

            # Load based on file type
            if file_path.endswith('.pdf'):
                loader = PyPDFLoader(file_path)
                pages = loader.load()
                full_content = "\n\n".join([p.page_content for p in pages])
                source_file = filename
            elif file_path.endswith('.txt'):
                with open(file_path, 'r', encoding='utf-8') as f:
                    full_content = f.read()
                source_file = filename
            else:
                raise ValueError(f"Unsupported file type: {file_path}")
        else:
            # Text content provided directly
            full_content = text_content
            filename = user_metadata.get('filename', 'text_document.txt') if user_metadata else 'text_document.txt'
            source_file = filename

        print(f"✓ Document loaded ({len(full_content)} chars)")

        # Generate document ID
        document_id = self._get_document_id(full_content)
        print(f"Document ID: {document_id}")

        # Check for duplicates
        if self.document_exists(document_id):
            print(f"⚠ Document already exists (ID: {document_id}), skipping")
            return False

        # Extract metadata using LLM
        print("\n📋 Extracting metadata...")
        extracted_metadata = self._extract_metadata(full_content, filename)

        # Prepare document-level metadata
        doc_metadata = {
            "document_id": document_id,
            "collection": self.collection_name,
            "source": source,
            "source_file": source_file,
            "document_type": extracted_metadata.get("document_type", "unknown"),
            "title": extracted_metadata.get("title", filename),
            "summary": extracted_metadata.get("summary", ""),
            "topics": json.dumps(extracted_metadata.get("topics", [])),  # Store as JSON string
            "date_added": datetime.now().isoformat(),
        }

        # Merge user-provided metadata
        if user_metadata:
            doc_metadata.update({f"user_{k}": v for k, v in user_metadata.items()})

        print(f"✓ Metadata prepared:")
        print(f"  Type: {doc_metadata['document_type']}")
        print(f"  Title: {doc_metadata['title']}")
        print(f"  Topics: {extracted_metadata.get('topics', [])}")

        # Chunk the document
        print(f"\n✂️  Chunking document...")
        splitter = RecursiveCharacterTextSplitter(**config.get_text_splitter_config())

        # Create a single Document object for chunking
        from langchain.schema import Document
        doc = Document(page_content=full_content, metadata=doc_metadata.copy())
        new_chunks = splitter.split_documents([doc])

        # Add chunk-specific metadata
        for i, chunk in enumerate(new_chunks):
            chunk.metadata['chunk_index'] = i
            chunk.metadata['chunk_id'] = f"{document_id}:{i}"

        print(f"✓ Created {len(new_chunks)} chunks")

        # Embed and add to vector store
        print(f"\n🔢 Embedding and adding to vector store...")
        self.vectorstore.add_documents(new_chunks)
        print(f"✓ Added {len(new_chunks)} chunks to ChromaDB")

        # Update BM25: append to existing chunks and rebuild
        print(f"\n🔄 Updating BM25 retriever...")
        chunks_file = config.CHUNKS_DIR / f"chunks_{self.collection_name}.pkl"

        # Load existing chunks if they exist
        if self.chunks is None:
            if chunks_file.exists():
                with open(chunks_file, 'rb') as f:
                    self.chunks = pickle.load(f)
            else:
                self.chunks = []

        # Append new chunks
        self.chunks.extend(new_chunks)

        # Save updated chunks
        with open(chunks_file, 'wb') as f:
            pickle.dump(self.chunks, f)
        print(f"✓ Chunks file updated ({len(self.chunks)} total chunks)")

        # Rebuild retrievers
        self._setup_retrievers()

        # Clear VRAM
        if config.ENABLE_MEMORY_CLEANUP and torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(f"\n✓✓✓ Document added successfully! ✓✓✓")
        return True

    def index_documents(self, doc_directory: str = None):
        """Index documents from directory"""
        doc_directory = doc_directory or str(config.DOCUMENTS_DIR / self.collection_name)

        print("\n" + "=" * 60)
        print(f"INDEXING DOCUMENTS - {self.collection_name}")
        print("=" * 60)

        # Load documents
        print(f"Loading documents from: {doc_directory}")
        loader = DirectoryLoader(
            doc_directory,
            glob="*.pdf",
            loader_cls=PyPDFLoader,
            show_progress=config.ENABLE_PROGRESS_BARS
        )
        documents = loader.load()
        print(f"✓ Loaded {len(documents)} documents")

        if not documents:
            print("⚠ No documents found! Please add PDFs to the documents folder.")
            return

        # Add basic metadata to documents
        print("\n📋 Adding metadata...")
        for doc in documents:
            source_path = doc.metadata.get('source', '')
            doc.metadata['source_file'] = os.path.basename(source_path)
            doc.metadata['collection'] = self.collection_name
            print(f"  {doc.metadata['source_file']}")

        # Chunk documents
        print(f"\nChunking with size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP}")
        splitter = RecursiveCharacterTextSplitter(**config.get_text_splitter_config())
        self.chunks = splitter.split_documents(documents)
        print(f"✓ Created {len(self.chunks)} chunks")

        # Save chunks for BM25 (per collection)
        chunks_file = config.CHUNKS_DIR / f"chunks_{self.collection_name}.pkl"
        print(f"\nSaving chunks to {chunks_file}")
        with open(chunks_file, 'wb') as f:
            pickle.dump(self.chunks, f)
        print("✓ Chunks saved")

        # Create embeddings and vector store
        print(f"\nCreating vector store (this may take a while)...")
        print(f"Using ChromaDB settings: {config.get_chromadb_settings()}")

        self.vectorstore = Chroma.from_documents(
            documents=self.chunks,
            embedding=self.embeddings,
            persist_directory=str(config.CHROMA_DB_DIR),
            collection_name=self.collection_name,
            collection_metadata=config.get_chromadb_settings()
        )
        print(f"✓ Vector store created and persisted to {config.CHROMA_DB_DIR}")

        # Clear VRAM
        if config.ENABLE_MEMORY_CLEANUP and torch.cuda.is_available():
            torch.cuda.empty_cache()
            print("✓ GPU memory cleared")

        # Setup retrievers
        self._setup_retrievers()

        print(f"\n✓✓✓ Indexing complete! {len(self.chunks)} chunks indexed ✓✓✓")

    def load_vectorstore(self, collection_name=None):
        """Load existing vector store and setup retrievers"""
        if collection_name:
            self.collection_name = collection_name

        print("\n" + "=" * 60)
        print(f"LOADING COLLECTION: {self.collection_name}")
        print("=" * 60)

        # Load vector store
        print(f"Loading from: {config.CHROMA_DB_DIR}")
        self.vectorstore = Chroma(
            persist_directory=str(config.CHROMA_DB_DIR),
            embedding_function=self.embeddings,
            collection_name=self.collection_name
        )
        print("✓ Vector store loaded")

        # Load chunks for BM25 (per collection)
        chunks_file = config.CHUNKS_DIR / f"chunks_{self.collection_name}.pkl"
        if chunks_file.exists():
            print(f"Loading chunks from: {chunks_file}")
            with open(chunks_file, 'rb') as f:
                self.chunks = pickle.load(f)
            print(f"✓ Loaded {len(self.chunks)} chunks for BM25")
        else:
            print("⚠ Chunks file not found - BM25 search unavailable")
            print("  Hybrid search will fall back to vector-only")

        # Setup retrievers
        self._setup_retrievers()

        print("\n✓✓✓ Vector store loaded successfully ✓✓✓")

    def list_collections(self):
        """List all available collections"""
        import chromadb
        client = chromadb.PersistentClient(path=str(config.CHROMA_DB_DIR))
        collections = client.list_collections()

        print("\n" + "=" * 60)
        print("AVAILABLE COLLECTIONS")
        print("=" * 60)
        for col in collections:
            col_name = col.name
            col_count = col.count()
            active = "✓" if col_name == self.collection_name else " "
            print(f"[{active}] {col_name} ({col_count} chunks)")
        return collections

    def _generate_query_variations(self, question: str) -> List[str]:
        """Generate query variations with timeout handling"""
        prompt = f"""Generate {config.NUM_QUERY_VARIATIONS} different versions of this question for better document retrieval.
Keep the same intent but vary the wording, formality, and specificity.

Original question: {question}

Output only the {config.NUM_QUERY_VARIATIONS} variations, one per line, numbered 1-{config.NUM_QUERY_VARIATIONS}:"""

        print(f"    → Requesting {config.NUM_QUERY_VARIATIONS} variations from LLM...")

        def _call_llm():
            return self.llm.invoke(prompt)

        try:
            # Use ThreadPoolExecutor with timeout
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(_call_llm)
                response = future.result(timeout=config.QUERY_TIMEOUT_SECONDS)

            print(f"    ✓ LLM responded")

            # Parse variations from response
            lines = [line.strip() for line in response.strip().split('\n') if line.strip()]
            variations = []

            for line in lines:
                # Remove numbering (1., 2., etc.) if present
                cleaned = line
                if line and line[0].isdigit():
                    parts = line.split('.', 1)
                    if len(parts) > 1:
                        cleaned = parts[1].strip()

                if cleaned and len(cleaned) > 10:  # Basic sanity check
                    variations.append(cleaned)

            # Limit to requested number
            variations = variations[:config.NUM_QUERY_VARIATIONS]

            if config.INCLUDE_ORIGINAL_QUERY:
                variations.insert(0, question)

            print(f"    ✓ Generated {len(variations)} query variations")
            return variations

        except FuturesTimeoutError:
            print(f"    ⚠ Query expansion timed out after {config.QUERY_TIMEOUT_SECONDS}s, using original query only")
            return [question]
        except Exception as e:
            print(f"    ⚠ Query expansion failed: {e}, using original query only")
            return [question]

    def _setup_retrievers(self):
        """Setup hybrid search and query expansion"""
        print("\n" + "=" * 60)
        print("SETTING UP RETRIEVAL PIPELINE")
        print("=" * 60)

        if self.chunks:
            # BM25 Retriever (keyword-based)
            print("Setting up BM25 retriever...")
            bm25_retriever = BM25Retriever.from_documents(self.chunks)
            bm25_retriever.k = config.BM25_K
            print(f"✓ BM25 retriever configured (k={config.BM25_K})")

            # Vector Retriever (semantic)
            print("Setting up vector retriever...")
            vector_retriever = self.vectorstore.as_retriever(
                search_kwargs={"k": config.VECTOR_K}
            )
            print(f"✓ Vector retriever configured (k={config.VECTOR_K})")

            # Hybrid Retriever (Ensemble)
            print(f"Combining retrievers with weights: BM25={config.BM25_WEIGHT}, Vector={config.VECTOR_WEIGHT}")
            self.hybrid_retriever = EnsembleRetriever(
                retrievers=[bm25_retriever, vector_retriever],
                weights=[config.BM25_WEIGHT, config.VECTOR_WEIGHT]
            )
            print("✓ Hybrid retriever configured (BM25 + Vector)")

        else:
            # Fallback to vector-only
            print("Using vector-only retrieval (no chunks for BM25)")
            self.hybrid_retriever = self.vectorstore.as_retriever(
                search_kwargs={"k": config.RERANK_INPUT_K}
            )

        print("\n✓ Retrieval pipeline ready!")

    def query(self, question: str, k: int = None):
        """Query the RAG system"""
        k = k or config.RERANK_TOP_N

        if self.vectorstore is None:
            raise ValueError("No vector store loaded. Run index_documents() or load_vectorstore() first")

        print("\n" + "=" * 60)
        print(f"QUERY: {question}")
        print("=" * 60)

        # Step 1: Hybrid retrieval (with optional query expansion)
        print("\n🔍 Step 1: Retrieval (Hybrid Search + Query Expansion)")
        start_time = time.time()

        if config.ENABLE_QUERY_EXPANSION:
            # Generate query variations
            query_variations = self._generate_query_variations(question)
            print(f"  → Generated {len(query_variations)} query variations")

            # Retrieve fewer docs per query to avoid noise
            # Each query gets top 5 from hybrid search, then we merge
            k_per_query = max(5, config.RERANK_INPUT_K // len(query_variations) + 2)

            all_results = {}  # doc_id -> (doc, rrf_score)

            for i, query in enumerate(query_variations, 1):
                # Get results for this query variation
                variation_docs = self.hybrid_retriever.invoke(query)[:k_per_query]

                # Apply Reciprocal Rank Fusion across queries
                for rank, doc in enumerate(variation_docs):
                    doc_id = hash(doc.page_content[:200])
                    rrf_score = 1.0 / (rank + 60)  # Standard RRF with k=60

                    if doc_id in all_results:
                        all_results[doc_id]['score'] += rrf_score
                    else:
                        all_results[doc_id] = {'doc': doc, 'score': rrf_score}

            # Sort by RRF score
            sorted_results = sorted(all_results.values(), key=lambda x: x['score'], reverse=True)
            docs = [r['doc'] for r in sorted_results[:config.RERANK_INPUT_K]]

            print(f"  → Retrieved {k_per_query} docs per query variation")
            print(f"  → Total unique documents: {len(all_results)}, selected top {len(docs)}")
        else:
            # Single query hybrid retrieval
            docs = self.hybrid_retriever.invoke(question)[:config.RERANK_INPUT_K]

        elapsed = time.time() - start_time
        print(f"✓ Retrieved {len(docs)} documents for reranking in {elapsed:.2f}s")

        # Step 2: Rerank
        if config.ENABLE_RERANKING and self.reranker and len(docs) > 0:
            print(f"\n📊 Step 2: Reranking ({len(docs)} → top {k})")

            # Clear GPU cache before reranking
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            doc_texts = [d.page_content for d in docs]
            rerank_start = time.time()
            context_docs = self.reranker.rerank(question, doc_texts, top_n=k)
            rerank_time = time.time() - rerank_start
            print(f"✓ Reranked to {len(context_docs)} documents in {rerank_time:.2f}s")
        else:
            context_docs = [d.page_content for d in docs[:k]]
            print(f"⚠ Reranking disabled, using top {k} documents")

        # Print context documents for verification
        print(f"\n📄 Context Documents Used for Answer ({len(context_docs)} docs):")
        print("=" * 60)
        for idx, doc in enumerate(context_docs, 1):
            print(f"\n[Document {idx}] ({len(doc)} chars)")
            print(doc)  # Print full document
            print("-" * 60)

        # Step 3: Generate with LLM
        print("\n💭 Step 3: Generating answer with LLM")
        context = "\n\n".join(context_docs)

        prompt = PromptTemplate(
            template=config.RAG_PROMPT_TEMPLATE,
            input_variables=["context", "question"]
        )

        # Use RunnableSequence (LCEL syntax)
        chain = prompt | self.llm

        # Clear cache before generation
        if config.ENABLE_MEMORY_CLEANUP and torch.cuda.is_available():
            torch.cuda.empty_cache()

        response = chain.invoke({"context": context, "question": question})
        print("✓ Answer generated")

        return response

    def get_stats(self):
        """Get system statistics"""
        stats = {
            "collection_count": self.vectorstore._collection.count() if self.vectorstore else 0,
            "chunks_count": len(self.chunks) if self.chunks else 0,
            "cuda_available": torch.cuda.is_available()
        }

        if torch.cuda.is_available():
            stats["vram_allocated_gb"] = torch.cuda.memory_allocated(0) / 1e9
            stats["vram_cached_gb"] = torch.cuda.memory_reserved(0) / 1e9

        return stats


# ==================== MAIN ====================

def main():
    """Main entry point"""

    # Display configuration
    config.print_config()

    # Initialize RAG system
    rag = EnhancedLocalRAG()

    # Check if index exists
    if not config.CHROMA_DB_DIR.exists() or not any(config.CHROMA_DB_DIR.iterdir()):
        print("\n📚 No existing index found. Starting indexing...")
        rag.index_documents()
    else:
        print("\n📚 Loading existing index...")
        rag.load_vectorstore()

    # Interactive query loop
    print("\n" + "=" * 60)
    print("🤖 ENHANCED LOCAL RAG SYSTEM READY!")
    print("=" * 60)
    print(f"Collection: {rag.collection_name}")
    print(f"Commands: /switch <collection>, /list, quit")
    print("=" * 60)

    while True:
        try:
            print()
            question = input("❓ Question: ").strip()

            if question.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye! 👋")
                break

            # Handle commands
            if question.lower() == '/list':
                rag.list_collections()
                continue

            if question.lower().startswith('/switch '):
                col_name = question.split(' ', 1)[1].strip()
                if col_name in config.COLLECTIONS:
                    print(f"\n🔄 Switching to: {col_name}")
                    rag.load_vectorstore(col_name)
                    rag._setup_retrievers()
                else:
                    print(f"⚠ Unknown collection: {col_name}")
                    print(f"Available: {', '.join(config.COLLECTIONS.keys())}")
                continue

            if not question:
                continue

            # Query the system
            answer = rag.query(question)

            # Display answer
            print(f"\n💡 Answer:")
            print("-" * 60)
            print(answer)
            print("-" * 60)

            # Show stats
            if config.TRACK_VRAM_USAGE:
                stats = rag.get_stats()
                if stats["cuda_available"]:
                    print(f"\n📊 VRAM: {stats['vram_allocated_gb']:.2f} GB allocated, {stats['vram_cached_gb']:.2f} GB cached")

        except KeyboardInterrupt:
            print("\n\nGoodbye! 👋")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()