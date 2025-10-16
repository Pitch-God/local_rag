"""
RAG System API - Slack Integration Interface
Clean API for adding documents and querying the RAG system
"""

import logging
from typing import Dict, List, Optional, Union
from pathlib import Path
import json
from datetime import datetime

from main import EnhancedLocalRAG
import config

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RAGAPIResponse:
    """Standardized API response format"""

    def __init__(self, success: bool, data: any = None, error: str = None, message: str = None):
        self.success = success
        self.data = data
        self.error = error
        self.message = message
        self.timestamp = datetime.now().isoformat()

    def to_dict(self) -> Dict:
        """Convert to JSON-serializable dict"""
        return {
            "success": self.success,
            "data": self.data,
            "error": self.error,
            "message": self.message,
            "timestamp": self.timestamp
        }

    def to_json(self) -> str:
        """Convert to JSON string"""
        return json.dumps(self.to_dict(), indent=2)


class RAGAPI:
    """
    Clean API wrapper for RAG system - designed for Slack integration

    Usage:
        api = RAGAPI()

        # Add document
        response = api.add_document(
            file_path="/path/to/doc.pdf",
            collection="flight-optimization",
            source="slack"
        )

        # Query
        response = api.query(
            question="What is Phase 1?",
            collection="flight-optimization"
        )
    """

    def __init__(self, verbose: bool = False):
        """
        Initialize RAG API

        Args:
            verbose: If False, suppresses console output (uses logging only)
        """
        self.verbose = verbose
        self._rag_instance = None
        self._current_collection = None
        logger.info("RAG API initialized")

    def _get_rag_instance(self, collection_name: str = None) -> EnhancedLocalRAG:
        """Get or create RAG instance, switching collections if needed"""
        collection_name = collection_name or config.ACTIVE_COLLECTION

        # Initialize if needed
        if self._rag_instance is None:
            logger.info(f"Initializing RAG system for collection: {collection_name}")
            self._rag_instance = EnhancedLocalRAG(collection_name=collection_name)

            # Try to load existing vectorstore
            try:
                self._rag_instance.load_vectorstore(collection_name)
                self._current_collection = collection_name
            except Exception as e:
                logger.warning(f"No existing vectorstore for {collection_name}: {e}")
                self._current_collection = collection_name

        # Switch collection if needed
        elif collection_name != self._current_collection:
            logger.info(f"Switching collection from {self._current_collection} to {collection_name}")
            self._rag_instance.load_vectorstore(collection_name)
            self._current_collection = collection_name

        return self._rag_instance

    def add_document(self,
                    file_path: Optional[str] = None,
                    text_content: Optional[str] = None,
                    collection: str = None,
                    source: str = "slack",
                    metadata: Optional[Dict] = None) -> RAGAPIResponse:
        """
        Add a document to the RAG system

        Args:
            file_path: Path to PDF or text file
            text_content: Raw text content (alternative to file_path)
            collection: Target collection name
            source: Source identifier (e.g., 'slack', 'upload', 'manual')
            metadata: Additional metadata dict

        Returns:
            RAGAPIResponse with success status and details
        """
        try:
            logger.info(f"Adding document to collection '{collection}' from source '{source}'")

            # Validate inputs
            if not file_path and not text_content:
                return RAGAPIResponse(
                    success=False,
                    error="Must provide either file_path or text_content"
                )

            if file_path and not Path(file_path).exists():
                return RAGAPIResponse(
                    success=False,
                    error=f"File not found: {file_path}"
                )

            if collection and collection not in config.COLLECTIONS:
                return RAGAPIResponse(
                    success=False,
                    error=f"Unknown collection: {collection}. Available: {list(config.COLLECTIONS.keys())}"
                )

            # Get RAG instance
            rag = self._get_rag_instance(collection)

            # Add document
            success = rag.add_document(
                file_path=file_path,
                text_content=text_content,
                user_metadata=metadata,
                collection_name=collection,
                source=source
            )

            if success:
                # Get document stats
                stats = rag.get_stats()

                return RAGAPIResponse(
                    success=True,
                    message="Document added successfully",
                    data={
                        "collection": collection or config.ACTIVE_COLLECTION,
                        "total_chunks": stats.get('collection_count', 0),
                        "source": source,
                        "file": Path(file_path).name if file_path else "text_content"
                    }
                )
            else:
                return RAGAPIResponse(
                    success=False,
                    message="Document already exists (duplicate)",
                    data={"skipped": True, "reason": "duplicate"}
                )

        except Exception as e:
            logger.error(f"Error adding document: {e}", exc_info=True)
            return RAGAPIResponse(
                success=False,
                error=f"Failed to add document: {str(e)}"
            )

    def query(self,
             question: str,
             collection: str = None,
             top_k: int = None) -> RAGAPIResponse:
        """
        Query the RAG system

        Args:
            question: User's question
            collection: Collection to query (defaults to active)
            top_k: Number of documents to return (defaults to config)

        Returns:
            RAGAPIResponse with answer and metadata
        """
        try:
            logger.info(f"Querying collection '{collection}': {question[:100]}...")

            if not question or not question.strip():
                return RAGAPIResponse(
                    success=False,
                    error="Question cannot be empty"
                )

            if collection and collection not in config.COLLECTIONS:
                return RAGAPIResponse(
                    success=False,
                    error=f"Unknown collection: {collection}. Available: {list(config.COLLECTIONS.keys())}"
                )

            # Get RAG instance
            rag = self._get_rag_instance(collection)

            # Check if vectorstore is loaded
            if rag.vectorstore is None:
                return RAGAPIResponse(
                    success=False,
                    error=f"No documents indexed in collection '{collection}'. Please add documents first."
                )

            # Query the system
            answer = rag.query(question, k=top_k)

            # Get stats
            stats = rag.get_stats()

            return RAGAPIResponse(
                success=True,
                message="Query completed successfully",
                data={
                    "answer": answer,
                    "question": question,
                    "collection": collection or config.ACTIVE_COLLECTION,
                    "total_chunks_searched": stats.get('collection_count', 0),
                }
            )

        except Exception as e:
            logger.error(f"Error processing query: {e}", exc_info=True)
            return RAGAPIResponse(
                success=False,
                error=f"Query failed: {str(e)}"
            )

    def list_collections(self) -> RAGAPIResponse:
        """
        List all available collections

        Returns:
            RAGAPIResponse with collection details
        """
        try:
            logger.info("Listing all collections")

            # Get RAG instance
            rag = self._get_rag_instance()

            # Get collections
            collections = rag.list_collections()

            collection_data = []
            for col in collections:
                collection_data.append({
                    "name": col.name,
                    "chunks": col.count(),
                    "active": col.name == self._current_collection,
                    "display_name": config.COLLECTIONS.get(col.name, {}).get('name', col.name)
                })

            return RAGAPIResponse(
                success=True,
                message=f"Found {len(collection_data)} collections",
                data={
                    "collections": collection_data,
                    "active_collection": self._current_collection
                }
            )

        except Exception as e:
            logger.error(f"Error listing collections: {e}", exc_info=True)
            return RAGAPIResponse(
                success=False,
                error=f"Failed to list collections: {str(e)}"
            )

    def switch_collection(self, collection: str) -> RAGAPIResponse:
        """
        Switch to a different collection

        Args:
            collection: Target collection name

        Returns:
            RAGAPIResponse with switch status
        """
        try:
            if collection not in config.COLLECTIONS:
                return RAGAPIResponse(
                    success=False,
                    error=f"Unknown collection: {collection}. Available: {list(config.COLLECTIONS.keys())}"
                )

            logger.info(f"Switching to collection: {collection}")

            # Get RAG instance (this will switch automatically)
            rag = self._get_rag_instance(collection)

            return RAGAPIResponse(
                success=True,
                message=f"Switched to collection: {collection}",
                data={
                    "collection": collection,
                    "display_name": config.COLLECTIONS[collection]['name']
                }
            )

        except Exception as e:
            logger.error(f"Error switching collection: {e}", exc_info=True)
            return RAGAPIResponse(
                success=False,
                error=f"Failed to switch collection: {str(e)}"
            )

    def get_collection_info(self, collection: str = None) -> RAGAPIResponse:
        """
        Get detailed information about a collection

        Args:
            collection: Collection name (defaults to active)

        Returns:
            RAGAPIResponse with collection details
        """
        try:
            rag = self._get_rag_instance(collection)
            stats = rag.get_stats()

            collection_name = collection or self._current_collection

            return RAGAPIResponse(
                success=True,
                data={
                    "collection": collection_name,
                    "display_name": config.COLLECTIONS.get(collection_name, {}).get('name', collection_name),
                    "total_chunks": stats.get('collection_count', 0),
                    "bm25_chunks": stats.get('chunks_count', 0),
                    "cuda_available": stats.get('cuda_available', False),
                    "vram_allocated_gb": stats.get('vram_allocated_gb', 0),
                    "vram_cached_gb": stats.get('vram_cached_gb', 0)
                }
            )

        except Exception as e:
            logger.error(f"Error getting collection info: {e}", exc_info=True)
            return RAGAPIResponse(
                success=False,
                error=f"Failed to get collection info: {str(e)}"
            )

    def health_check(self) -> RAGAPIResponse:
        """
        Check if the RAG system is healthy and ready

        Returns:
            RAGAPIResponse with health status
        """
        try:
            # Try to initialize
            rag = self._get_rag_instance()

            return RAGAPIResponse(
                success=True,
                message="RAG system is healthy",
                data={
                    "status": "healthy",
                    "collections_available": list(config.COLLECTIONS.keys()),
                    "active_collection": self._current_collection,
                }
            )

        except Exception as e:
            logger.error(f"Health check failed: {e}", exc_info=True)
            return RAGAPIResponse(
                success=False,
                error=f"Health check failed: {str(e)}",
                data={"status": "unhealthy"}
            )


# ==================== CONVENIENCE FUNCTIONS ====================

def quick_add_document(file_path: str, collection: str, source: str = "slack") -> Dict:
    """
    Quick function to add a document - returns dict

    Usage from Slack:
        result = quick_add_document("/tmp/document.pdf", "flight-optimization", source="slack")
        if result['success']:
            return result['message']
    """
    api = RAGAPI(verbose=False)
    response = api.add_document(file_path=file_path, collection=collection, source=source)
    return response.to_dict()


def quick_query(question: str, collection: str) -> Dict:
    """
    Quick function to query - returns dict

    Usage from Slack:
        result = quick_query("What is Phase 1?", "flight-optimization")
        if result['success']:
            return result['data']['answer']
    """
    api = RAGAPI(verbose=False)
    response = api.query(question=question, collection=collection)
    return response.to_dict()


def quick_list_collections() -> Dict:
    """
    Quick function to list collections - returns dict
    """
    api = RAGAPI(verbose=False)
    response = api.list_collections()
    return response.to_dict()


# ==================== MAIN DEMO ====================

if __name__ == "__main__":
    """Demo of the API"""

    print("=" * 60)
    print("RAG API Demo")
    print("=" * 60)

    # Initialize API
    api = RAGAPI()

    # Health check
    print("\n1. Health Check:")
    response = api.health_check()
    print(response.to_json())

    # List collections
    print("\n2. List Collections:")
    response = api.list_collections()
    print(response.to_json())

    # Example: Query (if collections exist)
    print("\n3. Example Query:")
    response = api.query(
        question="What is the flight scheduling system?",
        collection="flight-optimization"
    )
    print(json.dumps(response.to_dict(), indent=2))

    print("\n" + "=" * 60)
    print("Demo complete!")
