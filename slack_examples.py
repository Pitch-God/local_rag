"""
Examples of how to use the RAG API from Slack commands
Demonstrates both functional and OOP approaches
"""

from rag_api import RAGAPI, quick_add_document, quick_query, quick_list_collections
import json


def slack_command_add_document(file_path: str, collection: str, user_id: str):
    """
    Example Slack command handler for /rag-add

    Usage in Slack:
        /rag-add file_path=/tmp/document.pdf collection=flight-optimization

    Returns:
        Slack-formatted response dict
    """
    # Use quick function
    result = quick_add_document(
        file_path=file_path,
        collection=collection,
        source="slack"
    )

    if result['success']:
        return {
            "response_type": "in_channel",
            "text": f"✅ Document added successfully to {collection}!",
            "attachments": [
                {
                    "color": "good",
                    "fields": [
                        {"title": "Collection", "value": collection, "short": True},
                        {"title": "Total Chunks", "value": str(result['data']['total_chunks']), "short": True},
                        {"title": "File", "value": result['data']['file'], "short": False}
                    ]
                }
            ]
        }
    else:
        return {
            "response_type": "ephemeral",
            "text": f"❌ Failed to add document: {result['error']}"
        }


def slack_command_query(question: str, collection: str):
    """
    Example Slack command handler for /rag-query

    Usage in Slack:
        /rag-query question="What is Phase 1?" collection=flight-optimization

    Returns:
        Slack-formatted response dict
    """
    # Use quick function
    result = quick_query(question=question, collection=collection)

    if result['success']:
        answer = result['data']['answer']
        return {
            "response_type": "in_channel",
            "blocks": [
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": f"*Question:* {question}\n*Collection:* {collection}"
                    }
                },
                {
                    "type": "divider"
                },
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": f"*Answer:*\n{answer}"
                    }
                }
            ]
        }
    else:
        return {
            "response_type": "ephemeral",
            "text": f"❌ Query failed: {result['error']}"
        }


def slack_command_list_collections():
    """
    Example Slack command handler for /rag-list

    Usage in Slack:
        /rag-list

    Returns:
        Slack-formatted response dict
    """
    result = quick_list_collections()

    if result['success']:
        collections = result['data']['collections']

        fields = []
        for col in collections:
            status = "✅ Active" if col['active'] else "⚪"
            fields.append({
                "title": col['display_name'],
                "value": f"{status} • {col['chunks']} chunks • `{col['name']}`",
                "short": False
            })

        return {
            "response_type": "in_channel",
            "text": f"📚 Available Collections ({len(collections)})",
            "attachments": [
                {
                    "color": "#36a64f",
                    "fields": fields
                }
            ]
        }
    else:
        return {
            "response_type": "ephemeral",
            "text": f"❌ Failed to list collections: {result['error']}"
        }


# ==================== ADVANCED: PERSISTENT API INSTANCE ====================

class SlackRAGHandler:
    """
    Persistent handler for Slack bot
    Initialize once, reuse for all requests
    """

    def __init__(self):
        """Initialize RAG API (loads models once)"""
        self.api = RAGAPI(verbose=False)

    def handle_add_document(self, file_path: str, collection: str, metadata: dict = None):
        """Add document handler"""
        response = self.api.add_document(
            file_path=file_path,
            collection=collection,
            source="slack",
            metadata=metadata
        )
        return self._format_response(response)

    def handle_query(self, question: str, collection: str):
        """Query handler"""
        response = self.api.query(
            question=question,
            collection=collection
        )
        return self._format_response(response)

    def handle_list_collections(self):
        """List collections handler"""
        response = self.api.list_collections()
        return self._format_response(response)

    def _format_response(self, api_response):
        """Convert API response to Slack format"""
        if api_response.success:
            return {
                "success": True,
                "message": api_response.message,
                "data": api_response.data
            }
        else:
            return {
                "success": False,
                "error": api_response.error
            }


# ==================== TEXT CONTENT FROM SLACK ====================

def slack_command_add_text(text_content: str, collection: str, metadata: dict):
    """
    Example handler for adding Slack messages/threads as documents

    Usage:
        # User clicks "Add to RAG" on a Slack message
        slack_command_add_text(
            text_content=message_text,
            collection="flexx",
            metadata={
                "channel": "engineering",
                "user": "john@example.com",
                "timestamp": "2025-10-13T14:00:00Z",
                "thread_id": "123456"
            }
        )
    """
    api = RAGAPI(verbose=False)

    response = api.add_document(
        text_content=text_content,
        collection=collection,
        source="slack",
        metadata=metadata
    )

    if response.success:
        return {
            "response_type": "ephemeral",
            "text": f"✅ Message added to {collection} collection!",
            "attachments": [
                {
                    "color": "good",
                    "text": f"Total chunks in collection: {response.data['total_chunks']}"
                }
            ]
        }
    else:
        if response.data and response.data.get('skipped'):
            return {
                "response_type": "ephemeral",
                "text": "⚠️ This message is already in the RAG system (duplicate)"
            }
        else:
            return {
                "response_type": "ephemeral",
                "text": f"❌ Failed to add message: {response.error}"
            }


# ==================== DEMO ====================

if __name__ == "__main__":
    print("=" * 60)
    print("Slack Integration Examples")
    print("=" * 60)

    # Example 1: Simple query using quick function
    print("\nExample 1: Quick query")
    print("-" * 60)
    result = quick_query(
        question="What is the flight scheduling system?",
        collection="flight-optimization"
    )
    print(json.dumps(result, indent=2))

    # Example 2: List collections
    print("\nExample 2: List collections")
    print("-" * 60)
    result = quick_list_collections()
    print(json.dumps(result, indent=2))

    # Example 3: Using persistent handler (recommended for production)
    print("\nExample 3: Persistent handler")
    print("-" * 60)
    handler = SlackRAGHandler()

    # This is fast because models are already loaded
    result1 = handler.handle_query(
        question="What is Phase 1?",
        collection="flight-optimization"
    )
    print("Query result:", result1['success'])

    # Another query - still fast
    result2 = handler.handle_list_collections()
    print("Collections:", len(result2['data']['collections']))

    print("\n" + "=" * 60)
    print("Examples complete!")
    print("\nFor production Slack bot:")
    print("1. Use SlackRAGHandler (persistent, loads models once)")
    print("2. Handle errors gracefully")
    print("3. Add rate limiting")
    print("4. Use background jobs for adding documents")
    print("=" * 60)
