#!/usr/bin/env python3
"""Test the query system end-to-end."""
import os
os.environ["DEBUG"] = "true"

from app.rag.retriever import DocumentRetriever
from app.services.query_service import QueryService

# Test document retrieval
print("=== Testing Document Retrieval ===")
retriever = DocumentRetriever()
results = retriever.search("What is SmartGuard?", top_k=5)
print(f"Search results: {len(results)} documents found")
for i, result in enumerate(results, 1):
    print(f"\n{i}. Score: {result.score:.4f}")
    print(f"   Document ID: {result.document_id}")
    print(f"   Content (first 200 chars): {result.document[:200]}")

# Test query service
print("\n\n=== Testing Query Service ===")
qs = QueryService()
qs.initialize()
print("QueryService initialized successfully")
print(f"Agent graph: {qs.agent_graph is not None}")

# Try a simple query
print("\nAttempting query...")
response = qs.ask("What is SmartGuard?")
print(f"Answer: {response.answer}")
print(f"Confidence: {response.confidence}")
print(f"Citation count: {len(response.citations)}")
print(f"Source chunks: {len(response.source_chunks)}")
print(f"Thread ID: {response.thread_id}")
