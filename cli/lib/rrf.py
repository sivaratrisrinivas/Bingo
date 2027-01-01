"""Reciprocal rank fusion. Kept free of model imports so the deployed search can reuse it."""

from .search_utils import format_search_result


def rrf_score(rank: int, k: int = 60) -> float:
    """Calculate RRF score for a given rank."""
    return 1 / (k + rank)


def rrf_combine_search_results(
    bm25_results: list[dict], semantic_results: list[dict], k: int = 60
) -> list[dict]:
    """
    Combine BM25 and semantic search results using Reciprocal Rank Fusion (RRF).
    
    Args:
        bm25_results: List of BM25 search results
        semantic_results: List of semantic search results
        k: RRF constant (default 60)
    
    Returns:
        List of results sorted by RRF score in descending order
    """
    # Map document IDs to documents and their ranks/scores
    doc_data = {}
    
    # Process BM25 results with ranks (1-indexed)
    for rank, result in enumerate(bm25_results, start=1):
        doc_id = result["id"]
        if doc_id not in doc_data:
            doc_data[doc_id] = {
                "id": doc_id,
                "title": result["title"],
                "document": result.get("document", ""),
                "bm25_rank": rank,
                "semantic_rank": None,
                "rrf_score": 0.0,
            }
        # Calculate and add BM25 RRF score
        doc_data[doc_id]["rrf_score"] += rrf_score(rank, k)
    
    # Process semantic results with ranks (1-indexed)
    for rank, result in enumerate(semantic_results, start=1):
        doc_id = result["id"]
        if doc_id not in doc_data:
            doc_data[doc_id] = {
                "id": doc_id,
                "title": result["title"],
                "document": result.get("document", ""),
                "bm25_rank": None,
                "semantic_rank": rank,
                "rrf_score": 0.0,
            }
        else:
            doc_data[doc_id]["semantic_rank"] = rank
        # Calculate and add semantic RRF score (sum if doc appears in both)
        doc_data[doc_id]["rrf_score"] += rrf_score(rank, k)
    
    # Convert to list and sort by RRF score descending
    results = []
    for doc_id, data in doc_data.items():
        result = format_search_result(
            doc_id=data["id"],
            title=data["title"],
            document=data["document"],
            score=data["rrf_score"],
            bm25_rank=data["bm25_rank"],
            semantic_rank=data["semantic_rank"],
        )
        results.append(result)
    
    return sorted(results, key=lambda x: x["score"], reverse=True)
