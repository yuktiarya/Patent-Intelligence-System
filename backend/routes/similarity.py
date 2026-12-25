
# This file creates the API endpoint for patent similarity search.

from fastapi import APIRouter, HTTPException

from backend.schemas.similarity import SimilarityRequest
from backend.services.similarity_service import search_similar_patents


router = APIRouter(tags=["Patent Similarity Search"])


@router.post("/similarity-search")
def similarity_search(request: SimilarityRequest):

    # Combine the patent title and abstract.
    query_text = (
        request.title.strip() + " " +
        request.abstract.strip()
    )

    try:

        # Find the most similar patent applications.
        results = search_similar_patents(
            query_text,
            request.top_k
        )

        return {
            "query_title": request.title,
            "total_results": len(results),
            "similar_patents": results
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Similarity search failed: {str(error)}"
        )
