
# This file provides the API endpoint for innovation landscape analysis.

from fastapi import APIRouter, HTTPException, Query

from backend.services.innovation_service import (
    get_innovation_landscape
)


router = APIRouter(tags=["Innovation Landscape"])


@router.get("/innovation-landscape")
def innovation_landscape(
    top_k: int = Query(default=10, ge=1, le=100)
):
    # Return inventor and innovation landscape statistics.
    try:
        return get_innovation_landscape(top_k=top_k)

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Innovation landscape analysis failed: {str(error)}"
        )
