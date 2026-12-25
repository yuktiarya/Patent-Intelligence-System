
# This file provides the API endpoint for technology trend analysis.

from fastapi import APIRouter, Query

from backend.services.trend_service import get_technology_trends


router = APIRouter(tags=["Technology Trends"])


@router.get("/technology-trends")
def technology_trends(
    top_k: int = Query(default=10, ge=1, le=100)
):
    # Return yearly trends and the most frequent CPC categories.
    return get_technology_trends(top_k=top_k)
