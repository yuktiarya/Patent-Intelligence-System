
# This file defines the request structure for patent similarity search.

from pydantic import BaseModel, Field


class SimilarityRequest(BaseModel):

    title: str = Field(min_length=1)

    abstract: str = Field(min_length=1)

    top_k: int = Field(default=10, ge=1, le=20)
