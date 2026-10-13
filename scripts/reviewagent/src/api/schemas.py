from pydantic import BaseModel, Field
from typing import Optional, List

from api.config import settings


class SubmitRequest(BaseModel):
    file_name: str = Field(..., max_length=1000)
    file_content: str = Field(..., max_length=settings.max_content_chars)


class SubmitResponse(BaseModel):
    success: bool = True
    job_id: str
    message: str
    total_rules: int


class ErrorResponse(BaseModel):
    success: bool = False
    error_code: str
    message: str
    max_length: Optional[int] = None
    current_length: Optional[int] = None
    suggestion: Optional[str] = None
    min_length: Optional[int] = None
