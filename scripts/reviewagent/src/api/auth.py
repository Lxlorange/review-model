from fastapi import Header, HTTPException
from .config import settings


async def verify_api_key(x_api_key: str = Header(None)):
    if not settings.external_api_keys:
        return x_api_key
    if not x_api_key or x_api_key not in settings.external_api_keys:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    return x_api_key
