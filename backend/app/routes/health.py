from fastapi import APIRouter

from app.config import SUPPORTED_SCHEMA_VERSION, TRACECOLLAPSE_VERSION, get_settings
from app.schemas import AppConfigRead


router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/config", response_model=AppConfigRead)
def config() -> AppConfigRead:
    return AppConfigRead(
        tracecollapse_version=TRACECOLLAPSE_VERSION,
        schema_version=SUPPORTED_SCHEMA_VERSION,
        scoring_config=get_settings().scoring_config(),
    )
