from fastapi import APIRouter, Depends, HTTPException
from typing import Literal
import os
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..config import settings
from ..db import get_transaction_db
from .. import repositories
from ..services import workflow_service


router = APIRouter(prefix="/api/v1/settings", tags=["settings"])

from ..services.grouping_matching_settings import MatchingSettings


@router.get("/grouping-matching")
def get_grouping_matching(db: Session = Depends(get_transaction_db)) -> dict:
    from ..services import grouping_matching_settings
    return grouping_matching_settings.load(db).model_dump()


@router.put("/grouping-matching")
def update_grouping_matching(payload: MatchingSettings, db: Session = Depends(get_transaction_db)) -> dict:
    import json
    from ..services import grouping_matching_settings
    repositories.set_app_setting(db, grouping_matching_settings.SETTING_KEY, json.dumps(payload.model_dump()))
    return {"ok": True, **payload.model_dump()}


class FramesPerTriggerRequest(BaseModel):
    frames_per_trigger: int


class DetectionAnalysisModelRequest(BaseModel):
    model: str = Field(min_length=3, max_length=200)


@router.get("/detection-analysis-model")
def get_detection_analysis_model(db: Session = Depends(get_transaction_db)) -> dict:
    from ..services import detection_settings
    return {"model": detection_settings.current_model(db), "default": detection_settings.DEFAULT_MODEL,
            "options": detection_settings.MODEL_OPTIONS}


@router.put("/detection-analysis-model")
def update_detection_analysis_model(payload: DetectionAnalysisModelRequest, db: Session = Depends(get_transaction_db)) -> dict:
    from ..services import detection_settings
    try:
        model = detection_settings.validate_model(payload.model)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    repositories.set_app_setting(db, detection_settings.SETTING_KEY, model)
    return {"ok": True, "model": model}


class GroupingExpandDurationRequest(BaseModel):
    duration_minutes: int = Field(ge=1, le=120, strict=True)


class TransactionAssignmentControlRequest(BaseModel):
    enabled: bool


@router.get("/transaction-assignment-control")
def get_transaction_assignment_control(db: Session = Depends(get_transaction_db)) -> dict:
    from ..services import transaction_assignment
    return {"enabled": transaction_assignment.is_enabled(db)}


@router.put("/transaction-assignment-control")
def update_transaction_assignment_control(payload: TransactionAssignmentControlRequest,
                                          db: Session = Depends(get_transaction_db)) -> dict:
    from ..services import transaction_assignment
    repositories.set_app_setting(db, transaction_assignment.ENABLED_SETTING_KEY, "true" if payload.enabled else "false")
    if payload.enabled:
        repositories.set_worker_paused(db, "theft_confidence_analysis", False)
    return {"ok": True, "enabled": payload.enabled}


@router.get("/grouping-expand-duration")
def get_grouping_expand_duration(db: Session = Depends(get_transaction_db)) -> dict:
    from ..services import grouping_expand
    return {"duration_minutes": grouping_expand.duration_minutes(db), "default": grouping_expand.DEFAULT_MINUTES}


@router.put("/grouping-expand-duration")
def update_grouping_expand_duration(payload: GroupingExpandDurationRequest,
                                   db: Session = Depends(get_transaction_db)) -> dict:
    from ..services import grouping_expand
    repositories.set_app_setting(db, grouping_expand.SETTING_KEY, str(payload.duration_minutes))
    return {"ok": True, "duration_minutes": payload.duration_minutes}


class KioskAnalysisDisabledRequest(BaseModel):
    disabled: bool


class JevStageProviderRequest(BaseModel):
    provider: Literal["jev", "inherit"]


@router.get("/jev-stage-providers")
def get_jev_stage_providers(db: Session = Depends(get_transaction_db)) -> dict:
    return {
        "adjacent": workflow_service._current_jev_stage_provider(db, "adjacent"),
        "carry": workflow_service._current_jev_stage_provider(db, "carry"),
        "presence": workflow_service._current_jev_stage_provider(db, "presence"),
        "openrouter_key_configured": bool(str(settings.openrouter_api_key or os.environ.get("OPENROUTER_API_KEY") or "").strip()),
        "model": "typesafe/jev-1.14",
        "minimum_choice_confidence": workflow_service.jev_pipeline.MIN_CHOICE_CONFIDENCE,
    }


@router.put("/jev-stage-providers/{stage}")
def update_jev_stage_provider(stage: Literal["adjacent", "carry", "presence"], payload: JevStageProviderRequest,
                              db: Session = Depends(get_transaction_db)) -> dict:
    repositories.set_app_setting(db, f"{stage}_provider", payload.provider)
    return {"ok": True, "stage": stage, "provider": payload.provider}


@router.get("/grouping-frames-per-trigger")
def get_grouping_frames_per_trigger(db: Session = Depends(get_transaction_db)) -> dict:
    return {
        "frames_per_trigger": workflow_service._grouping_frames_per_trigger(db),  # noqa: SLF001
        "default": settings.grouping_gemini_frames_per_trigger,
    }


@router.put("/grouping-frames-per-trigger")
def update_grouping_frames_per_trigger(
    payload: FramesPerTriggerRequest,
    db: Session = Depends(get_transaction_db),
) -> dict:
    if not (1 <= payload.frames_per_trigger <= 20):
        raise HTTPException(status_code=400, detail="frames_per_trigger must be between 1 and 20.")
    repositories.set_app_setting(
        db,
        workflow_service._GROUPING_FRAMES_PER_TRIGGER_APP_SETTING_KEY,  # noqa: SLF001
        str(payload.frames_per_trigger),
    )
    return {"ok": True, "frames_per_trigger": payload.frames_per_trigger}


@router.get("/kiosk-analysis-disabled")
def get_kiosk_analysis_disabled(db: Session = Depends(get_transaction_db)) -> dict:
    return {"disabled": workflow_service._is_kiosk_analysis_disabled(db)}  # noqa: SLF001


@router.put("/kiosk-analysis-disabled")
def update_kiosk_analysis_disabled(
    payload: KioskAnalysisDisabledRequest,
    db: Session = Depends(get_transaction_db),
) -> dict:
    repositories.set_app_setting(
        db,
        workflow_service._KIOSK_ANALYSIS_DISABLED_APP_SETTING_KEY,  # noqa: SLF001
        "true" if payload.disabled else "false",
    )
    return {"ok": True, "disabled": payload.disabled}
