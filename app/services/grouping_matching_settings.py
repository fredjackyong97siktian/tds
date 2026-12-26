"""One runtime settings document for the Jev grouping redesign."""
import json
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from .. import repositories

SETTING_KEY = "grouping_matching_settings"
SLIDE_ENABLED = False
EXPAND_ENABLED = False


def active_stages():
    return ("adjacent",) + (("sliding",) if SLIDE_ENABLED else ()) + (("expand",) if EXPAND_ENABLED else ())


class MatchingSettings(BaseModel):
    architecture: Literal["sliding", "legacy"] = "sliding"
    model: str = Field(default="typesafe/jev-1.14", pattern=r"^typesafe/jev-[A-Za-z0-9._-]+$")
    max_images: int = Field(default=36, ge=12, le=90, strict=True)
    max_triggers: int = Field(default=6, ge=2, le=15, strict=True)
    overlap: int = Field(default=2, ge=0, le=14, strict=True)
    batch_minutes: int = Field(default=30, ge=1, le=120, strict=True)
    visit_minutes: int = Field(default=30, ge=1, le=120, strict=True)
    expand_before: int = Field(default=2, ge=0, le=10, strict=True)
    expand_after: int = Field(default=2, ge=0, le=10, strict=True)
    cache_enabled: bool = True
    cache_hours: int = Field(default=24, ge=1, le=168, strict=True)
    pair_min_probability: float = Field(default=0.8, ge=0, le=1)

    @model_validator(mode="after")
    def validate_overlap(self):
        if self.overlap >= self.max_triggers:
            raise ValueError("Overlap must be smaller than the maximum trigger count.")
        return self


def load(db):
    value = repositories.get_app_setting(db, SETTING_KEY)
    return MatchingSettings.model_validate(json.loads(value)) if value else MatchingSettings()
