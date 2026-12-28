from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str
    version: str


class CctvBase(BaseModel):
    location_id: int
    section: str
    stream_name: str | None = None
    recorder_channel: str | None = None
    delayed_seconds: int = 0
    exit_direction: Literal["left", "right", "up", "down", "upper_left", "upper_right",
                            "lower_left", "lower_right", "towards_camera", "away_from_camera"] | None = None

    @model_validator(mode="after")
    def validate_exit_direction_section(self):
        if self.exit_direction is not None and self.section.strip().lower() not in {"identifier", "kiosk"}:
            raise ValueError("Exit direction is supported only for identifier and kiosk cameras.")
        return self


class CctvCreate(CctvBase):
    pass


class CctvUpdate(CctvBase):
    pass


class CctvResponse(CctvBase):
    id: int
    created_at: datetime
    updated_at: datetime


class LocationOption(BaseModel):
    id: int
    name: str
    dahua_host: str | None = None
    dahua_username: str | None = None
    dahua_password: str | None = None
    rtsp_port: int | None = None
    notes: str | None = None
    has_endpoint_config: bool = False
    has_password_config: bool = False


class LocationEndpointUpsert(BaseModel):
    dahua_host: str
    dahua_username: str
    dahua_password: str | None = None
    rtsp_port: int = Field(default=554, ge=1, le=65535)
    notes: str | None = None


class WhitelistEntryCreate(BaseModel):
    method: str = Field(pattern="^(qrentry|entrylogs)$")
    entry_id: str
    status: str = Field(default="active", pattern="^(active|inactive)$")


class WhitelistEntryResponse(BaseModel):
    id: int
    method: str
    entry_id: str
    status: str
    resolved_value: str | None = None
    created_at: datetime
    updated_at: datetime


class BlockedEntryResponse(BaseModel):
    method: str
    entry_id: str
    display_value: str | None = None
    status: str
    created_at: str | None = None


class UpdateEntryStatusRequest(BaseModel):
    method: str = Field(pattern="^(qrentry|entrylogs)$")
    entry_id: str
    status: str = Field(pattern="^(ACCESS|BLOCKED|DEMANDING)$")


class WhitelistSourceOption(BaseModel):
    value: str
    label: str
    secondary_label: str | None = None
    status: str | None = None
    method: str | None = None


class PhoneNumberCreate(BaseModel):
    phone_number: str


class PhoneNumberResponse(BaseModel):
    value: str
    label: str
    secondary_label: str | None = None


class TriggerCreate(BaseModel):
    location_id: int
    aqara_event_id: str | None = None
    trigger_source: str = "aqara"
    trigger_time: datetime
    phone_entry_id: int | None = None
    credit_card_entry_id: int | None = None
    entry_source_type: str = Field(default="unknown", pattern="^(phone|credit_card|app|unknown)$")
    entry_match_status: str = Field(default="pending", pattern="^(pending|matched|unmatched|not_applicable|ambiguous)$")
    raw_payload: dict[str, Any] | None = None


class TriggerResponse(BaseModel):
    id: int
    location_id: int
    phone_entry_id: int | None = None
    credit_card_entry_id: int | None = None
    resolved_entry_label: str | None = None
    resolved_entry_value: str | None = None
    resolved_phone_number: str | None = None
    resolved_card_fingerprint: str | None = None
    entry_source_type: str = "unknown"
    entry_match_status: str = "pending"
    status: str
    trigger_time: datetime


class TriggerListItem(TriggerResponse):
    aqara_event_id: str | None = None
    trigger_source: str
    entry_source_type: str
    entry_match_status: str
    whitelist_hit: bool = False
    issue_reason: str | None = None
    latest_script_name: str | None = None
    latest_script_status: str | None = None
    latest_script_finished_at: datetime | None = None
    latest_error_log: str | None = None
    latest_video_asset_id: int | None = None
    latest_video_status: str | None = None
    trigger_frames: list[dict[str, Any]] = Field(default_factory=list)
    can_retry: bool = False
    retry_to_status: str | None = None
    unique_customer_count: int | None = None
    unique_customer_count_confidence: float | None = None
    unique_customer_count_source: str | None = None
    created_at: datetime
    updated_at: datetime


class SessionCreate(BaseModel):
    entry_trigger_id: int
    location_id: int
    exit_trigger_id: int | None = None
    start_time: datetime | None = None


class SessionManualCreateRequest(BaseModel):
    entry_video_asset_id: int
    exit_video_asset_id: int | None = None


class SessionVideoAttachRequest(BaseModel):
    video_asset_id: int
    section: str = Field(pattern="^(entry|exit|kiosk)$")
    sequence_no: int | None = None
    clip_start_time: datetime | None = None
    clip_end_time: datetime | None = None
    is_primary: bool = False
    metadata: dict[str, Any] | None = None


class SessionEndTimeUpdateRequest(BaseModel):
    end_time: datetime
    exit_trigger_id: int | None = None


class SessionStatusUpdateRequest(BaseModel):
    status: str = Field(
        pattern="^(pending|processing_entry|processing_kiosk|detected|not_detected|need_review|issue|whitelisted|closed)$"
    )


class SessionAssignTransactionsRequest(BaseModel):
    receipt_numbers: list[str] = Field(min_length=1)


class SessionResponse(BaseModel):
    id: int
    entry_trigger_id: int
    exit_trigger_id: int | None = None
    confidence_result_id: int | None = None
    location_id: int
    status: str
    start_time: datetime | None = None
    end_time: datetime | None = None
    total_item_brought: int = 0
    actual_items_brought: int = 0
    transaction_total_items: int = 0
    total_customer: int = 0
    customer_group_type: str | None = None
    age_brackets: list[str] | None = None
    issue_reason: str | None = None
    result_summary: dict[str, Any] | None = None


class SessionVideoLink(BaseModel):
    id: int
    session_id: int
    video_asset_id: int
    section: str
    sequence_no: int | None = None
    clip_start_time: datetime | None = None
    clip_end_time: datetime | None = None
    is_primary: bool = False
    video_status: str | None = None
    file_path: str | None = None
    video_url: str | None = None
    source_video_url: str | None = None


class SessionListItem(SessionResponse):
    location_name: str | None = None
    can_retry: bool = False
    linked_customer_count: int = 0
    linked_video_count: int = 0
    session_videos: list[SessionVideoLink] = []
    created_at: datetime
    updated_at: datetime


class SessionCustomerCreate(BaseModel):
    person_id: int
    enter_time: datetime | None = None
    kiosk_start_time: datetime | None = None
    leave_time: datetime | None = None
    match_status: str = "tracked"


class SessionCustomerResponse(BaseModel):
    id: int
    session_id: int
    person_id: int
    merged_into_session_customer_id: int | None = None
    enter_time: datetime | None = None
    kiosk_start_time: datetime | None = None
    leave_time: datetime | None = None
    match_status: str
    merge_reason: str | None = None
    merged_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class VideoAssetCreate(BaseModel):
    section: str = Field(pattern="^(entrance|kiosk)$")
    video_url: str
    file_path: str | None = None
    sequence_no: int | None = None
    captured_start_time: datetime | None = None
    captured_end_time: datetime | None = None
    retrieved_at: datetime | None = None
    analyzed_at: datetime | None = None
    retention_until: datetime | None = None
    status: str = Field(default="not_retrieved", pattern="^(not_retrieved|retrieving|ready|processing|processed|deleted|issue)$")
    trigger_id: int | None = None
    link_section: str | None = Field(default=None, pattern="^(entry|exit|kiosk)$")
    link_sequence_no: int | None = None
    clip_start_time: datetime | None = None
    clip_end_time: datetime | None = None
    is_primary: bool = False
    metadata: dict[str, Any] | None = None


class TransactionCreate(BaseModel):
    receipt_number: str
    transaction_time: datetime | None = None
    total_items: int = 0
    total_amount: float | None = None
    raw_payload: dict[str, Any] | None = None


class SessionTransactionResponse(BaseModel):
    id: int
    session_id: int
    receipt_number: str
    transaction_time: datetime | None = None
    total_items: int = 0
    total_amount: float | None = None
    raw_payload: dict[str, Any] | None = None


class SessionTransactionDetailResponse(BaseModel):
    session_transaction_id: int
    session_id: int
    receipt_number: str
    transaction_time: datetime | None = None
    transaction_total_amount: float | None = None
    transaction_status: str | None = None
    item_name: str | None = None
    barcode: str | None = None
    quantity: int = 0
    price: float | None = None
    subtotal: float | None = None
    raw_payload: dict[str, Any] | None = None
    kiosk_transaction_identification: dict[str, Any] | None = None


class ScriptRunResponse(BaseModel):
    script_run_id: int | None = None
    runner_job_id: str | None = None
    script_name: str
    model_name: str | None = None
    status: str
    command: list[str]
    stdout: str
    stderr: str
    message: str | None = None


class ScriptRunDetailResponse(BaseModel):
    script_run_id: int
    session_id: int | None = None
    trigger_id: int | None = None
    runner_job_id: str | None = None
    script_name: str
    model_name: str | None = None
    status: str
    command: list[str]
    stdout: str
    stderr: str
    runner_payload: dict[str, Any] = Field(default_factory=dict)
    cost_amount: float | str | None = None
    cost_currency: str | None = None
    cost_source: str | None = None
    log_object_key: str | None = None
    log_url: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None


class ScriptRunLocationCostResponse(BaseModel):
    location_id: int
    location_name: str | None = None
    total: float = 0
    gemini_total: float = 0
    deepseek_total: float = 0
    glm_total: float = 0
    openai_total: float = 0
    openrouter_total: float = 0
    runpod_total: float = 0
    other_total: float = 0


class ScriptRunMonthlyCostSummaryResponse(BaseModel):
    month: str
    currency: str = "USD"
    total: float = 0
    gemini_total: float = 0
    deepseek_total: float = 0
    glm_total: float = 0
    openai_total: float = 0
    openrouter_total: float = 0
    runpod_total: float = 0
    other_total: float = 0
    locations: list[ScriptRunLocationCostResponse] = Field(default_factory=list)


class SessionPipelineLogSectionResponse(BaseModel):
    label: str
    script_run: ScriptRunDetailResponse | None = None
    video_assets: list[dict[str, Any]] = Field(default_factory=list)


class SessionPipelineLogResponse(BaseModel):
    session_id: int
    entry: SessionPipelineLogSectionResponse
    kiosk: SessionPipelineLogSectionResponse
    exit: SessionPipelineLogSectionResponse


class EntryRunRequest(BaseModel):
    video_path: str
    model_name: str | None = None
    output_dir: str | None = None
    gallery_state_path: str | None = None


class KioskRunRequest(BaseModel):
    video_path: str
    model_name: str | None = None
    output_dir: str | None = None
    gallery_state_path: str | None = None


class RetrievalRequest(BaseModel):
    start_time: datetime
    end_time: datetime
    location_id: int


class RetrievalAcceptedResponse(BaseModel):
    ok: bool = True
    message: str
    video_asset_id: int
    trigger_id: int | None = None
    session_id: int | None = None
    location_id: int
    section: str
    status: str
    video_url: str
    file_path: str
    requested_start_time: datetime
    requested_end_time: datetime


class TriggerFrameItem(BaseModel):
    id: int
    frame_asset_id: int
    trigger_id: int
    frame_index: int
    sample_time: datetime | None = None
    image_url: str | None = None
    status: str
    created_at: datetime


class TriggerFrameAssetListItem(BaseModel):
    id: int
    trigger_id: int
    location_id: int
    start_time: datetime
    end_time: datetime
    status: str
    error: str | None = None
    phone_entry_id: int | None = None
    credit_card_entry_id: int | None = None
    trigger_source: str | None = None
    is_whitelisted: bool = False
    created_at: datetime
    updated_at: datetime
    frames: list[TriggerFrameItem] = Field(default_factory=list)


class SessionFinalizeRequest(BaseModel):
    kiosk_total_items: int = Field(ge=0)
    actual_items_brought: int | None = Field(default=None, ge=0)


class SessionFinalizeResponse(BaseModel):
    session_id: int
    status: str
    kiosk_total_items: int
    transaction_total_items: int
    actual_items_brought: int
    result_summary: dict[str, Any]


class CustomerGalleryCreate(BaseModel):
    location_id: int
    person_id: int
    session_customer_id: int | None = None
    image_url: str | None = None
    image_public_url: str | None = None
    image_kind: str = "reid_view"
    embedding_osnet: list[float] | None = None
    embedding_fashion: list[float] | None = None
    metadata: dict[str, Any] | None = None


class CustomerGalleryResponse(BaseModel):
    id: int
    location_id: int
    session_id: int
    session_customer_id: int | None = None
    person_id: int
    image_url: str | None = None
    image_public_url: str | None = None
    image_kind: str
    embedding_osnet: Any | None = None
    embedding_fashion: Any | None = None
    metadata: dict[str, Any] | None = None
    created_at: datetime


class ActiveGalleryUpsert(BaseModel):
    session_id: int | None = None
    person_id: int | None = None
    image_url: str | None = None
    image_kind: str = "reid_view"
    embedding_osnet: list[float] | None = None
    embedding_fashion: list[float] | None = None
    metadata: dict[str, Any] | None = None


class TheftListItem(BaseModel):
    id: str
    reference: str | None = None
    location_id: str | None = None
    status: str
    total_amount: float | None = None
    created_at: datetime | None = None
    metadata: dict[str, Any] | None = None
    session_customer_id: int
    person_id: int | None = None


class ThiefAlertItem(BaseModel):
    id: int
    location_id: int
    method: str
    detail: str
    checked: bool
    created_at: datetime | None = None
    session_id: int | None = None


class ThiefAlertSummary(BaseModel):
    unchecked_count: int = 0


class ThiefAlertCheckResponse(BaseModel):
    ok: bool = True
    id: int
    checked: bool


class AlertKioskRetrievalRequest(BaseModel):
    before_seconds: int = Field(default=60, ge=0)
    after_seconds: int = Field(default=20, ge=0)


class ActiveGalleryResponse(BaseModel):
    id: int
    location_id: int
    session_id: int | None = None
    session_customer_id: int
    person_id: int | None = None
    image_url: str | None = None
    image_kind: str
    embedding_osnet: Any | None = None
    embedding_fashion: Any | None = None
    metadata: dict[str, Any] | None = None
    created_at: datetime
    updated_at: datetime


class VideoAssetListItem(BaseModel):
    id: int
    trigger_id: int | None = None
    location_id: int | None = None
    section: str
    sequence_no: int | None = None
    video_url: str | None = None
    file_path: str | None = None
    captured_start_time: datetime | None = None
    captured_end_time: datetime | None = None
    retrieved_at: datetime | None = None
    analyzed_at: datetime | None = None
    retention_until: datetime | None = None
    status: str
    metadata: dict[str, Any] | None = None
    created_at: datetime
    session_link_count: int = 0
    primary_session_id: int | None = None
    session_ids: str | None = None
    latest_script_name: str | None = None
    latest_script_status: str | None = None
    latest_script_finished_at: datetime | None = None
    latest_error_log: str | None = None
    can_retry: bool = False
    retry_to_status: str | None = None
