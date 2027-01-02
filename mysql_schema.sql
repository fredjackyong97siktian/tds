-- MySQL schema for theft-detection business data
--
-- Target database:
--   sesamedb
--
-- Recommended:
--   Create a dedicated MySQL user for the FastAPI server with
--   SELECT, INSERT, UPDATE, and only the minimum extra privileges needed.
--
-- Example:
--   CREATE DATABASE IF NOT EXISTS sesamedb.tds_sesamedb CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
--   CREATE USER 'theft_api'@'%' IDENTIFIED BY 'change_me';
--   GRANT SELECT, INSERT, UPDATE, DELETE ON sesamedb.tds_* TO 'theft_api'@'%';
--   FLUSH PRIVILEGES;
--
-- Then:
--   USE sesamedb;
--   SOURCE mysql_schema.sql;

CREATE TABLE IF NOT EXISTS sesamedb.tds_paid_transaction_assignment (
    location_id BIGINT NOT NULL,
    receipt_number VARCHAR(255) NOT NULL,
    payment_time_utc DATETIME(6) NOT NULL,
    entry_trigger_id BIGINT NULL,
    status VARCHAR(20) NOT NULL,
    method VARCHAR(30) NOT NULL,
    context_hash CHAR(64) NOT NULL,
    evidence JSON NOT NULL,
    script_run_id BIGINT NULL,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    PRIMARY KEY (location_id, receipt_number),
    KEY idx_paid_assignment_entry (entry_trigger_id),
    CONSTRAINT chk_paid_assignment_status CHECK (status IN ('assigned', 'none', 'uncertain', 'error'))
);

CREATE TABLE IF NOT EXISTS sesamedb.tds_whitelist_entry (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    method VARCHAR(50) NOT NULL,
    entry_id VARCHAR(255) NOT NULL,
    status VARCHAR(30) NOT NULL DEFAULT 'active',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    UNIQUE KEY idx_whitelist_entry_method_entry_id (method, entry_id)
);

-- Blocking is not a table TDS owns: the door-entry system's own
-- phonenumber/fingerprint tables carry a `status` column (ACCESS/BLOCKED,
-- plus DEMANDING for cards) that it already checks itself - see
-- repositories.list_blocked_entries / update_entry_status.

CREATE TABLE IF NOT EXISTS sesamedb.tds_location_endpoint (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    location_id BIGINT NOT NULL,
    dahua_host VARCHAR(255) NOT NULL,
    dahua_username VARCHAR(255) NOT NULL,
    dahua_password_encrypted TEXT NOT NULL,
    rtsp_port INT NOT NULL DEFAULT 554,
    notes TEXT,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    UNIQUE KEY uq_location_endpoint_location_id (location_id)
);

CREATE TABLE IF NOT EXISTS sesamedb.tds_cctv (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    location_endpoint_id BIGINT NOT NULL,
    section VARCHAR(50) NOT NULL,
    stream_name VARCHAR(255),
    recorder_channel VARCHAR(100),
    delayed_seconds INT NOT NULL DEFAULT 0,
    delayed_updated_at DATETIME DEFAULT NULL COMMENT 'When delayed_seconds was last recalibrated against the NVR''s own clock - refreshed at most once per calendar day.',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    UNIQUE KEY idx_cctv_location_endpoint_section (location_endpoint_id, section),
    CONSTRAINT fk_cctv_location_endpoint
        FOREIGN KEY (location_endpoint_id) REFERENCES tds_location_endpoint(id)
        ON UPDATE CASCADE
        ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS sesamedb.tds_trigger_event (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    location_id BIGINT NOT NULL,
    aqara_event_id VARCHAR(255),
    trigger_source VARCHAR(100) NOT NULL DEFAULT 'aqara',
    trigger_time DATETIME NOT NULL,
    phone_entry_id BIGINT COMMENT 'Optional link to the phone-based entry record if this trigger was matched by phone.',
    credit_card_entry_id BIGINT COMMENT 'Optional link to the credit-card-based entry record if this trigger was matched by card.',
    entry_source_type VARCHAR(30) NOT NULL DEFAULT 'unknown' COMMENT 'How the door was opened or resolved: phone, credit_card, app, unknown.',
    entry_match_status VARCHAR(30) NOT NULL DEFAULT 'pending' COMMENT 'Whether entry identity resolution is pending, matched, unmatched, not_applicable, or ambiguous.',
    status VARCHAR(30) NOT NULL DEFAULT 'pending',
    whitelist_hit TINYINT(1) NOT NULL DEFAULT 0,
    raw_payload JSON,
    issue_reason TEXT,
    unique_customer_count SMALLINT DEFAULT NULL COMMENT 'Model-estimated count of distinct people visible together in this trigger''s own frames - NULL until some grouping stage has estimated it.',
    unique_customer_count_confidence FLOAT DEFAULT NULL,
    unique_customer_count_source VARCHAR(20) DEFAULT NULL COMMENT 'Which grouping stage produced the estimate: adjacent, direct, or repair.',
    customer_group_type VARCHAR(20) DEFAULT NULL COMMENT 'Model-estimated relationship of the people in this trigger: solo, couple, family, or friends - from the same estimate as unique_customer_count.',
    age_brackets JSON DEFAULT NULL COMMENT 'Model-estimated age bracket per distinct person in this trigger, e.g. ["adult","child"].',
    appearance_description VARCHAR(255) DEFAULT NULL COMMENT 'Short, reusable description of this trigger''s primary actor (clothing/footwear/carried items) from the grouping model - carried forward into later stages/batches as a matching aid.',
    appearance_direction VARCHAR(10) DEFAULT NULL COMMENT 'Grouping model''s own entry/exit/unclear read for this trigger, independent of identity.',
    appearance_source VARCHAR(20) DEFAULT NULL COMMENT 'Which grouping stage produced appearance_description/appearance_direction: adjacent, direct, or repair.',
    appearance_updated_at DATETIME DEFAULT NULL,
    appearance_attributes JSON DEFAULT NULL COMMENT 'Structured appearance breakdown (top_color, top_type, bottom_color, bottom_type, footwear_color, footwear_type, distinguishing_features) - deliberately excludes gender. Used by grouping_text as a cheap pre-filter before spending an API call on a candidate.',
    motion_person_present TINYINT(1) DEFAULT NULL COMMENT 'For trigger_source=motion_sensor only: whether a human was confirmed present in this trigger''s frames. NULL = not yet checked (or the check failed - treated as present for grouping purposes).',
    motion_person_present_confidence FLOAT DEFAULT NULL,
    motion_person_checked_at DATETIME DEFAULT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    KEY idx_trigger_event_location_time (location_id, trigger_time),
    KEY idx_trigger_event_phone_entry_id (phone_entry_id),
    KEY idx_trigger_event_credit_card_entry_id (credit_card_entry_id),
    CONSTRAINT chk_trigger_status
        CHECK (status IN ('pending', 'video_pending', 'processing', 'done', 'issue', 'whitelisted')),
    CONSTRAINT chk_trigger_entry_source_type
        CHECK (entry_source_type IN ('phone', 'credit_card', 'app', 'unknown')),
    CONSTRAINT chk_trigger_entry_match_status
        CHECK (entry_match_status IN ('pending', 'matched', 'unmatched', 'not_applicable', 'ambiguous')),
    CONSTRAINT chk_trigger_entry_reference
        CHECK (
            (phone_entry_id IS NULL OR credit_card_entry_id IS NULL)
            AND (
                entry_source_type <> 'phone' OR phone_entry_id IS NOT NULL
            )
            AND (
                entry_source_type <> 'credit_card' OR credit_card_entry_id IS NOT NULL
            )
        )
);

CREATE TABLE IF NOT EXISTS sesamedb.tds_session (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    entry_trigger_id BIGINT NOT NULL,
    exit_trigger_id BIGINT,
    location_id BIGINT NOT NULL,
    start_time DATETIME,
    end_time DATETIME,
    total_item_brought INT NOT NULL DEFAULT 0,
    actual_items_brought INT NOT NULL DEFAULT 0,
    transaction_total_items INT NOT NULL DEFAULT 0,
    total_customer INT NOT NULL DEFAULT 0,
    status VARCHAR(30) NOT NULL DEFAULT 'pending',
    result_summary JSON,
    issue_reason TEXT,
    grouping_id BIGINT,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    KEY idx_session_entry_trigger_id (entry_trigger_id),
    KEY idx_session_exit_trigger_id (exit_trigger_id),
    KEY idx_session_location_created (location_id, created_at),
    KEY idx_session_created_at (created_at, id),
    KEY idx_session_grouping (grouping_id),
    CONSTRAINT fk_session_entry_trigger
        FOREIGN KEY (entry_trigger_id) REFERENCES tds_trigger_event(id),
    CONSTRAINT fk_session_exit_trigger
        FOREIGN KEY (exit_trigger_id) REFERENCES tds_trigger_event(id),
    CONSTRAINT chk_session_status
        CHECK (status IN ('pending', 'processing_entry', 'processing_kiosk', 'detected', 'not_detected', 'need_review', 'issue', 'whitelisted', 'closed'))
);

CREATE TABLE IF NOT EXISTS sesamedb.tds_session_customer (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    session_id BIGINT NOT NULL,
    person_id INT NOT NULL,
    merged_into_session_customer_id BIGINT COMMENT 'If this row is a duplicate ReID/person track within the same session, point to the canonical session_customer row.',
    enter_time DATETIME,
    kiosk_start_time DATETIME,
    leave_time DATETIME,
    match_status VARCHAR(30) NOT NULL DEFAULT 'tracked',
    merge_reason TEXT,
    merged_at DATETIME,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    UNIQUE KEY uq_session_customer (session_id, person_id),
    KEY idx_session_customer_merged_into (merged_into_session_customer_id),
    CONSTRAINT fk_session_customer_session
        FOREIGN KEY (session_id) REFERENCES tds_session(id) ON DELETE CASCADE,
    CONSTRAINT fk_session_customer_merged_into
        FOREIGN KEY (merged_into_session_customer_id) REFERENCES tds_session_customer(id) ON DELETE SET NULL,
    CONSTRAINT chk_session_customer_match_status
        CHECK (match_status IN ('tracked', 'merged', 'resolved', 'issue'))
);

CREATE TABLE IF NOT EXISTS sesamedb.tds_session_transaction (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    session_id BIGINT NOT NULL,
    receipt_number VARCHAR(255) NOT NULL,
    transaction_time DATETIME,
    total_items INT NOT NULL DEFAULT 0,
    total_amount DECIMAL(12, 2),
    raw_payload JSON,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    KEY idx_session_transaction_session_id (session_id),
    CONSTRAINT fk_session_transaction_session
        FOREIGN KEY (session_id) REFERENCES tds_session(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS sesamedb.tds_video_asset (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    trigger_id BIGINT,
    section VARCHAR(30) NOT NULL,
    sequence_no INT,
    video_url TEXT NOT NULL,
    file_path TEXT,
    captured_start_time DATETIME,
    captured_end_time DATETIME,
    retrieved_at DATETIME COMMENT 'When ffmpeg successfully finished retrieving the source clip.',
    analyzed_at DATETIME COMMENT 'When the video finished successful analysis processing.',
    retention_until DATETIME COMMENT 'Delete the stored video file/object and this row after this timestamp; use 3-day retention by default.',
    status VARCHAR(30) NOT NULL DEFAULT 'not_retrieved' COMMENT 'Video lifecycle: not_retrieved, retrieving, 10_frames_retrieved, ready, deleted, or issue.',
    metadata JSON,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    KEY idx_video_asset_trigger_id (trigger_id),
    KEY idx_video_asset_section_sequence (section, sequence_no),
    KEY idx_video_asset_retention_until (retention_until),
    CONSTRAINT fk_video_asset_trigger
        FOREIGN KEY (trigger_id) REFERENCES tds_trigger_event(id) ON DELETE CASCADE,
    CONSTRAINT chk_video_asset_section
        CHECK (section IN ('entrance', 'kiosk')),
    CONSTRAINT chk_video_asset_status
        CHECK (status IN ('not_retrieved', 'retrieving', 'frames_retrieved', '10_frames_retrieved', 'ready', 'processing', 'processed', 'deleted', 'issue'))
);

CREATE TABLE IF NOT EXISTS sesamedb.tds_trigger_frame_asset (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    trigger_id BIGINT NOT NULL,
    location_id BIGINT NOT NULL,
    start_time DATETIME NOT NULL,
    end_time DATETIME NOT NULL,
    status VARCHAR(30) NOT NULL DEFAULT 'not_retrieved',
    error TEXT,
    retry_count INT NOT NULL DEFAULT 0 COMMENT 'Incremented on every retrieval attempt claimed - once it reaches MAX_FRAME_RETRIEVAL_ATTEMPTS, the row is left at issue for good instead of being requeued forever.',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    KEY idx_trigger_frame_asset_trigger_id (trigger_id),
    KEY idx_trigger_frame_asset_location_status (location_id, status),
    KEY idx_trigger_frame_asset_status_start (status, start_time),
    CONSTRAINT fk_trigger_frame_asset_trigger
        FOREIGN KEY (trigger_id) REFERENCES tds_trigger_event(id) ON DELETE CASCADE,
    CONSTRAINT chk_trigger_frame_asset_status
        CHECK (status IN ('not_retrieved', 'retrieving', 'retrieved', 'processing', 'processed', 'deleted', 'issue'))
);

CREATE TABLE IF NOT EXISTS sesamedb.tds_trigger_frame (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    frame_asset_id BIGINT NOT NULL,
    trigger_id BIGINT NOT NULL,
    frame_index INT NOT NULL,
    sample_time DATETIME,
    image_url TEXT,
    status VARCHAR(30) NOT NULL DEFAULT 'ok',
    is_best_for_verification TINYINT(1) NOT NULL DEFAULT 0,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uq_trigger_frame_asset_index (frame_asset_id, frame_index),
    KEY idx_trigger_frame_trigger_id (trigger_id),
    CONSTRAINT fk_trigger_frame_asset
        FOREIGN KEY (frame_asset_id) REFERENCES tds_trigger_frame_asset(id) ON DELETE CASCADE,
    CONSTRAINT fk_trigger_frame_trigger
        FOREIGN KEY (trigger_id) REFERENCES tds_trigger_event(id) ON DELETE CASCADE,
    CONSTRAINT chk_trigger_frame_status
        CHECK (status IN ('ok', 'failed', 'deleted'))
);

CREATE TABLE IF NOT EXISTS sesamedb.tds_worker_control (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    worker_name VARCHAR(50) NOT NULL,
    paused TINYINT(1) NOT NULL DEFAULT 0,
    paused_at DATETIME,
    resumed_at DATETIME,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    UNIQUE KEY uq_worker_control_worker_name (worker_name),
    CONSTRAINT chk_worker_control_name
        CHECK (worker_name IN ('retrieval', 'grouping', 'theft_confidence_analysis', 'entrance_analysis', 'kiosk_analysis')),
    CONSTRAINT chk_worker_control_paused
        CHECK (paused IN (0, 1))
);

CREATE TABLE IF NOT EXISTS sesamedb.tds_app_setting (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    setting_key VARCHAR(80) NOT NULL,
    setting_value TEXT,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    UNIQUE KEY uq_app_setting_key (setting_key)
);

CREATE TABLE IF NOT EXISTS sesamedb.tds_session_video_asset (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    session_id BIGINT NOT NULL,
    video_asset_id BIGINT NOT NULL,
    section VARCHAR(30) NOT NULL,
    sequence_no INT,
    clip_start_time DATETIME,
    clip_end_time DATETIME,
    is_primary TINYINT(1) NOT NULL DEFAULT 0,
    metadata JSON,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uq_session_video_asset_session_video_section (session_id, video_asset_id, section),
    KEY idx_session_video_asset_session_section_sequence (session_id, section, sequence_no),
    KEY idx_session_video_asset_video_asset_id (video_asset_id),
    CONSTRAINT fk_session_video_asset_session
        FOREIGN KEY (session_id) REFERENCES tds_session(id) ON DELETE CASCADE,
    CONSTRAINT fk_session_video_asset_video_asset
        FOREIGN KEY (video_asset_id) REFERENCES tds_video_asset(id) ON DELETE CASCADE,
    CONSTRAINT chk_session_video_asset_section
        CHECK (section IN ('entry', 'exit', 'kiosk')),
    CONSTRAINT chk_session_video_asset_primary
        CHECK (is_primary IN (0, 1))
);

CREATE TABLE IF NOT EXISTS sesamedb.tds_script_run (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    session_id BIGINT,
    trigger_id BIGINT,
    script_name VARCHAR(50) NOT NULL,
    model_name VARCHAR(255),
    runner_job_id VARCHAR(255),
    runner_payload JSON,
    status VARCHAR(30) NOT NULL DEFAULT 'pending',
    command TEXT NOT NULL,
    stdout_log LONGTEXT,
    stderr_log LONGTEXT,
    cost_amount DECIMAL(12,6),
    cost_currency VARCHAR(10) NOT NULL DEFAULT 'USD',
    cost_source VARCHAR(50),
    started_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    finished_at DATETIME,
    UNIQUE KEY uq_script_run_runner_job_id (runner_job_id),
    KEY idx_script_run_session_id (session_id),
    KEY idx_script_run_trigger_id (trigger_id),
    CONSTRAINT fk_script_run_session
        FOREIGN KEY (session_id) REFERENCES tds_session(id) ON DELETE CASCADE,
    CONSTRAINT fk_script_run_trigger
        FOREIGN KEY (trigger_id) REFERENCES tds_trigger_event(id) ON DELETE CASCADE,
    CONSTRAINT chk_script_run_name
        CHECK (script_name IN ('retrieve_video', 'retrieve_frame', 'entry', 'kiosk', 'kiosk_match', 'grouping', 'carry_confidence', 'grouping_repair', 'detection_analysis')),
    CONSTRAINT chk_script_run_status
        CHECK (status IN ('pending', 'running', 'success', 'failed'))
);

-- Theft Action (Beta): audit trail for a human-triggered Stripe charge or
-- WhatsApp message sent against a session whose kiosk analysis detected
-- theft. Never triggered automatically - see mysql_theft_action.sql.
CREATE TABLE IF NOT EXISTS sesamedb.tds_theft_action (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    session_id BIGINT NOT NULL,
    action_type VARCHAR(30) NOT NULL,
    status VARCHAR(20) NOT NULL DEFAULT 'pending',
    identity_type VARCHAR(20),
    identity_entry_id VARCHAR(64),
    amount DECIMAL(12,2),
    currency VARCHAR(10) DEFAULT 'MYR',
    line_items JSON,
    message_text TEXT,
    provider_reference VARCHAR(191),
    provider_response JSON,
    error_message TEXT,
    session_transaction_id BIGINT,
    triggered_by VARCHAR(191),
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    KEY idx_theft_action_session_id (session_id),
    CONSTRAINT fk_theft_action_session
        FOREIGN KEY (session_id) REFERENCES tds_session(id) ON DELETE CASCADE,
    CONSTRAINT chk_theft_action_type
        CHECK (action_type IN ('stripe_charge', 'whatsapp_message')),
    CONSTRAINT chk_theft_action_status
        CHECK (status IN ('pending', 'success', 'failed')),
    CONSTRAINT chk_theft_action_identity_type
        CHECK (identity_type IS NULL OR identity_type IN ('credit_card', 'phone'))
);

-- One row per confirmed payment, including instalments on the same TFT receipt.
CREATE TABLE IF NOT EXISTS sesamedb.tds_theft_payment_receipt (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    receipt_number VARCHAR(255) NOT NULL,
    session_id BIGINT NULL,
    theft_action_id BIGINT NULL,
    payment_method ENUM('stripe', 'bank_transfer') NOT NULL,
    payment_reference VARCHAR(191) COLLATE utf8mb4_bin NOT NULL COMMENT 'Stripe PaymentIntent ID or bank transfer reference',
    stripe_charge_id VARCHAR(191) COLLATE utf8mb4_bin NULL,
    receipt_url TEXT NULL COMMENT 'Stripe receipt link or private bank proof location',
    amount_sen INT NOT NULL,
    currency CHAR(3) NOT NULL DEFAULT 'MYR',
    paid_at_utc DATETIME(6) NOT NULL,
    recorded_by VARCHAR(191) NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    KEY idx_theft_payment_receipt (receipt_number),
    UNIQUE KEY uq_theft_payment_reference (payment_method, payment_reference),
    UNIQUE KEY uq_theft_payment_charge (stripe_charge_id),
    UNIQUE KEY uq_theft_payment_action (theft_action_id),
    KEY idx_theft_payment_session (session_id),
    CONSTRAINT fk_theft_payment_session FOREIGN KEY (session_id)
        REFERENCES sesamedb.tds_session(id) ON DELETE SET NULL,
    CONSTRAINT fk_theft_payment_action FOREIGN KEY (theft_action_id)
        REFERENCES sesamedb.tds_theft_action(id) ON DELETE SET NULL,
    CONSTRAINT chk_theft_payment_amount CHECK (amount_sen > 0),
    CONSTRAINT chk_theft_payment_reference CHECK (CHAR_LENGTH(TRIM(payment_reference)) > 0),
    CONSTRAINT chk_theft_payment_method CHECK (
        payment_method = 'stripe' OR (payment_method = 'bank_transfer' AND stripe_charge_id IS NULL)
    )
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

CREATE TABLE IF NOT EXISTS sesamedb.tds_filter_time_period (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    location_id BIGINT,
    period_code VARCHAR(30) NOT NULL,
    label VARCHAR(100) NOT NULL,
    start_time TIME NOT NULL,
    end_time TIME NOT NULL,
    selected TINYINT(1) NOT NULL DEFAULT 0,
    metadata JSON,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    UNIQUE KEY uq_filter_time_period_location_code (location_id, period_code),
    CONSTRAINT chk_filter_time_period_selected
        CHECK (selected IN (0, 1))
);

CREATE TABLE IF NOT EXISTS sesamedb.tds_filter_factor (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    location_id BIGINT,
    factor_code VARCHAR(80) NOT NULL,
    label VARCHAR(150) NOT NULL,
    enabled TINYINT(1) NOT NULL DEFAULT 1,
    weight DECIMAL(8, 4) NOT NULL DEFAULT 1.0000,
    config JSON,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    UNIQUE KEY uq_filter_factor_location_code (location_id, factor_code),
    CONSTRAINT chk_filter_factor_enabled
        CHECK (enabled IN (0, 1))
);

CREATE TABLE IF NOT EXISTS sesamedb.tds_filter_grouping_batch (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    location_id BIGINT NOT NULL,
    period_code VARCHAR(30) NOT NULL,
    window_start DATETIME NOT NULL,
    window_end DATETIME NOT NULL,
    script_run_id BIGINT,
    status VARCHAR(30) NOT NULL DEFAULT 'pending',
    manifest_url TEXT,
    manifest_object_key TEXT,
    result_payload JSON,
    issue_reason TEXT,
    started_at DATETIME,
    finished_at DATETIME,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    UNIQUE KEY uq_filter_grouping_batch_window (location_id, period_code, window_start, window_end),
    KEY idx_filter_grouping_batch_status (status),
    KEY idx_filter_grouping_batch_script_run_id (script_run_id),
    CONSTRAINT fk_filter_grouping_batch_script_run
        FOREIGN KEY (script_run_id) REFERENCES tds_script_run(id) ON DELETE SET NULL,
    CONSTRAINT chk_filter_grouping_batch_status
        CHECK (status IN ('pending', 'dispatching', 'running', 'success', 'failed', 'issue', 'missed', 'avoid'))
);

CREATE TABLE IF NOT EXISTS sesamedb.tds_filter_grouping_item (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    batch_id BIGINT NOT NULL,
    trigger_id BIGINT NOT NULL,
    video_asset_id BIGINT,
    group_key VARCHAR(100),
    role VARCHAR(30) NOT NULL DEFAULT 'unknown',
    status VARCHAR(30) NOT NULL DEFAULT 'pending',
    score DECIMAL(8, 4),
    frame_payload JSON,
    result_payload JSON,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    membership_key VARCHAR(100) GENERATED ALWAYS AS (COALESCE(group_key, '')) STORED,
    UNIQUE KEY uq_filter_grouping_item_membership (batch_id, trigger_id, role, membership_key),
    KEY idx_filter_grouping_item_trigger_id (trigger_id),
    KEY idx_filter_grouping_item_video_asset_id (video_asset_id),
    CONSTRAINT fk_filter_grouping_item_batch
        FOREIGN KEY (batch_id) REFERENCES tds_filter_grouping_batch(id) ON DELETE CASCADE,
    CONSTRAINT fk_filter_grouping_item_trigger
        FOREIGN KEY (trigger_id) REFERENCES tds_trigger_event(id) ON DELETE CASCADE,
    CONSTRAINT fk_filter_grouping_item_video_asset
        FOREIGN KEY (video_asset_id) REFERENCES tds_video_asset(id) ON DELETE SET NULL,
    CONSTRAINT chk_filter_grouping_item_role
        CHECK (role IN ('entry', 'exit', 'unknown')),
    CONSTRAINT chk_filter_grouping_item_status
        CHECK (status IN ('pending', 'grouped', 'unknown', 'issue'))
);

CREATE TABLE IF NOT EXISTS sesamedb.tds_filter_confidence_result (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    batch_id BIGINT NOT NULL,
    group_key VARCHAR(100) NOT NULL,
    location_id BIGINT NOT NULL,
    score DECIMAL(8, 4) NOT NULL DEFAULT 0,
    need_deep_analysis TINYINT(1) NOT NULL DEFAULT 0,
    reason TEXT,
    factor_payload JSON,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    UNIQUE KEY uq_filter_confidence_batch_group (batch_id, group_key),
    KEY idx_filter_confidence_need_deep_analysis (need_deep_analysis),
    CONSTRAINT fk_filter_confidence_batch
        FOREIGN KEY (batch_id) REFERENCES tds_filter_grouping_batch(id) ON DELETE CASCADE,
    CONSTRAINT chk_filter_confidence_need_deep_analysis
        CHECK (need_deep_analysis IN (0, 1))
);

CREATE TABLE IF NOT EXISTS sesamedb.tds_kiosk_video_result (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    session_id BIGINT NOT NULL,
    session_video_asset_id BIGINT NOT NULL,
    script_run_id BIGINT,
    sequence_no INT NOT NULL,
    items_added_in_clip INT NOT NULL DEFAULT 0,
    cumulative_items_after_clip INT NOT NULL DEFAULT 0,
    analysis_status VARCHAR(30) NOT NULL DEFAULT 'pending',
    result_payload JSON,
    issue_reason TEXT,
    started_at DATETIME,
    finished_at DATETIME,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    UNIQUE KEY uq_kiosk_video_result_session_video_asset_id (session_video_asset_id),
    UNIQUE KEY uq_kiosk_video_result_session_sequence (session_id, sequence_no),
    KEY idx_kiosk_video_result_session_id (session_id),
    KEY idx_kiosk_video_result_session_video_asset_id (session_video_asset_id),
    KEY idx_kiosk_video_result_script_run_id (script_run_id),
    CONSTRAINT fk_kiosk_video_result_session
        FOREIGN KEY (session_id) REFERENCES tds_session(id) ON DELETE CASCADE,
    CONSTRAINT fk_kiosk_video_result_session_video_asset
        FOREIGN KEY (session_video_asset_id) REFERENCES tds_session_video_asset(id) ON DELETE CASCADE,
    CONSTRAINT fk_kiosk_video_result_script_run
        FOREIGN KEY (script_run_id) REFERENCES tds_script_run(id) ON DELETE SET NULL,
    CONSTRAINT chk_kiosk_video_result_status
        CHECK (analysis_status IN ('pending', 'running', 'done', 'issue'))
);
