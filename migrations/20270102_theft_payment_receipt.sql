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

-- Upgrade the original one-payment-per-receipt table without deleting its records.
SET @receipt_index_sql = IF(EXISTS (
    SELECT 1 FROM information_schema.statistics
    WHERE table_schema = 'sesamedb' AND table_name = 'tds_theft_payment_receipt'
      AND index_name = 'uq_theft_payment_receipt' AND non_unique = 0
), 'ALTER TABLE sesamedb.tds_theft_payment_receipt DROP INDEX uq_theft_payment_receipt, ADD INDEX idx_theft_payment_receipt (receipt_number)', 'SELECT 1');
PREPARE receipt_index_upgrade FROM @receipt_index_sql;
EXECUTE receipt_index_upgrade;
DEALLOCATE PREPARE receipt_index_upgrade;

-- Run as an administrator. This does not grant DELETE or schema privileges.
GRANT SELECT, INSERT, UPDATE ON sesamedb.tds_theft_payment_receipt
    TO 'tds_user'@'159.223.86.96';

SHOW GRANTS FOR 'tds_user'@'159.223.86.96';
