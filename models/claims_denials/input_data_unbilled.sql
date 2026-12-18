-- input_data_unbilled.sql: daily WORK-QUEUE extract (decision 2026-12-11) -> data/charges_unbilled.csv
-- Charges posted from Dec 2026 onwards that are NOT BILLED YET, > $0. The model scores a line at posting, before billing;
-- once a line is billed it leaves the queue (each day's scores are kept in artifacts/<tag>/history/ for the outcome check).
WITH charges AS (
    SELECT
        -- keys (grouping / duplicate checks only, not features)
        CHARGE_ID, CLAIM_ID, ENCOUNTER_NUMBER, PERSON_NUMBER,
        -- dates
        DATE_OF_SERVICE, CHARGE_PROCESS_DATE, CREATED_DATE, FIRST_BILLED_DATE,
        -- features known before submission
        BILLING_SOURCE, LOCATION_TAX_ID, PHYSICIAN_TAX_ID, PATIENT_AGE, PATIENT_GENDER,
        CPT, CPT_BASE_CODE_ONLY, MODIFIER_1, MODIFIER_2, MODIFIER_3, MODIFIER_4, MODIFIER_GROUP, UNITS,
        SUPERVISING_PROVIDER, SP_SPECIALTY, RENDERING_PROVIDER, SPECIALTY, RP_SPECIALTY,
        SPECIALTY_GROUP, PROVIDER_GROUP, PROVIDER_SUBGROUP,
        DX1, DX2, DX3, DX4, DX5, DX6, DX7, DX8, DX9, DX10, DX11, DX12,
        CHARGES, PLACE_OF_SERVICE, FACILITY_NAME, FACILITY_TYPE, SNF_Y_N, FACILITY_COUNTY,
        RVU_RATE, RVU_RATE_BILLING, TOTAL_WRVU, MEV_VALUE, MCARE_FEE, MCAL_FEE,
        FEE_SCHEDULE_CLASSIFICATION, MCAL_PROF_COMP,
        REFERRING_PROVIDER_NAME, ENCOUNTER_REFERRING_PROVIDER,
        PRIMARY_INSURANCE_NAME, PRIMARY_INSURANCE_IPA, PRI_PAYER_SUBGROUPING,
        SECONDARY_INSURANCE_NAME, SECONDARY_INSURANCE_IPA, SEC_PAYER_SUBGROUPING,
        CAP_FFS, TFL_DAYS,
        -- filter only (never features)
        STATUS AS FLT_STATUS, CHARGE_STATUS AS FLT_CHARGE_STATUS
    FROM GOLD.CLAIMS.CLAIMS__CHARGES
    WHERE (CHARGE_YEAR = '2026' AND CHARGE_MONTH = 'Dec') OR CHARGE_YEAR >= '2027'   -- posted Dec 2026 onwards
    QUALIFY ROW_NUMBER() OVER (PARTITION BY CHARGE_ID ORDER BY CHARGE_PROCESS_DATE) = 1
),
placeholder AS (                -- the CHARGE_ID that holds all unapplied (no-insurance) transactions
    SELECT DISTINCT CHARGE_ID
    FROM GOLD.CLAIMS.CLAIMS__PAYMENTS
    WHERE INSURANCE_NAME IS NULL AND CHARGE_ID IS NOT NULL
),
voided AS (                     -- charges voided in the system
    SELECT DISTINCT CHARGE_ID
    FROM GOLD.CLAIMS.CLAIMS__PAYMENTS
    WHERE ADJUSTMENT_REASON = 'ZVoid Charge' AND CHARGE_ID IS NOT NULL
),
first_denial AS (               -- the initial denial of each charge
    SELECT CHARGE_ID,
           DENIAL_CATEGORY      AS LBL_DENIAL_CATEGORY,
           DENIAL_REASON        AS LBL_DENIAL_REASON,
           FIRST_DENIAL_MESSAGE AS LBL_FIRST_DENIAL_MESSAGE,
           FIRST_DENIAL_DATE    AS LBL_FIRST_DENIAL_DATE
    FROM GOLD.CLAIMS.CLAIMS__DENIALS
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY CHARGE_ID
        ORDER BY IFF(DENIAL_TYPE = 'Fresh_Denial', 0, 1), FIRST_DENIAL_DATE, DENIAL_DATE) = 1
),
responses AS (                  -- insurance responded (label check only)
    SELECT CHARGE_ID,
           COUNT(*)                  AS LBL_N_TRANSACTIONS,
           SUM(PAYMENTS)             AS LBL_TOTAL_PAID,
           MIN(PAYMENT_PROCESS_DATE) AS LBL_FIRST_RESPONSE_DATE,
           MIN(IFF(PAYMENTS > 0 AND UPPER(STATUS) <> 'PATIENT',             -- first real INSURANCE payment (> $0):
                   PAYMENT_PROCESS_DATE, NULL)) AS LBL_FIRST_PAID_DATE        -- primary / secondary / ..., never patient
    FROM GOLD.CLAIMS.CLAIMS__PAYMENTS
    WHERE TRANSACTION_TYPE IN ('PAYMENT', 'ADJUSTMENT')
      AND INSURANCE_NAME IS NOT NULL
      AND ADJUSTMENT_REASON IS DISTINCT FROM 'ZVoid Charge'
    GROUP BY CHARGE_ID
)
SELECT c.*,
       d.LBL_DENIAL_CATEGORY, d.LBL_DENIAL_REASON, d.LBL_FIRST_DENIAL_MESSAGE, d.LBL_FIRST_DENIAL_DATE,
       r.LBL_N_TRANSACTIONS, r.LBL_TOTAL_PAID, r.LBL_FIRST_RESPONSE_DATE, r.LBL_FIRST_PAID_DATE,
       IFF(d.CHARGE_ID IS NOT NULL, 1, 0) AS LBL_HAS_DENIAL
FROM charges c
LEFT JOIN first_denial d ON d.CHARGE_ID = c.CHARGE_ID
LEFT JOIN responses    r ON r.CHARGE_ID = c.CHARGE_ID
LEFT JOIN voided       v ON v.CHARGE_ID = c.CHARGE_ID
LEFT JOIN placeholder  x ON x.CHARGE_ID = c.CHARGE_ID
WHERE v.CHARGE_ID IS NULL                               -- not void
  AND c.FIRST_BILLED_DATE IS NULL                       -- not billed yet: the work queue
  AND x.CHARGE_ID IS NULL                               -- not the placeholder
  -- no 'outcome known' filter: new lines are scored before any payer response; labels kept to check later
  AND c.CHARGES > 0;      -- $0 lines (quality-reporting codes, never paid) are out of scope. Step 1 filter, moved into
                          -- the SQL 2026-12-10; applied after the duplicate removal so the result matches the Python filter