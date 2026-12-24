-- input_data_rebill_history.sql (2026-12-18, DRAFT for review): claim history of denied charge lines
--   -> data/rebill_history.csv   (python extract_data.py rebill)
-- One row per (denied charge line, claim it was sent on) = one VERSION of the line as sent to the payer, with the
-- payer answers that came back before the next version. Comparing version n with n+1 shows what was changed when the
-- line was rebilled, and whether the new version got paid.
-- Scope: charges posted 2025-2026 with a denial in GOLD.CLAIMS.CLAIMS__DENIALS (~490k lines, ~545k versions).
-- GOLD charge IDs are upper case, RAW.NEXTGEN lower case -> matched on LOWER(). CLAIM_DETAIL.CHARGE_ID is empty, so
-- the line on a claim is found via CLAIM_CHARGES (CLAIM_ID + CHARGE_PAYER_LINK_ID).
-- Privacy: no patient name / DOB / member ID columns; auth and referral numbers are hashed (only "changed or not" is
-- needed). Provider IDs are internal keys.
WITH denied AS (
    SELECT DISTINCT d.CHARGE_ID, LOWER(d.CHARGE_ID) AS CHARGE_KEY
    FROM GOLD.CLAIMS.CLAIMS__DENIALS d
    JOIN GOLD.CLAIMS.CLAIMS__CHARGES c ON c.CHARGE_ID = d.CHARGE_ID
    WHERE c.CHARGE_YEAR IN ('2025', '2026')
),
versions AS (                   -- the line as sent on each claim
    SELECT dn.CHARGE_ID, cc.CLAIM_ID,
           cl.CREATE_TIMESTAMP              AS CLAIM_CREATED,
           NULLIF(TRIM(cl.RESUBMISSION_CODE), '') AS RESUBMISSION_CODE,     -- 7 = corrected claim, 8 = void
           cl.STATUS                        AS CLAIM_STATUS,
           cl.PAYER_ID                      AS CLAIM_PAYER_ID,
           cl.CLAIM_PAYER_NAME,
           cl.DIAGNOSIS_CODE_ID_1, cl.DIAGNOSIS_CODE_ID_2, cl.DIAGNOSIS_CODE_ID_3, cl.DIAGNOSIS_CODE_ID_4,
           cl.DIAGNOSIS_CODE_ID_5, cl.DIAGNOSIS_CODE_ID_6, cl.DIAGNOSIS_CODE_ID_7, cl.DIAGNOSIS_CODE_ID_8,
           cl.DIAGNOSIS_CODE_ID_9, cl.DIAGNOSIS_CODE_ID_10, cl.DIAGNOSIS_CODE_ID_11, cl.DIAGNOSIS_CODE_ID_12,
           cd.HCPCS_PROCEDURE_CODE,
           cd.HCPCS_MODIFIER_1, cd.HCPCS_MODIFIER_2, cd.HCPCS_MODIFIER_3, cd.HCPCS_CODE_MODIFIER_4 AS HCPCS_MODIFIER_4,
           cd.UNITS_OF_SERVICE, cd.PLACE_OF_SERVICE,
           cd.DIAG_CODE_POINTER_1, cd.DIAG_CODE_POINTER_2, cd.DIAG_CODE_POINTER_3, cd.DIAG_CODE_POINTER_4,
           cd.RENDERING_PROVIDER_ID, cd.REFERRING_PROVIDER_ID,
           MD5(NULLIF(TRIM(cd.COB1_AUTH_CODE), ''))  AS AUTH_LINE_HASH,
           MD5(NULLIF(TRIM(cp.PRIOR_AUTH_NBR), ''))  AS AUTH_CLAIM_HASH,
           MD5(NULLIF(TRIM(cp.REFERRAL_NBR), ''))    AS REFERRAL_HASH
    FROM RAW.NEXTGEN.CLAIM_CHARGES cc
    JOIN denied dn          ON dn.CHARGE_KEY = LOWER(cc.CHARGE_ID)
    JOIN RAW.NEXTGEN.CLAIMS cl ON cl.CLAIM_ID = cc.CLAIM_ID AND cl.IS_DELETED = 'N'
    LEFT JOIN RAW.NEXTGEN.CLAIM_DETAIL cd ON cd.CLAIM_ID = cc.CLAIM_ID
                                          AND cd.CHARGE_PAYER_LINK_ID = cc.CHARGE_PAYER_LINK_ID
                                          AND cd.IS_DELETED = 'N'
    LEFT JOIN RAW.NEXTGEN.CLAIM_PAYERS cp ON cp.CLAIM_ID = cl.CLAIM_ID
                                          AND cp.PERSON_PAYER_ID = cl.PERSON_PAYER_ID      -- the payer billed
                                          AND cp.IS_DELETED = 'N'
    WHERE cc.IS_DELETED = 'N'
    QUALIFY ROW_NUMBER() OVER (PARTITION BY dn.CHARGE_ID, cc.CLAIM_ID
                               ORDER BY cd.MODIFY_TIMESTAMP DESC NULLS LAST, cp.MODIFY_TIMESTAMP DESC NULLS LAST) = 1
),
seq AS (                        -- version order per line, and when the next version was created
    SELECT v.*,
           ROW_NUMBER() OVER (PARTITION BY CHARGE_ID ORDER BY CLAIM_CREATED, CLAIM_ID) AS VERSION_NBR,
           COUNT(*)     OVER (PARTITION BY CHARGE_ID)                                 AS N_VERSIONS,
           LEAD(CLAIM_CREATED) OVER (PARTITION BY CHARGE_ID ORDER BY CLAIM_CREATED, CLAIM_ID) AS NEXT_CLAIM_CREATED
    FROM versions v
),
answers AS (                    -- payer transactions on the line (patient payments excluded: no payer)
    SELECT dn.CHARGE_ID, td.TRANS_ID, t.TRAN_DATE, td.PAID_AMT, td.ADJ_AMT
    FROM RAW.NEXTGEN.TRANS_DETAIL td
    JOIN denied dn ON dn.CHARGE_KEY = LOWER(td.CHARGE_ID)
    JOIN RAW.NEXTGEN.TRANSACTIONS t ON t.TRANS_ID = td.TRANS_ID AND COALESCE(t.IS_DELETED, 'N') = 'N'
    WHERE COALESCE(td.IS_DELETED, 'N') = 'N'
      AND t.PAYER_ID IS NOT NULL
),
carc AS (                       -- denial / adjustment reason codes per transaction (e.g. CO-97)
    SELECT dn.CHARGE_ID, a.TRANS_ID, LISTAGG(DISTINCT a.GROUP_CODE || '-' || a.REASON_CODE, ',') AS CARC
    FROM RAW.NEXTGEN.CLAIM_TRANS_ADJUSTMENTS a
    JOIN denied dn ON dn.CHARGE_KEY = LOWER(a.CHARGE_ID)
    WHERE COALESCE(a.IS_DELETED, 'N') = 'N'
    GROUP BY 1, 2
)
SELECT s.*,
       COUNT(an.TRANS_ID)                                 AS N_ANSWERS,
       SUM(an.PAID_AMT)                                   AS PAYER_PAID_AMT,    -- negative = paid
       SUM(an.ADJ_AMT)                                    AS PAYER_ADJ_AMT,
       MIN(an.TRAN_DATE)                                  AS FIRST_ANSWER_DATE,
       MIN(IFF(an.PAID_AMT < 0, an.TRAN_DATE, NULL))      AS FIRST_PAID_DATE,   -- payments are stored as negative (credits)
       LISTAGG(DISTINCT c.CARC, ',')                      AS CARC_CODES
FROM seq s
LEFT JOIN answers an ON an.CHARGE_ID = s.CHARGE_ID
                    AND an.TRAN_DATE >= DATE_TRUNC('day', s.CLAIM_CREATED)              -- answers to THIS version:
                    AND (s.NEXT_CLAIM_CREATED IS NULL                                   -- after it was created and
                         OR an.TRAN_DATE < DATE_TRUNC('day', s.NEXT_CLAIM_CREATED))     -- before the next version
LEFT JOIN carc c ON c.CHARGE_ID = an.CHARGE_ID AND c.TRANS_ID = an.TRANS_ID
GROUP BY ALL
