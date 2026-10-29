from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional
import joblib
import pandas as pd
import numpy as np
import os
import io

app = FastAPI(title="Denial Prediction API")

model_dir = os.path.join(os.path.dirname(__file__), 'saved_model')
rf = joblib.load(os.path.join(model_dir, 'random_forest.joblib'))
imputer = joblib.load(os.path.join(model_dir, 'imputer.joblib'))
encoder = joblib.load(os.path.join(model_dir, 'encoder.joblib'))
le = joblib.load(os.path.join(model_dir, 'label_encoder.joblib'))
specialty_lookup = joblib.load(os.path.join(model_dir, 'specialty_lookup.joblib'))
facility_lookup = joblib.load(os.path.join(model_dir, 'facility_lookup.joblib'))
insurance_lookup = joblib.load(os.path.join(model_dir, 'insurance_lookup.joblib'))
month_map = joblib.load(os.path.join(model_dir, 'month_map.joblib'))
imp_features = joblib.load(os.path.join(model_dir, 'imp_features.joblib'))
enc_features = joblib.load(os.path.join(model_dir, 'enc_features.joblib'))


class ClaimInput(BaseModel):
    BILLING_SOURCE: str
    PATIENT_AGE: Optional[float] = None
    PATIENT_GENDER: Optional[str] = None
    DOS_MONTH: str
    DOS_YEAR: int
    CPT: str
    CPT_BASE_CODE_ONLY: str
    MODIFIER_1: Optional[str] = None
    MODIFIER_2: Optional[str] = None
    UNITS: float
    SUPERVISING_PROVIDER: Optional[str] = None
    RENDERING_PROVIDER: Optional[str] = None
    SPECIALTY: Optional[str] = None
    SPECIALTY_GROUP: Optional[str] = None
    PROVIDER_GROUP: str
    PROVIDER_SUBGROUP: Optional[str] = None
    DX1: Optional[str] = None
    DX2: Optional[str] = None
    DX3: Optional[str] = None
    DX4: Optional[str] = None
    CHARGES: float
    PLACE_OF_SERVICE: int
    FACILITY_NAME: str
    FACILITY_TYPE: Optional[str] = None
    SNF_Y_N: Optional[str] = None
    FACILITY_COUNTY: Optional[str] = None
    REFERRING_PROVIDER_NAME: Optional[str] = None
    PRIMARY_INSURANCE_NAME: str
    PRIMARY_INSURANCE_IPA: Optional[str] = None
    PRI_PAYER_SUBGROUPING: str


FEATURE_COLS = ['BILLING_SOURCE', 'PATIENT_AGE', 'PATIENT_GENDER',
    'DOS_MONTH', 'DOS_YEAR', 'CPT', 'CPT_BASE_CODE_ONLY', 'MODIFIER_1', 'MODIFIER_2',
    'UNITS', 'SUPERVISING_PROVIDER', 'RENDERING_PROVIDER',
    'SPECIALTY', 'SPECIALTY_GROUP', 'PROVIDER_GROUP',
    'PROVIDER_SUBGROUP', 'DX1', 'DX2', 'DX3', 'DX4', 'CHARGES', 'PLACE_OF_SERVICE',
    'FACILITY_NAME', 'FACILITY_TYPE', 'SNF_Y_N', 'FACILITY_COUNTY',
    'REFERRING_PROVIDER_NAME', 'PRIMARY_INSURANCE_NAME',
    'PRIMARY_INSURANCE_IPA', 'PRI_PAYER_SUBGROUPING']


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    row = df.copy()

    row['MODIFIER_1'] = row['MODIFIER_1'].fillna('No_Modifier')
    row['MODIFIER_2'] = row['MODIFIER_2'].fillna('No_Modifier')
    row['DX1'] = row['DX1'].fillna('NO_PRIMARY_DX')
    row['DX2'] = row['DX2'].fillna('NO_SECONDARY_DX')
    row['DX3'] = row['DX3'].fillna('NO_SECONDARY_DX')
    row['DX4'] = row['DX4'].fillna('NO_SECONDARY_DX')

    row['SPECIALTY'] = row['SPECIALTY'].fillna(
        row['RENDERING_PROVIDER'].map(specialty_lookup['SPECIALTY'])
    )
    row['SPECIALTY_GROUP'] = row['SPECIALTY_GROUP'].fillna(
        row['RENDERING_PROVIDER'].map(specialty_lookup['SPECIALTY_GROUP'])
    )

    ecm_mask = row['PROVIDER_GROUP'] == 'CMG-ECM'
    row.loc[row['SPECIALTY'].isna() & ecm_mask, 'SPECIALTY'] = 'ECM'
    row.loc[row['SPECIALTY_GROUP'].isna() & ecm_mask, 'SPECIALTY_GROUP'] = 'ECM'
    row.loc[row['PROVIDER_SUBGROUP'].isna() & ecm_mask, 'PROVIDER_SUBGROUP'] = 'ECM'
    row.loc[row['PROVIDER_SUBGROUP'].isna() & (row['PROVIDER_GROUP'] == 'CMG'), 'PROVIDER_SUBGROUP'] = 'CMG'

    row['FACILITY_TYPE'] = row['FACILITY_TYPE'].fillna(
        row['FACILITY_NAME'].map(facility_lookup)
    )
    row['PRIMARY_INSURANCE_IPA'] = row['PRIMARY_INSURANCE_IPA'].fillna(
        row['PRIMARY_INSURANCE_NAME'].map(insurance_lookup)
    )

    for col in ['REFERRING_PROVIDER_NAME', 'SUPERVISING_PROVIDER',
                'RENDERING_PROVIDER', 'PROVIDER_SUBGROUP',
                'SPECIALTY', 'SPECIALTY_GROUP', 'PRIMARY_INSURANCE_IPA']:
        row[col] = row[col].fillna('NA')

    self_pay = row.loc[row['PRIMARY_INSURANCE_NAME'] == 'Self Pay'].index
    row.loc[self_pay, 'PRIMARY_INSURANCE_IPA'] = 'Self Pay'

    if row['DOS_MONTH'].dtype == 'object':
        row['DOS_MONTH'] = row['DOS_MONTH'].str.upper().map(month_map)

    row = pd.DataFrame(imputer.transform(row), columns=imp_features, index=row.index)
    row = pd.DataFrame(encoder.transform(row), columns=enc_features, index=row.index)

    return row


@app.post("/predict")
def predict(claim: ClaimInput):
    X = preprocess(pd.DataFrame([claim.model_dump()]))
    prediction_code = rf.predict(X)[0]
    prediction_label = le.inverse_transform([prediction_code])[0]

    probabilities = rf.predict_proba(X)[0]
    confidence = float(np.max(probabilities))

    top_3_idx = np.argsort(probabilities)[::-1][:3]
    top_3 = [
        {"reason": le.inverse_transform([idx])[0], "probability": round(float(probabilities[idx]), 4)}
        for idx in top_3_idx
    ]

    return {
        "prediction": prediction_label,
        "confidence": round(confidence, 4),
        "top_3_predictions": top_3
    }


@app.post("/predict-batch")
async def predict_batch(file: UploadFile = File(...)):
    contents = await file.read()
    filename = file.filename.lower()

    if filename.endswith('.xlsx') or filename.endswith('.xls'):
        raw = pd.read_excel(io.BytesIO(contents))
    elif filename.endswith('.csv'):
        raw = pd.read_csv(io.BytesIO(contents), low_memory=False)
    else:
        return {"error": "Upload an Excel (.xlsx/.xls) or CSV file"}

    raw = raw[raw['CLAIM_ID'] != 'unbilled'] if 'CLAIM_ID' in raw.columns else raw
    df = raw[FEATURE_COLS].copy()

    X = preprocess(df)
    predictions = rf.predict(X)
    probabilities = rf.predict_proba(X)

    raw['PREDICTED_DENIAL'] = le.inverse_transform(predictions)
    raw['CONFIDENCE'] = np.max(probabilities, axis=1).round(4)

    output = io.BytesIO()
    raw.to_excel(output, index=False)
    output.seek(0)

    return StreamingResponse(
        output,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": "attachment; filename=predictions.xlsx"}
    )


@app.get("/health")
def health():
    return {"status": "ok", "model": "RandomForest", "classes": list(le.classes_)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8009)
