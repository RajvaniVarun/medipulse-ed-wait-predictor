from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional
from uuid import uuid4
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.db import (
    get_analytics,
    get_bays,
    get_kpis,
    init_db,
    insert_patient_visit,
    list_queue,
    update_patient_status,
)
from app.model_service import WaitTimeModelService, derive_age_group

model_service = WaitTimeModelService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_service.load()
    init_db()
    yield


app = FastAPI(title="MediPulse ED Queue & Wait-Time Predictor", lifespan=lifespan)

static_dir = Path(__file__).resolve().parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


class PatientIntakeRequest(BaseModel):
    patient_code: Optional[str] = Field(default=None, max_length=32)
    triage_level: int = Field(..., ge=1, le=5)
    patient_age: int = Field(..., ge=0, le=120)
    age_group: Optional[str] = Field(default=None, max_length=16)
    patient_gender: str = Field(..., min_length=1, max_length=32)
    insurance_type: str = Field(..., min_length=1, max_length=32)
    chief_complaint: str = Field(..., min_length=1, max_length=120)
    department: str = Field(..., min_length=1, max_length=80)
    wait_time_triage_min: float = Field(default=5.0, ge=0.0, le=600.0)
    arrival_hour: Optional[int] = Field(default=None, ge=0, le=23)
    arrival_dayofweek: Optional[str] = Field(default=None, max_length=16)
    arrival_month: Optional[int] = Field(default=None, ge=1, le=12)


class StatusUpdateRequest(BaseModel):
    queue_status: str = Field(..., pattern="^(WAITING|IN_TREATMENT|DISCHARGED)$")
    bay_number: Optional[str] = Field(default=None, max_length=20)


@app.get("/")
def serve_frontend():
    index_file = static_dir / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "MediPulse ED API is running. Add app/static/index.html for the UI."}


@app.get("/api/health")
def health_check():
    db_ok = False
    db_error = None
    try:
        _ = get_kpis()
        db_ok = True
    except Exception as exc:
        db_error = str(exc)

    return {
        "status": "ok" if (model_service.is_ready and db_ok) else "degraded",
        "model_ready": model_service.is_ready,
        "model_error": model_service.load_error,
        "database_ready": db_ok,
        "database_error": db_error,
    }


@app.get("/api/kpis")
def api_kpis():
    try:
        return get_kpis()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Database error: {exc}")


@app.post("/api/patients/predict-and-enqueue")
def predict_and_enqueue(payload: PatientIntakeRequest):
    if not model_service.is_ready:
        model_service.load()
    if not model_service.is_ready:
        raise HTTPException(status_code=503, detail=model_service.load_error or "Model unavailable")

    now = datetime.now()
    hour = now.hour if payload.arrival_hour is None else payload.arrival_hour
    month = now.month if payload.arrival_month is None else payload.arrival_month
    dayofweek = payload.arrival_dayofweek or now.strftime("%A")
    age_group = payload.age_group or derive_age_group(payload.patient_age)
    patient_code = (payload.patient_code or "").strip() or f"PT-{uuid4().hex[:6].upper()}"

    predicted_wait = model_service.predict_wait_minutes(
        triage_level=payload.triage_level,
        patient_age=payload.patient_age,
        chief_complaint=payload.chief_complaint,
        department=payload.department,
        patient_gender=payload.patient_gender,
        insurance_type=payload.insurance_type,
        wait_time_triage_min=payload.wait_time_triage_min,
        arrival_hour=hour,
        arrival_dayofweek=dayofweek,
        arrival_month=month,
        age_group=age_group,
    )

    record = {
        "patient_code": patient_code,
        "triage_level": payload.triage_level,
        "patient_age": payload.patient_age,
        "age_group": age_group,
        "patient_gender": payload.patient_gender.strip(),
        "insurance_type": payload.insurance_type.strip(),
        "chief_complaint": payload.chief_complaint.strip(),
        "department": payload.department.strip(),
        "arrival_hour": hour,
        "arrival_dayofweek": dayofweek.strip(),
        "arrival_month": month,
        "wait_time_triage_min": float(payload.wait_time_triage_min),
        "predicted_wait_min": float(predicted_wait),
    }

    try:
        created = insert_patient_visit(record)
        kpis = get_kpis()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save patient to PostgreSQL: {exc}")

    return {
        "patient": created,
        "predicted_wait_min": predicted_wait,
        "kpis": kpis,
    }


@app.get("/api/queue")
def api_queue(status: Optional[str] = Query(default=None)):
    try:
        return {"items": list_queue(status_filter=status)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load queue: {exc}")


@app.patch("/api/queue/{patient_id}/status")
def api_update_status(patient_id: int, body: StatusUpdateRequest):
    try:
        updated = update_patient_status(
            patient_id=patient_id,
            new_status=body.queue_status,
            bay_number=body.bay_number,
        )
        if not updated:
            raise HTTPException(status_code=404, detail="Patient not found")
        kpis = get_kpis()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to update status: {exc}")

    return {"patient": updated, "kpis": kpis}


@app.get("/api/bays")
def api_bays():
    try:
        return get_bays()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load ER bays: {exc}")


@app.get("/api/analytics")
def api_analytics():
    try:
        return get_analytics()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load analytics: {exc}")
