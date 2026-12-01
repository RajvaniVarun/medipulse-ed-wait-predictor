from datetime import datetime
from pathlib import Path
from typing import Optional
import joblib
import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "triage_level",
    "patient_age",
    "wait_time_triage_min",
    "arrival_hour",
    "arrival_month",
]

CATEGORICAL_FEATURES = [
    "chief_complaint",
    "department",
    "patient_gender",
    "insurance_type",
    "arrival_dayofweek",
    "age_group",
]


def derive_age_group(age: int) -> str:
    if age < 18:
        return "0-17"
    if age < 35:
        return "18-34"
    if age < 50:
        return "35-49"
    if age < 65:
        return "50-64"
    return "65+"


class WaitTimeModelService:
    def __init__(self, pipeline_path: Optional[Path] = None) -> None:
        project_root = Path(__file__).resolve().parent.parent
        self.pipeline_path = pipeline_path or (project_root / "ml" / "wait_time_pipeline.joblib")
        self.pipeline = None
        self.load_error: Optional[str] = None
        self.load()

    def load(self) -> None:
        if not self.pipeline_path.exists():
            self.load_error = f"Pipeline not found at {self.pipeline_path}. Run ml/train_wait_model.py first."
            self.pipeline = None
            return
        try:
            self.pipeline = joblib.load(self.pipeline_path)
            self.load_error = None
        except Exception as exc:
            self.load_error = f"Failed to load pipeline: {exc}"
            self.pipeline = None

    @property
    def is_ready(self) -> bool:
        return self.pipeline is not None

    def predict_wait_minutes(
        self,
        *,
        triage_level: int,
        patient_age: int,
        chief_complaint: str,
        department: str,
        patient_gender: str,
        insurance_type: str,
        wait_time_triage_min: float,
        arrival_hour: Optional[int] = None,
        arrival_dayofweek: Optional[str] = None,
        arrival_month: Optional[int] = None,
        age_group: Optional[str] = None,
    ) -> float:
        if self.pipeline is None:
            raise RuntimeError(self.load_error or "Model pipeline is not loaded.")

        now = datetime.now()
        hour = now.hour if arrival_hour is None else int(arrival_hour)
        month = now.month if arrival_month is None else int(arrival_month)
        dayofweek = now.strftime("%A") if not arrival_dayofweek else arrival_dayofweek
        resolved_age_group = age_group or derive_age_group(int(patient_age))

        row = {
            "triage_level": int(triage_level),
            "patient_age": int(patient_age),
            "wait_time_triage_min": float(wait_time_triage_min),
            "arrival_hour": hour,
            "arrival_month": month,
            "chief_complaint": chief_complaint.strip(),
            "department": department.strip(),
            "patient_gender": patient_gender.strip(),
            "insurance_type": insurance_type.strip(),
            "arrival_dayofweek": dayofweek.strip(),
            "age_group": resolved_age_group.strip(),
        }

        df = pd.DataFrame([row], columns=NUMERIC_FEATURES + CATEGORICAL_FEATURES)
        pred = float(self.pipeline.predict(df)[0])
        return round(max(0.0, pred), 1)
    
