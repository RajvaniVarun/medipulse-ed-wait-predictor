from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET_COL = "wait_time_doctor_min"

# Features available at intake / triage (excludes post-visit outcomes & target leakage)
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


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "ed_patient_data.csv"
    output_path = project_root / "ml" / "wait_time_pipeline.joblib"

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}. Copy ed_patient_data.csv into data/ first.")

    df = pd.read_csv(data_path).drop_duplicates().copy()

    # Ensure age_group is populated consistently if missing in any row
    if "age_group" not in df.columns or df["age_group"].isna().any():
        df["age_group"] = df["patient_age"].fillna(35).astype(int).apply(derive_age_group)

    df = df.dropna(subset=[TARGET_COL]).copy()

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols].copy()
    y = df[TARGET_COL].astype(float).clip(lower=0.0).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    candidates = {
        "Ridge": GridSearchCV(
            estimator=Pipeline([("preprocessor", preprocessor), ("model", Ridge())]),
            param_grid={"model__alpha": [0.1, 1.0, 10.0, 50.0, 100.0]},
            cv=5,
            scoring="r2",
            n_jobs=-1,
        ),
        "RandomForest": RandomizedSearchCV(
            estimator=Pipeline(
                [
                    ("preprocessor", preprocessor),
                    ("model", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)),
                ]
            ),
            param_distributions={
                "model__n_estimators": [150, 250],
                "model__max_depth": [10, 15, 20, None],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": ["sqrt", 0.7, 1.0],
            },
            n_iter=8,
            cv=3,
            scoring="r2",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "HistGradientBoosting": RandomizedSearchCV(
            estimator=Pipeline(
                [
                    ("preprocessor", preprocessor),
                    ("model", HistGradientBoostingRegressor(random_state=RANDOM_STATE)),
                ]
            ),
            param_distributions={
                "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
                "model__max_iter": [150, 250, 350],
                "model__max_depth": [4, 6, 8, None],
                "model__min_samples_leaf": [10, 20, 35],
                "model__l2_regularization": [0.0, 0.1, 1.0],
            },
            n_iter=8,
            cv=3,
            scoring="r2",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    best_name = None
    best_pipe = None
    best_test_r2 = float("-inf")

    print(f"Training on {len(X_train)} rows, evaluating on {len(X_test)} rows...")
    for name, search in candidates.items():
        search.fit(X_train, y_train)
        pipe = search.best_estimator_
        preds = np.clip(pipe.predict(X_test), 0.0, None)
        test_r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        print(f"{name:20s} | CV R2: {search.best_score_:.4f} | Test R2: {test_r2:.4f} | MAE: {mae:.2f} min | RMSE: {rmse:.2f} min")

        if test_r2 > best_test_r2:
            best_test_r2 = test_r2
            best_name = name
            best_pipe = pipe

    joblib.dump(best_pipe, output_path)
    print(f"\nSaved best model ({best_name}, Test R2={best_test_r2:.4f}) to {output_path}")

    # Quick single-row sanity check
    sample = X_test.iloc[[0]]
    sample_pred = float(np.clip(best_pipe.predict(sample)[0], 0.0, None))
    print(f"Sample prediction: {sample_pred:.1f} min (actual: {y_test.iloc[0]:.1f} min)")


if __name__ == "__main__":
    main()
    