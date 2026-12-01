import json
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.features import ClinicalTriageFeatureEngineer

DATA_DIR = Path("data")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_THRESH_ESI1 = 0.25
DEFAULT_THRESH_CRITICAL_12 = 0.35


def apply_clinical_thresholds(
    probs: np.ndarray,
    thresh_esi1: float = DEFAULT_THRESH_ESI1,
    thresh_critical_12: float = DEFAULT_THRESH_CRITICAL_12,
) -> np.ndarray:
    """
    Aplica limiares hierárquicos para minimizar subtriagem crítica (ESI 1 e ESI 2).
    Recebe matriz de probabilidades (N, 5) e retorna classes 0..4.
    """
    probs = np.asarray(probs)
    argmax_preds = np.argmax(probs, axis=1)
    final_preds = argmax_preds.copy()

    p1 = probs[:, 0]
    p12 = probs[:, 0] + probs[:, 1]

    # Eleva para ESI 2 (classe 1) quando o risco crítico acumulado atinge o limiar
    crit_2_mask = (p12 >= thresh_critical_12) & (argmax_preds > 1)
    final_preds[crit_2_mask] = 1

    # Prioridade máxima para ESI 1 (classe 0)
    crit_1_mask = p1 >= thresh_esi1
    final_preds[crit_1_mask] = 0

    return final_preds


def compute_undertriage_rate(y_true_idx: np.ndarray, y_pred_idx: np.ndarray) -> float:
    """Proporção de pacientes reais ESI 1 ou 2 classificados como ESI 3, 4 ou 5."""
    critical_mask = np.isin(y_true_idx, [0, 1])
    if critical_mask.sum() == 0:
        return 0.0
    return float(np.mean(y_pred_idx[critical_mask] >= 2))


DEFAULT_25_HX_COLS = [
    "hx_hypertension", "hx_diabetes_type2", "hx_diabetes_type1",
    "hx_asthma", "hx_copd", "hx_heart_failure",
    "hx_atrial_fibrillation", "hx_ckd", "hx_liver_disease",
    "hx_coronary_artery_disease", "hx_stroke_tia", "hx_cancer",
    "hx_immunosuppression", "hx_obesity", "hx_hyperlipidemia",
    "hx_hypothyroidism", "hx_depression", "hx_anxiety",
    "hx_dementia", "hx_epilepsy", "hx_anemia",
    "hx_coagulopathy", "hx_peptic_ulcer",
    "hx_peripheral_vascular_disease", "hx_substance_use_disorder",
]


def load_merged_dataset(split: str = "train") -> pd.DataFrame:
    file_path = DATA_DIR / f"{split}.csv"
    complaints_path = DATA_DIR / "chief_complaints.csv"
    history_path = DATA_DIR / "patient_history.csv"

    if not file_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {file_path}")

    df = pd.read_csv(file_path)

    if complaints_path.exists():
        complaints = pd.read_csv(complaints_path)
        if "chief_complaint_raw" not in complaints.columns:
            text_candidates = [c for c in complaints.columns if c != "patient_id"]
            if text_candidates:
                complaints = complaints.rename(columns={text_candidates[0]: "chief_complaint_raw"})
        df = df.merge(complaints[["patient_id", "chief_complaint_raw"]], on="patient_id", how="left")
    else:
        df["chief_complaint_raw"] = "unknown"

    if history_path.exists():
        history = pd.read_csv(history_path)
        overlap = [c for c in history.columns if c in df.columns and c != "patient_id"]
        if overlap:
            history = history.drop(columns=overlap)
        df = df.merge(history, on="patient_id", how="left")
        hx_cols = [c for c in df.columns if c.startswith("hx_")]
        df[hx_cols] = df[hx_cols].fillna(0)

    return df

def generate_fallback_demo_data(n_samples: int = 3000) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    acuity = rng.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.04, 0.16, 0.42, 0.28, 0.10])

    complaints_map = {
        1: ["cardiac arrest", "unresponsive trauma", "severe respiratory distress"],
        2: ["chest pain radiating left arm", "acute stroke symptoms", "severe dyspnea"],
        3: ["abdominal pain fever", "persistent vomiting dehydration", "syncope episode"],
        4: ["ankle sprain walking", "minor laceration hand", "ear pain 2 days"],
        5: ["prescription refill", "suture removal", "mild sore throat"],
    }

    df = pd.DataFrame({
        "patient_id": [f"TG-DEMO{i:05d}" for i in range(n_samples)],
        "arrival_mode": np.where(
            acuity <= 2,
            "ambulance",
            rng.choice(["walk-in", "ambulance", "transfer", "police"], n_samples, p=[0.75, 0.15, 0.07, 0.03]),
        ),
        "arrival_hour": rng.integers(0, 24, n_samples),
        "arrival_day": rng.choice(
            ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], n_samples
        ),
        "age": np.clip(rng.normal(48 + (3 - acuity) * 7, 18, n_samples).astype(int), 0, 102),
        "sex": rng.choice(["M", "F", "Other"], n_samples, p=[0.48, 0.50, 0.02]),
        "systolic_bp": np.round(rng.normal(125 - (3 - acuity) * 10, 20, n_samples), 1),
        "diastolic_bp": np.round(rng.normal(78 - (3 - acuity) * 5, 12, n_samples), 1),
        "heart_rate": np.round(rng.normal(82 + (3 - acuity) * 14, 16, n_samples), 1),
        "respiratory_rate": np.round(rng.normal(17 + (3 - acuity) * 3, 3, n_samples), 1),
        "temperature_c": np.round(rng.normal(36.9 + (acuity == 3) * 0.6, 0.7, n_samples), 1),
        "spo2": np.clip(np.round(rng.normal(97 - (3 - acuity) * 2.2, 2.5, n_samples), 1), 70, 100),
        "gcs_total": np.where(
            acuity == 1,
            rng.integers(3, 12, n_samples),
            np.where(acuity == 2, rng.integers(12, 16, n_samples), 15),
        ),
        "pain_score": np.where(
            acuity >= 4,
            rng.choice([-1, 2, 3, 4], n_samples, p=[0.45, 0.25, 0.20, 0.10]),
            rng.integers(5, 11, n_samples),
        ),
        "num_prior_visits": rng.poisson(1.5, n_samples),
        "hx_hypertension": rng.binomial(1, 0.28, n_samples),
        "hx_diabetes_type2": rng.binomial(1, 0.28, n_samples),
        "hx_diabetes_type1": rng.binomial(1, 0.19, n_samples),
        "hx_asthma": rng.binomial(1, 0.20, n_samples),
        "hx_copd": rng.binomial(1, 0.20, n_samples),
        "hx_heart_failure": rng.binomial(1, 0.28, n_samples),
        "hx_atrial_fibrillation": rng.binomial(1, 0.28, n_samples),
        "hx_ckd": rng.binomial(1, 0.28, n_samples),
        "hx_liver_disease": rng.binomial(1, 0.20, n_samples),
        "chief_complaint_raw": [rng.choice(complaints_map[a]) for a in acuity],
        "triage_acuity": acuity,
    })

    low_acuity_mask = df["triage_acuity"] >= 4
    for col in ["respiratory_rate", "temperature_c", "systolic_bp", "diastolic_bp"]:
        miss_mask = low_acuity_mask & (rng.random(n_samples) < 0.35)
        df.loc[miss_mask, col] = np.nan

    return df


def train_model():
    is_demo = False
    try:
        df = load_merged_dataset("train")
    except FileNotFoundError:
        df = generate_fallback_demo_data()
        is_demo = True

    y = df["triage_acuity"].astype(int).values - 1
    X = df.drop(columns=["triage_acuity"])

    clinical_weights = {0: 2.5, 1: 1.8, 2: 1.0, 3: 1.1, 4: 1.4}

    pipeline = Pipeline([
        ("features", ClinicalTriageFeatureEngineer(max_tfidf_features=500, n_svd_components=25)),
        ("clf", lgb.LGBMClassifier(
            objective="multiclass",
            num_class=5,
            n_estimators=450,
            learning_rate=0.04,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.8,
            subsample=0.8,
            class_weight=clinical_weights,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )),
    ])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros((len(df), 5), dtype=float)

    for train_idx, val_idx in skf.split(X, y):
        pipeline.fit(X.iloc[train_idx], y[train_idx])
        oof_probs[val_idx] = pipeline.predict_proba(X.iloc[val_idx])

    raw_preds = np.argmax(oof_probs, axis=1)
    cal_preds = apply_clinical_thresholds(oof_probs, DEFAULT_THRESH_ESI1, DEFAULT_THRESH_CRITICAL_12)

    qwk = cohen_kappa_score(y, cal_preds, weights="quadratic")
    macro_f1 = f1_score(y, cal_preds, average="macro")
    undertriage_raw = compute_undertriage_rate(y, raw_preds)
    undertriage_cal = compute_undertriage_rate(y, cal_preds)

    print(f"OOF QWK (Calibrado): {qwk:.4f} | Macro F1: {macro_f1:.4f}")
    print(f"Subtriagem Crítica ESI 1-2 (Argmax): {undertriage_raw:.2%} -> (Calibrado): {undertriage_cal:.2%}")
    print(classification_report(y + 1, cal_preds + 1, digits=3))

    pipeline.fit(X, y)

    artifact_path = MODELS_DIR / "triage_pipeline.joblib"
    joblib.dump(pipeline, artifact_path)

    metadata = {
        "is_demo_data": is_demo,
        "n_train_samples": int(len(df)),
        "oof_qwk": round(float(qwk), 4),
        "oof_macro_f1": round(float(macro_f1), 4),
        "undertriage_raw_pct": round(float(undertriage_raw * 100), 2),
        "undertriage_calibrated_pct": round(float(undertriage_cal * 100), 2),
        "default_thresh_esi1": DEFAULT_THRESH_ESI1,
        "default_thresh_critical_12": DEFAULT_THRESH_CRITICAL_12,
        "available_columns": X.columns.tolist(),
        "hx_columns": [c for c in X.columns if c.startswith("hx_")],
    }
    with open(MODELS_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


if __name__ == "__main__":
    train_model()