import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

VITAL_COLS = [
    "systolic_bp",
    "diastolic_bp",
    "heart_rate",
    "respiratory_rate",
    "temperature_c",
    "spo2",
]

CATEGORICAL_COLS = ["arrival_mode", "arrival_day", "sex"]

CLINICAL_LABELS = {
    "age": "Idade (anos)",
    "arrival_hour": "Hora de Chegada",
    "num_prior_visits": "Visitas Prévias ao PS (12m)",
    "hour_sin": "Ciclo Horário (Seno)",
    "hour_cos": "Ciclo Horário (Cosseno)",
    "is_night_shift": "Turno Noturno (22h–05h)",
    "arrival_mode": "Modo de Chegada",
    "arrival_day": "Dia da Semana",
    "sex": "Sexo",
    "missing_pain": "Dor Não Aferida (Flag MNAR)",
    "pain_score_clean": "Escore de Dor (0–10)",
    "severe_pain_flag": "Dor Intensa (8–10)",
    "systolic_bp": "PA Sistólica (mmHg)",
    "diastolic_bp": "PA Diastólica (mmHg)",
    "heart_rate": "Frequência Cardíaca (bpm)",
    "respiratory_rate": "Freq. Respiratória (irpm)",
    "temperature_c": "Temperatura (°C)",
    "spo2": "Saturação SpO2 (%)",
    "missing_systolic_bp": "PAS Ausente (MNAR)",
    "missing_diastolic_bp": "PAD Ausente (MNAR)",
    "missing_heart_rate": "FC Ausente (MNAR)",
    "missing_respiratory_rate": "FR Ausente (MNAR)",
    "missing_temperature_c": "Temp. Ausente (MNAR)",
    "missing_spo2": "SpO2 Ausente (MNAR)",
    "vitals_missing_count": "Qtd. Sinais Vitais Ausentes",
    "all_vitals_measured": "Todos Vitais Aferidos",
    "gcs_total": "Escala de Glasgow (GCS)",
    "gcs_impaired": "Rebaixamento GCS (abaixo de 15)",
    "shock_index": "Shock Index (FC / PAS)",
    "high_shock_index": "Shock Index Crítico (acima de 0.9)",
    "map_pressure": "Pressão Arterial Média (PAM)",
    "pulse_pressure": "Pressão de Pulso",
    "physiological_red_flags": "Contagem Red Flags Fisiológicos",
    "comorbidity_count": "Total de Comorbidades",
    "age_x_comorbidity": "Interação Idade × Comorbidades",
    "hx_hypertension": "Hipertensão Arterial",
    "hx_diabetes_type2": "Diabetes Mellitus Tipo 2",
    "hx_diabetes_type1": "Diabetes Mellitus Tipo 1",
    "hx_asthma": "Asma Brônquica",
    "hx_copd": "DPOC",
    "hx_heart_failure": "Insuficiência Cardíaca",
    "hx_atrial_fibrillation": "Fibrilação Atrial",
    "hx_ckd": "Doença Renal Crônica (DRC)",
    "hx_liver_disease": "Hepatopatia Crônica",
    "hx_coronary_artery_disease": "Doença Arterial Coronariana",
    "hx_stroke_tia": "AVC / AIT Prévio",
    "hx_cancer": "Neoplasia Maligna",
    "hx_immunosuppression": "Imunossupressão",
    "hx_obesity": "Obesidade",
    "hx_hyperlipidemia": "Dislipidemia",
    "hx_hypothyroidism": "Hipotireoidismo",
    "hx_depression": "Transtorno Depressivo",
    "hx_anxiety": "Transtorno de Ansiedade",
    "hx_dementia": "Demência / Declínio Cognitivo",
    "hx_epilepsy": "Epilepsia",
    "hx_anemia": "Anemia Crônica",
    "hx_coagulopathy": "Coagulopatia",
    "hx_peptic_ulcer": "Doença Ulcerosa Péptica",
    "hx_peripheral_vascular_disease": "Doença Arterial Periférica",
    "hx_substance_use_disorder": "Transtorno por Uso de Substâncias",
}


def format_clinical_feature_names(columns: list[str]) -> list[str]:
    formatted = []
    for col in columns:
        if col in CLINICAL_LABELS:
            formatted.append(CLINICAL_LABELS[col])
        elif col.startswith("complaint_svd_"):
            idx = col.split("_")[-1]
            formatted.append(f"Queixa Principal (Semântica #{idx})")
        elif col.startswith("hx_"):
            formatted.append("Histórico: " + col.replace("hx_", "").replace("_", " ").title())
        else:
            formatted.append(col)
    return formatted


class ClinicalTriageFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, max_tfidf_features: int = 500, n_svd_components: int = 25):
        self.max_tfidf_features = max_tfidf_features
        self.n_svd_components = n_svd_components
        self.tfidf = TfidfVectorizer(
            max_features=self.max_tfidf_features,
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        self.svd = TruncatedSVD(n_components=self.n_svd_components, random_state=42)
        self.hx_cols_ = []
        self.present_cat_cols_ = []
        self.feature_names_ = []
        self.cat_categories_ = {}

    @staticmethod
    def _get_numeric_col(df: pd.DataFrame, col: str, default: float = np.nan) -> pd.Series:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce")
        return pd.Series(default, index=df.index, dtype=float)

    @staticmethod
    def _get_complaints_series(df: pd.DataFrame) -> pd.Series:
        if "chief_complaint_raw" in df.columns:
            return df["chief_complaint_raw"].fillna("unknown").astype(str)
        return pd.Series("unknown", index=df.index, dtype=str)

    def fit(self, X: pd.DataFrame, y=None):
        df = X.copy()
        self.hx_cols_ = [c for c in df.columns if c.startswith("hx_")]
        self.present_cat_cols_ = [c for c in CATEGORICAL_COLS if c in df.columns]

        complaints = self._get_complaints_series(df)
        tfidf_mat = self.tfidf.fit_transform(complaints)
        n_comp = min(self.n_svd_components, max(1, tfidf_mat.shape[1] - 1))
        self.svd.n_components = n_comp
        self.svd.fit(tfidf_mat)

        for col in self.present_cat_cols_:
            self.cat_categories_[col] = (
                df[col].fillna("Missing").astype(str).unique().tolist()
            )

        transformed = self._build_features(df)
        self.feature_names_ = transformed.columns.tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        transformed = self._build_features(df)
        for col in self.feature_names_:
            if col not in transformed.columns:
                transformed[col] = 0
        return transformed[self.feature_names_]

    def _build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)

        # 1. Demografia e Fluxo de Chegada (tolerante a colunas ausentes)
        out["age"] = self._get_numeric_col(df, "age")
        out["arrival_hour"] = self._get_numeric_col(df, "arrival_hour")
        if "num_prior_visits" in df.columns:
            out["num_prior_visits"] = self._get_numeric_col(df, "num_prior_visits", default=0.0).fillna(0)

        out["hour_sin"] = np.sin(2 * np.pi * out["arrival_hour"] / 24.0)
        out["hour_cos"] = np.cos(2 * np.pi * out["arrival_hour"] / 24.0)
        out["is_night_shift"] = out["arrival_hour"].isin([22, 23, 0, 1, 2, 3, 4, 5]).astype(int)

        for col in self.present_cat_cols_:
            cats = self.cat_categories_.get(col, [])
            series = df[col].fillna("Missing").astype(str) if col in df.columns else pd.Series("Missing", index=df.index)
            out[col] = pd.Categorical(series, categories=cats)

        # 2. Tratamento MNAR: Pain Score (-1 = não aferido)
        pain_raw = self._get_numeric_col(df, "pain_score", default=-1.0)
        out["missing_pain"] = ((pain_raw == -1) | (pain_raw.isna())).astype(int)
        out["pain_score_clean"] = pain_raw.where(pain_raw >= 0, np.nan)
        out["severe_pain_flag"] = (out["pain_score_clean"] >= 8).astype(int)

        # 3. Sinais Vitais & Padrão de Ausência (MNAR)
        missing_count = np.zeros(len(df), dtype=int)
        for col in VITAL_COLS:
            val = self._get_numeric_col(df, col, default=np.nan)
            out[col] = val
            miss_flag = val.isna().astype(int)
            out[f"missing_{col}"] = miss_flag
            missing_count += miss_flag.values

        out["vitals_missing_count"] = missing_count
        out["all_vitals_measured"] = (missing_count == 0).astype(int)

        out["gcs_total"] = self._get_numeric_col(df, "gcs_total", default=15.0)
        out["gcs_impaired"] = (out["gcs_total"] < 15).astype(int)

        # 4. Índices Clínicos Derivados
        sbp = out["systolic_bp"]
        dbp = out["diastolic_bp"]
        hr = out["heart_rate"]
        rr = out["respiratory_rate"]
        temp = out["temperature_c"]
        spo2 = out["spo2"]

        out["shock_index"] = hr / sbp.replace(0, np.nan)
        out["high_shock_index"] = (out["shock_index"] > 0.9).astype(int)
        out["map_pressure"] = (sbp + 2.0 * dbp) / 3.0
        out["pulse_pressure"] = sbp - dbp

        red_flags = (
            (spo2 < 92).astype(int)
            + (sbp < 90).astype(int)
            + (hr > 120).astype(int)
            + (rr > 24).astype(int)
            + (out["gcs_total"] < 13).astype(int)
            + ((temp > 38.5) | (temp < 35.5)).astype(int)
        )
        out["physiological_red_flags"] = red_flags

        # 5. Histórico Clínico (hx_*)
        hx_sum = np.zeros(len(df), dtype=float)
        for col in self.hx_cols_:
            val = self._get_numeric_col(df, col, default=0.0).fillna(0)
            out[col] = val
            hx_sum += val.values

        out["comorbidity_count"] = hx_sum
        out["age_x_comorbidity"] = out["age"] * (out["comorbidity_count"] + 1)

        # 6. Embeddings de Texto da Queixa Principal
        complaints = self._get_complaints_series(df)
        tfidf_mat = self.tfidf.transform(complaints)
        svd_feats = self.svd.transform(tfidf_mat)
        for idx in range(svd_feats.shape[1]):
            out[f"complaint_svd_{idx}"] = svd_feats[:, idx]

        return out