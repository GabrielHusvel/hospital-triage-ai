import json
import matplotlib
matplotlib.use("Agg")  # Backend headless seguro para containers Docker
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import shap
import streamlit as st

from src.features import format_clinical_feature_names
from src.train import (
    DATA_DIR,
    DEFAULT_THRESH_CRITICAL_12,
    DEFAULT_THRESH_ESI1,
    MODELS_DIR,
    apply_clinical_thresholds,
    generate_fallback_demo_data,
    load_merged_dataset,
    train_model,
)

st.set_page_config(
    page_title="ESI-AI | Gestão Hospitalar & Triagem Inteligente",
    page_icon="🏥",
    layout="wide",
)

ESI_CONFIG = {
    1: {
        "nome": "ESI 1 — Emergência / Ressuscitação",
        "cor": "#D32F2F",
        "sla_min": 0,
        "setor": "Sala Vermelha / Box de Choque",
        "tempo_medio_atendimento_min": 90,
    },
    2: {
        "nome": "ESI 2 — Muito Urgente",
        "cor": "#F57C00",
        "sla_min": 10,
        "setor": "Observação Monitorizada / Emergência",
        "tempo_medio_atendimento_min": 60,
    },
    3: {
        "nome": "ESI 3 — Urgente",
        "cor": "#FBC02D",
        "sla_min": 30,
        "setor": "Consultório Clínico + Exames/Medicação",
        "tempo_medio_atendimento_min": 40,
    },
    4: {
        "nome": "ESI 4 — Pouco Urgente",
        "cor": "#388E3C",
        "sla_min": 60,
        "setor": "Fast-Track / Atendimento Rápido",
        "tempo_medio_atendimento_min": 20,
    },
    5: {
        "nome": "ESI 5 — Não Urgente",
        "cor": "#1976D2",
        "sla_min": 120,
        "setor": "Acolhimento / Fluxo Ambulatorial",
        "tempo_medio_atendimento_min": 15,
    },
}


@st.cache_resource
def get_model_and_meta():
    model_path = MODELS_DIR / "triage_pipeline.joblib"
    meta_path = MODELS_DIR / "metadata.json"
    if not model_path.exists():
        train_model()
    pipeline = joblib.load(model_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return pipeline, meta


@st.cache_resource
def get_shap_explainer(_clf):
    return shap.TreeExplainer(_clf)


@st.cache_data
def get_operational_dataset():
    try:
        return load_merged_dataset("train")
    except FileNotFoundError:
        return generate_fallback_demo_data(3000)


pipeline, metadata = get_model_and_meta()
explainer = get_shap_explainer(pipeline.named_steps["clf"])
df_ops = get_operational_dataset()

@st.cache_data(show_spinner="Calculando SHAP global das comorbidades...")
def compute_global_comorbidity_shap(_pipeline, _explainer, df: pd.DataFrame, sample_size: int = 1500):
    """Calcula valores SHAP globais em amostra estratificada para análise das 25 comorbidades."""
    if len(df) > sample_size:
        df_sample = (
            df.groupby("triage_acuity", group_keys=False)
            .apply(lambda g: g.sample(max(1, int(len(g) / len(df) * sample_size)), random_state=42))
            .reset_index(drop=True)
        )
    else:
        df_sample = df.copy()

    X_input = df_sample.drop(columns=["triage_acuity"], errors="ignore")
    X_trans = _pipeline.named_steps["features"].transform(X_input)
    shap_exp = _explainer(X_trans)

    # Compatibilidade entre formatos (N, F, C) e lista de matrizes por classe
    if hasattr(shap_exp, "values") and shap_exp.values.ndim == 3:
        shap_vals = shap_exp.values
    else:
        shap_vals = np.stack([sv for sv in shap_exp.values], axis=-1)

    hx_cols = [c for c in X_trans.columns if c.startswith("hx_")]
    hx_indices = [X_trans.columns.get_loc(c) for c in hx_cols]
    hx_labels = format_clinical_feature_names(hx_cols)

    X_hx = X_trans[hx_cols].copy()
    X_hx.columns = hx_labels
    shap_hx = shap_vals[:, hx_indices, :]  # (N_sample, 25, 5)

    return shap_hx, X_hx

# ==============================================================================
# SIDEBAR: NAVEGAÇÃO, MÉTRICAS & CALIBRAÇÃO DE LIMIARES ANTI-SUBTRIAGEM
# ==============================================================================
with st.sidebar:
    st.title("🏥 ESI-AI Hospitalar")
    st.caption("Classificação de Risco & Gestão de Capacidade")

    pagina = st.radio(
        "Módulo Operacional",
        [
            "1. Triagem Clínica em Tempo Real",
            "2. Gestão Hospitalar & Capacidade",
            "3. Triagem em Lote & Submissão",
        ],
    )

    st.divider()
    st.subheader("🛡️ Calibração Anti-Subtriagem")
    st.caption("Reduz falsos negativos em pacientes graves (ESI 1 e 2).")

    thresh_esi1 = st.slider(
        "Limiar P(ESI 1) — Ressuscitação",
        min_value=0.10,
        max_value=0.60,
        value=float(metadata.get("default_thresh_esi1", DEFAULT_THRESH_ESI1)),
        step=0.05,
        help="Se P(ESI 1) atingir este valor, o paciente vai direto para Sala Vermelha.",
    )
    thresh_crit12 = st.slider(
        "Limiar Risco Crítico P(ESI 1 + ESI 2)",
        min_value=0.15,
        max_value=0.70,
        value=float(metadata.get("default_thresh_critical_12", DEFAULT_THRESH_CRITICAL_12)),
        step=0.05,
        help="Se a soma das probabilidades de ESI 1 e 2 atingir este limiar, eleva para ESI 2.",
    )

    st.divider()
    st.subheader("📊 Performance Validada (OOF)")
    c_m1, c_m2 = st.columns(2)
    c_m1.metric("QWK (Ordinal)", f"{metadata['oof_qwk']:.3f}")
    c_m2.metric("Macro F1", f"{metadata['oof_macro_f1']:.3f}")

    if "undertriage_calibrated_pct" in metadata:
        raw_ut = metadata["undertriage_raw_pct"]
        cal_ut = metadata["undertriage_calibrated_pct"]
        st.metric(
            "Subtriagem Crítica (ESI 1–2)",
            f"{cal_ut:.1f}%",
            delta=f"{cal_ut - raw_ut:.1f}% vs. Argmax",
            delta_color="inverse",
        )

    if metadata.get("is_demo_data"):
        st.warning("Modo demonstração ativo. Insira `train.csv` em `data/` e retreine.")

    if st.button("🔄 Retreinar Modelo com Base Atual", use_container_width=True):
        with st.spinner("Treinando pipeline LightGBM + NLP..."):
            train_model()
            st.cache_resource.clear()
            st.cache_data.clear()
            st.rerun()

# ==============================================================================
# MÓDULO 1: TRIAGEM CLÍNICA EM TEMPO REAL + SHAP WATERFALL
# ==============================================================================
if pagina == "1. Triagem Clínica em Tempo Real":
    st.header("Classificação de Risco & Explicabilidade Clínica (SHAP)")
    st.markdown(
        "Insira os parâmetros da admissão. Campos vitais desmarcados são tratados como ausência "
        "informativa (MNAR), refletindo o fluxo real de triagem."
    )

    with st.form("form_triagem"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.subheader("Admissão & Demografia")
            age = st.number_input("Idade (anos)", min_value=0, max_value=115, value=58)
            sex = st.selectbox("Sexo", ["M", "F", "Other"])
            arrival_mode = st.selectbox("Modo de Chegada", ["walk-in", "ambulance", "transfer", "police"])
            arrival_day = st.selectbox(
                "Dia da Semana",
                ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
            )
            arrival_hour = st.slider("Hora da Chegada", 0, 23, 14)

            avail_cols = metadata.get("available_columns", [])
            if "num_prior_visits" in avail_cols:
                num_prior_visits = st.number_input("Visitas ao PS (últimos 12 meses)", 0, 50, 2)
            else:
                num_prior_visits = 0
                
        with c2:
            st.subheader("Sinais Vitais & Escalas")
            use_bp = st.checkbox("Aferir Pressão Arterial", value=True)
            sbp = st.number_input("PA Sistólica (mmHg)", 40.0, 260.0, 108.0, disabled=not use_bp)
            dbp = st.number_input("PA Diastólica (mmHg)", 20.0, 160.0, 68.0, disabled=not use_bp)

            use_hr = st.checkbox("Aferir Frequência Cardíaca & SpO2", value=True)
            hr = st.number_input("Frequência Cardíaca (bpm)", 25.0, 240.0, 112.0, disabled=not use_hr)
            spo2 = st.number_input("Saturação O2 (%)", 50.0, 100.0, 93.0, disabled=not use_hr)

            use_rr_temp = st.checkbox("Aferir FR & Temperatura", value=True)
            rr = st.number_input("Freq. Respiratória (irpm)", 6.0, 60.0, 22.0, disabled=not use_rr_temp)
            temp = st.number_input("Temperatura (°C)", 32.0, 42.5, 37.1, disabled=not use_rr_temp)

            gcs = st.slider("Escala de Coma de Glasgow (GCS)", 3, 15, 15)
            pain_measured = st.checkbox("Dor Avaliada (0-10)", value=True)
            pain = st.slider("Escore de Dor", 0, 10, 7, disabled=not pain_measured)

        with c3:
            st.subheader("Queixa Principal & Comorbidades")
            complaint = st.text_area(
                "Queixa Principal (chief_complaint_raw)",
                value="chest pain radiating to left arm and diaphoresis",
                height=100,
            )

            hx_options = metadata.get("hx_columns", [
                "hx_hypertension", "hx_diabetes_type2", "hx_diabetes_type1",
                "hx_asthma", "hx_copd", "hx_heart_failure",
                "hx_atrial_fibrillation", "hx_ckd", "hx_liver_disease",
            ])
            selected_hx = st.multiselect(
                "Histórico Clínico (Comorbidades)",
                options=hx_options,
                default=["hx_hypertension", "hx_diabetes_type2"]
                if all(k in hx_options for k in ["hx_hypertension", "hx_diabetes_type2"])
                else [],
            )

        submitted = st.form_submit_button("⚡ Classificar & Explicar Paciente", type="primary", use_container_width=True)

    if submitted:
        row = {
            "patient_id": "TG-LIVE001",
            "arrival_mode": arrival_mode,
            "arrival_hour": arrival_hour,
            "arrival_day": arrival_day,
            "age": age,
            "sex": sex,
            "systolic_bp": sbp if use_bp else np.nan,
            "diastolic_bp": dbp if use_bp else np.nan,
            "heart_rate": hr if use_hr else np.nan,
            "respiratory_rate": rr if use_rr_temp else np.nan,
            "temperature_c": temp if use_rr_temp else np.nan,
            "spo2": spo2 if use_hr else np.nan,
            "gcs_total": gcs,
            "pain_score": pain if pain_measured else -1,
            "num_prior_visits": num_prior_visits,
            "chief_complaint_raw": complaint,
        }
        for hx in hx_options:
            row[hx] = 1 if hx in selected_hx else 0

        st.session_state["last_patient_df"] = pd.DataFrame([row])

    if "last_patient_df" in st.session_state:
        input_df = st.session_state["last_patient_df"]
        probs = pipeline.predict_proba(input_df)
        prob_vec = probs[0]

        raw_esi = int(np.argmax(prob_vec) + 1)
        calibrated_esi = int(apply_clinical_thresholds(probs, thresh_esi1, thresh_crit12)[0] + 1)
        info = ESI_CONFIG[calibrated_esi]

        st.divider()
        res_col1, res_col2 = st.columns([1.15, 1.85])

        with res_col1:
            st.markdown(
                f"""
                <div style="background-color:{info['cor']}; padding:20px; border-radius:10px; color:white;">
                    <h2 style="margin:0; color:white;">{info['nome']}</h2>
                    <p style="font-size:1.1rem; margin-top:8px;"><b>SLA Alvo:</b> {info['sla_min']} minutos</p>
                    <p style="font-size:1.0rem; margin:0;"><b>Destino Operacional:</b> {info['setor']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            risco_critico_acum = (prob_vec[0] + prob_vec[1]) * 100
            st.metric("Risco Crítico Acumulado P(ESI 1 + ESI 2)", f"{risco_critico_acum:.1f}%")

            if calibrated_esi < raw_esi:
                st.warning(
                    f"🛡️ **Escalonado pelo Protocolo Anti-Subtriagem:** "
                    f"Classificação bruta seria **ESI {raw_esi}**, elevada para **ESI {calibrated_esi}** "
                    f"pelos limiares de segurança clínica."
                )

            # Alertas Fisiológicos Diretos
            sbp_val = input_df["systolic_bp"].iloc[0]
            hr_val = input_df["heart_rate"].iloc[0]
            spo2_val = input_df["spo2"].iloc[0]
            gcs_val = input_df["gcs_total"].iloc[0]

            if pd.notna(sbp_val) and pd.notna(hr_val) and sbp_val > 0 and (hr_val / sbp_val) > 0.9:
                st.error(f"⚠️ Alerta Hemodinâmico: Shock Index elevado ({hr_val / sbp_val:.2f} > 0.90)")
            if pd.notna(spo2_val) and spo2_val < 92:
                st.error(f"⚠️ Hipoxemia detectada: SpO2 = {spo2_val}%")
            if gcs_val < 13:
                st.error(f"⚠️ Rebaixamento neurológico: GCS = {gcs_val}")

        with res_col2:
            prob_df = pd.DataFrame({
                "Nível ESI": [f"ESI {i}" for i in range(1, 6)],
                "Probabilidade (%)": np.round(prob_vec * 100, 1),
            })
            fig_prob = px.bar(
                prob_df,
                x="Nível ESI",
                y="Probabilidade (%)",
                color="Nível ESI",
                color_discrete_sequence=[ESI_CONFIG[i]["cor"] for i in range(1, 6)],
                text="Probabilidade (%)",
                title="Distribuição de Probabilidade Calibrada por Nível ESI",
            )
            fig_prob.update_layout(showlegend=False, height=290, margin=dict(t=40, b=10))
            st.plotly_chart(fig_prob, use_container_width=True)

        # ----------------------------------------------------------------------
        # EXPLICABILIDADE INDIVIDUAL SHAP (WATERFALL PLOT)
        # ----------------------------------------------------------------------
        st.divider()
        st.subheader("🔍 Explicabilidade Clínica Individual (SHAP Waterfall Plot)")
        st.markdown(
            "O gráfico abaixo decompõe a decisão do modelo a partir do risco basal da população ($E[f(x)]$) "
            "até a pontuação final ($f(x)$) deste paciente. Barras em **vermelho** aumentam a probabilidade do nível "
            "selecionado; barras em **azul** reduzem."
        )

        exp_col1, exp_col2 = st.columns([1, 2])
        with exp_col1:
            target_esi_explain = st.selectbox(
                "Inspecionar contribuição de fatores para:",
                options=[1, 2, 3, 4, 5],
                index=calibrated_esi - 1,
                format_func=lambda x: ESI_CONFIG[x]["nome"],
            )
            max_features_display = st.slider("Número de fatores exibidos", 6, 20, 12)

        X_transformed = pipeline.named_steps["features"].transform(input_df)
        shap_exp = explainer(X_transformed)

        # Prepara nomes clínicos legíveis e valores formatados para exibição no waterfall
        friendly_names = format_clinical_feature_names(X_transformed.columns.tolist())
        display_values = X_transformed.iloc[0].copy()
        for col in X_transformed.columns:
            if isinstance(X_transformed[col].dtype, pd.CategoricalDtype):
                display_values[col] = str(display_values[col])
            elif isinstance(display_values[col], (float, np.floating)) and not np.isnan(display_values[col]):
                display_values[col] = round(float(display_values[col]), 2)

        class_idx = target_esi_explain - 1
        vals = shap_exp.values[0, :, class_idx] if shap_exp.values.ndim == 3 else shap_exp.values[class_idx][0]
        base_val = (
            shap_exp.base_values[0, class_idx]
            if np.ndim(shap_exp.base_values) == 2
            else shap_exp.base_values[class_idx]
        )

        patient_explanation = shap.Explanation(
            values=vals,
            base_values=float(base_val),
            data=display_values.values,
            feature_names=friendly_names,
        )

        fig_shap, _ = plt.subplots(figsize=(10, 5.2))
        shap.plots.waterfall(patient_explanation, max_display=max_features_display, show=False)
        plt.title(f"Fatores Determinantes — {ESI_CONFIG[target_esi_explain]['nome']}", fontsize=11, pad=12)
        plt.tight_layout()
        st.pyplot(fig_shap, use_container_width=True)
        plt.close(fig_shap)

# ==============================================================================
# MÓDULO 2: GESTÃO HOSPITALAR & CAPACIDADE
# ==============================================================================
elif pagina == "2. Gestão Hospitalar & Capacidade":
    st.header("Painel Executivo: Fluxo de Demanda, Comorbidades & Ocupação de Leitos")

    hx_cols_ops = [c for c in df_ops.columns if c.startswith("hx_")]
    df_ops = df_ops.copy()
    df_ops["comorbidity_count"] = df_ops[hx_cols_ops].sum(axis=1) if hx_cols_ops else 0

    total_pac = len(df_ops)
    criticos_pct = (df_ops["triage_acuity"].isin([1, 2]).mean()) * 100
    fast_track_pct = (df_ops["triage_acuity"].isin([4, 5]).mean()) * 100
    media_comorb = df_ops["comorbidity_count"].mean()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Volume Analisado", f"{total_pac:,}")
    k2.metric("Alta Complexidade (ESI 1–2)", f"{criticos_pct:.1f}%")
    k3.metric("Potencial Fast-Track (ESI 4–5)", f"{fast_track_pct:.1f}%")
    k4.metric("Carga Média de Comorbidades", f"{media_comorb:.1f} / pac")

    st.divider()

    # --------------------------------------------------------------------------
    # SEÇÃO A: SAZONALIDADE E PERFIL DE CHEGADA
    # --------------------------------------------------------------------------
    g1, g2 = st.columns(2)
    with g1:
        dias_ordem = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        heat = df_ops.groupby(["arrival_day", "arrival_hour"]).size().reset_index(name="pacientes")
        heat_piv = (
            heat.pivot(index="arrival_day", columns="arrival_hour", values="pacientes")
            .reindex(dias_ordem)
            .fillna(0)
        )
        fig_heat = px.imshow(
            heat_piv,
            labels=dict(x="Hora do Dia", y="Dia da Semana", color="Admissões"),
            title="Sazonalidade de Demanda (Dia vs. Hora)",
            color_continuous_scale="YlOrRd",
            aspect="auto",
        )
        st.plotly_chart(fig_heat, use_container_width=True)

    with g2:
        dist_mode = df_ops.groupby(["arrival_mode", "triage_acuity"]).size().reset_index(name="contagem")
        dist_mode["triage_acuity"] = "ESI " + dist_mode["triage_acuity"].astype(str)
        fig_bar = px.bar(
            dist_mode,
            x="arrival_mode",
            y="contagem",
            color="triage_acuity",
            barmode="stack",
            color_discrete_sequence=[ESI_CONFIG[i]["cor"] for i in range(1, 6)],
            title="Perfil de Gravidade por Modo de Chegada",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # --------------------------------------------------------------------------
    # SEÇÃO B: SHAP SUMMARY GLOBAL DAS 25 COMORBIDADES
    # --------------------------------------------------------------------------
    st.divider()
    st.subheader("🧬 Impacto Global das 25 Comorbidades na Gravidade Clínica (SHAP Summary)")
    st.markdown(
        "Avalia como cada condição prévia (`hx_*`) desloca a probabilidade de classificação de risco "
        "na coorte hospitalar, isolando o peso estrutural das comorbidades."
    )

    if len(hx_cols_ops) > 0:
        shap_hx, X_hx = compute_global_comorbidity_shap(pipeline, explainer, df_ops, sample_size=1500)

        scol1, scol2 = st.columns([1.2, 1])
        alvo_shap = scol1.selectbox(
            "Alvo de Risco Clínico",
            options=["critical_12", 1, 2, 3, 4, 5],
            format_func=lambda x: (
                "Risco Crítico Combinado (ESI 1 + ESI 2 — Demanda de Leito)"
                if x == "critical_12"
                else ESI_CONFIG[x]["nome"]
            ),
        )
        tipo_plot_shap = scol2.radio(
            "Visualização SHAP",
            ["Beeswarm (Direção + Dispersão)", "Ranking Médio (|SHAP|)"],
            horizontal=True,
        )

        if alvo_shap == "critical_12":
            vals_target = shap_hx[:, :, 0] + shap_hx[:, :, 1]
            titulo_shap = "SHAP Global das 25 Comorbidades — Risco Crítico (ESI 1 + ESI 2)"
        else:
            vals_target = shap_hx[:, :, alvo_shap - 1]
            titulo_shap = f"SHAP Global das 25 Comorbidades — {ESI_CONFIG[alvo_shap]['nome']}"

        fig_global_shap, _ = plt.subplots(figsize=(10, 7.2))
        plot_mode = "dot" if tipo_plot_shap.startswith("Beeswarm") else "bar"
        shap.summary_plot(
            vals_target,
            X_hx,
            plot_type=plot_mode,
            max_display=25,
            show=False,
        )
        plt.title(titulo_shap, fontsize=11, pad=12)
        plt.tight_layout()
        st.pyplot(fig_global_shap, use_container_width=True)
        plt.close(fig_global_shap)
    else:
        st.info("Nenhuma coluna `hx_*` encontrada na base atual. Adicione `patient_history.csv` em `data/`.")

    # --------------------------------------------------------------------------
    # SEÇÃO C: IMPACTO DA MULTIMORBIDADE NA OCUPAÇÃO DE LEITOS & DIMENSIONAMENTO
    # --------------------------------------------------------------------------
    st.divider()
    st.subheader("🏥 Impacto da Multimorbidade na Ocupação de Leitos & Dimensionamento")

    sim_c1, sim_c2, sim_c3, sim_c4 = st.columns(4)
    demanda_turno = sim_c1.slider("Pacientes esperados no turno (6h)", 30, 400, 140)
    medicos_escala = sim_c2.slider("Médicos escalados no turno", 2, 20, 6)
    leitos_obs = sim_c3.slider("Leitos de Emergência/Observação ativos", 5, 60, 18)
    fator_permanencia_hx = sim_c4.slider(
        "Acréscimo de permanência por comorbidade (%)",
        min_value=0,
        max_value=25,
        value=8,
        help="Penalidade operacional no tempo de giro de leito para pacientes multimórbidos.",
    )

    # Estratificação clínica da carga de multimorbidade
    bins = [-1, 1, 3, 5, 7, 100]
    labels_strata = [
        "0–1 Comorbidades",
        "2–3 Comorbidades",
        "4–5 Comorbidades",
        "6–7 Comorbidades",
        "8+ Comorbidades",
    ]
    df_ops["faixa_multimorbidade"] = pd.cut(df_ops["comorbidity_count"], bins=bins, labels=labels_strata)

    # Tempo base de atendimento/permanência por ESI + acréscimo por comorbidade
    df_ops["tempo_base_min"] = df_ops["triage_acuity"].map(
        {k: v["tempo_medio_atendimento_min"] for k, v in ESI_CONFIG.items()}
    )
    df_ops["tempo_ajustado_min"] = df_ops["tempo_base_min"] * (
        1.0 + (df_ops["comorbidity_count"] * (fator_permanencia_hx / 100.0))
    )
    df_ops["is_critical"] = df_ops["triage_acuity"].isin([1, 2]).astype(int)

    strata_summary = (
        df_ops.groupby("faixa_multimorbidade", observed=False)
        .agg(
            pacientes_hist=("patient_id", "count"),
            media_hx=("comorbidity_count", "mean"),
            taxa_criticos_pct=("is_critical", lambda s: s.mean() * 100),
            permanencia_media_min=("tempo_ajustado_min", "mean"),
        )
        .reset_index()
    )
    strata_summary["share_coorte"] = strata_summary["pacientes_hist"] / total_pac
    strata_summary["pac_turno_estimados"] = strata_summary["share_coorte"] * demanda_turno
    strata_summary["criticos_turno"] = (
        strata_summary["pac_turno_estimados"] * (strata_summary["taxa_criticos_pct"] / 100.0)
    )
    # Horas-leito críticas consumidas no turno de 6h por faixa
    strata_summary["horas_leito_turno"] = (
        strata_summary["criticos_turno"] * (strata_summary["permanencia_media_min"] / 60.0)
    )
    capacidade_horas_leito = leitos_obs * 6.0
    strata_summary["ocupacao_leitos_pct"] = (
        strata_summary["horas_leito_turno"] / capacidade_horas_leito
    ) * 100.0

    # KPIs Consolidados do Turno Ajustados por Multimorbidade
    minutos_medicos_necessarios = demanda_turno * df_ops["tempo_ajustado_min"].mean()
    capacidade_medica_min = medicos_escala * 6 * 60 * 0.85
    taxa_ocupacao_medica = (minutos_medicos_necessarios / capacidade_medica_min) * 100

    total_criticos_turno = strata_summary["criticos_turno"].sum()
    ocupacao_leitos_total_pct = strata_summary["ocupacao_leitos_pct"].sum()

    sc1, sc2, sc3 = st.columns(3)
    sc1.metric(
        "Carga Horária Médica (c/ Multimorbidade)",
        f"{minutos_medicos_necessarios / 60:.1f} h",
        delta=f"{taxa_ocupacao_medica:.0f}% da capacidade escalada",
        delta_color="inverse",
    )
    sc2.metric(
        "Ocupação Projetada de Leitos Críticos",
        f"{ocupacao_leitos_total_pct:.1f}%",
        delta=f"{total_criticos_turno:.1f} pac ESI 1–2 / turno",
        delta_color="inverse",
    )
    medicos_recomendados = int(np.ceil(minutos_medicos_necessarios / (6 * 60 * 0.85)))
    sc3.metric("Equipe Médica Recomendada", f"{medicos_recomendados} médicos")

    mcol1, mcol2 = st.columns(2)
    with mcol1:
        fig_multi_risk = px.bar(
            strata_summary,
            x="faixa_multimorbidade",
            y="taxa_criticos_pct",
            text=strata_summary["taxa_criticos_pct"].round(1).astype(str) + "%",
            color="taxa_criticos_pct",
            color_continuous_scale="OrRd",
            labels={
                "faixa_multimorbidade": "Faixa de Multimorbidade",
                "taxa_criticos_pct": "Pacientes Críticos ESI 1–2 (%)",
            },
            title="Escalada de Gravidade Crítica (ESI 1–2) por Carga de Comorbidades",
        )
        fig_multi_risk.update_layout(showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig_multi_risk, use_container_width=True)

    with mcol2:
        fig_bed_pressure = px.bar(
            strata_summary,
            x="faixa_multimorbidade",
            y="ocupacao_leitos_pct",
            text=strata_summary["ocupacao_leitos_pct"].round(1).astype(str) + "%",
            color="permanencia_media_min",
            color_continuous_scale="Blues",
            labels={
                "faixa_multimorbidade": "Faixa de Multimorbidade",
                "ocupacao_leitos_pct": "Consumo da Capacidade de Leitos (%)",
                "permanencia_media_min": "Permanência Média (min)",
            },
            title="Consumo de Capacidade de Leitos Críticos por Faixa de Multimorbidade",
        )
        st.plotly_chart(fig_bed_pressure, use_container_width=True)

    tabela_exibicao = strata_summary[[
        "faixa_multimorbidade",
        "pac_turno_estimados",
        "taxa_criticos_pct",
        "permanencia_media_min",
        "horas_leito_turno",
        "ocupacao_leitos_pct",
    ]].copy()
    tabela_exibicao.columns = [
        "Estrato de Multimorbidade",
        "Admissões / Turno",
        "Taxa ESI 1–2 (%)",
        "Permanência Média (min)",
        "Horas-Leito Consumidas",
        "Impacto nos Leitos (%)",
    ]
    st.dataframe(
        tabela_exibicao.style.format({
            "Admissões / Turno": "{:.1f}",
            "Taxa ESI 1–2 (%)": "{:.1f}%",
            "Permanência Média (min)": "{:.0f} min",
            "Horas-Leito Consumidas": "{:.1f} h",
            "Impacto nos Leitos (%)": "{:.1f}%",
        }),
        use_container_width=True,
        hide_index=True,
    )
    
# ==============================================================================
# MÓDULO 3: TRIAGEM EM LOTE & SUBMISSÃO
# ==============================================================================
elif pagina == "3. Triagem em Lote & Submissão":
    st.header("Processamento em Lote & Geração de `submission.csv`")
    st.markdown(
        f"Aplica automaticamente os limiares calibrados ativos na barra lateral "
        f"(`P(ESI 1) >= {thresh_esi1:.2f}` e `P(ESI 1 + ESI 2) >= {thresh_crit12:.2f}`)."
    )

    usar_local = st.checkbox("Usar `data/test.csv` e `data/chief_complaints.csv` do servidor", value=True)

    df_test = None
    if usar_local:
        test_path = DATA_DIR / "test.csv"
        if test_path.exists():
            df_test = load_merged_dataset("test")
            st.success(f"Base `test.csv` carregada: {len(df_test):,} registros.")
        else:
            st.warning("`data/test.csv` não encontrado no diretório local.")
    else:
        up_test = st.file_uploader("Upload test.csv", type=["csv"])
        up_comp = st.file_uploader("Upload chief_complaints.csv (opcional)", type=["csv"])
        up_hist = st.file_uploader("Upload patient_history.csv (opcional)", type=["csv"])

        if up_test is not None:
            df_test = pd.read_csv(up_test)

            if up_comp is not None:
                df_comp = pd.read_csv(up_comp)
                df_test = df_test.merge(df_comp, on="patient_id", how="left")
            else:
                df_test["chief_complaint_raw"] = "unknown"

            if up_hist is not None:
                df_hist = pd.read_csv(up_hist)
                overlap = [c for c in df_hist.columns if c in df_test.columns and c != "patient_id"]
                if overlap:
                    df_hist = df_hist.drop(columns=overlap)
                df_test = df_test.merge(df_hist, on="patient_id", how="left")

            for hx in metadata.get("hx_columns", []):
                if hx not in df_test.columns:
                    df_test[hx] = 0
                else:
                    df_test[hx] = df_test[hx].fillna(0)

    if df_test is not None and st.button("🚀 Executar Predição Calibrada em Lote", type="primary"):
        with st.spinner("Calculando probabilidades e aplicando limiares clínicos..."):
            probs_batch = pipeline.predict_proba(df_test)
            raw_preds = np.argmax(probs_batch, axis=1) + 1
            cal_preds = apply_clinical_thresholds(probs_batch, thresh_esi1, thresh_crit12) + 1

            sub = pd.DataFrame({
                "patient_id": df_test["patient_id"],
                "triage_acuity": cal_preds.astype(int),
            })

        escalonados = int(np.sum(cal_preds < raw_preds))
        st.info(
            f"🛡️ **{escalonados:,} pacientes** foram elevados para níveis de maior prioridade "
            f"(ESI 1 ou 2) pelos limiares anti-subtriagem."
        )

        resumo = sub["triage_acuity"].value_counts().sort_index().reset_index()
        resumo.columns = ["Nível ESI", "Quantidade de Pacientes"]
        st.dataframe(resumo, use_container_width=True, hide_index=True)

        csv_bytes = sub.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Baixar submission.csv",
            data=csv_bytes,
            file_name="submission.csv",
            mime="text/csv",
            type="primary",
        )