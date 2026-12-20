import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="AgriClass AI: Multi-Class Crop & SHAP Engine", layout="wide")

st.title("Multi-Class Crop Performance Classifier & SHAP Insights")
st.markdown("Classify harvest potential across **4 Agronomic Tiers**, rank the **best crops for your farm conditions**, and inspect **SHAP & Confusion Matrix diagnostics**.")

CLASS_NAMES = {
    0: "0: Low / Risk",
    1: "1: Moderate",
    2: "2: High Yield",
    3: "3: Bumper Harvest"
}

FEATURE_LABELS = [
    "Crop Variety", "Season", "State",
    "Farm Area", "Annual Rainfall", "Fertilizer / Ha", "Pesticide / Ha"
]

@st.cache_resource
def load_assets():
    model = joblib.load("multiclass_yield_model.pkl")
    cat_dtypes = joblib.load("category_dtypes.pkl")
    eval_artifacts = joblib.load("eval_artifacts.pkl")
    df = pd.read_csv("clean_multiclass_agri.csv")
    explainer = shap.TreeExplainer(model)
    return model, cat_dtypes, eval_artifacts, df, explainer

model, cat_dtypes, eval_artifacts, df, explainer = load_assets()

# Precompute Global SHAP importance once across the 500-row held-out test sample
@st.cache_data
def compute_global_shap(_explainer, X_sample):
    raw_shap = _explainer.shap_values(X_sample)
    # Handle SHAP >= 0.45 (samples, features, classes) vs older SHAP (list of 2D arrays)
    if isinstance(raw_shap, list):
        # Mean absolute SHAP value across samples and classes -> shape (n_features,)
        mean_abs = np.mean([np.abs(c).mean(axis=0) for c in raw_shap], axis=0)
        per_class_abs = np.array([np.abs(c).mean(axis=0) for c in raw_shap])  # (4, n_features)
    else:
        mean_abs = np.abs(raw_shap).mean(axis=(0, 2))
        per_class_abs = np.abs(raw_shap).mean(axis=0).T  # (4, n_features)
    return mean_abs, per_class_abs

global_mean_shap, per_class_shap = compute_global_shap(explainer, eval_artifacts["X_test_sample"])


# SIDEBAR: FARM & CLIMATE INPUTS

st.sidebar.header("1. Region & Crop Selection")
selected_state = st.sidebar.selectbox("State", sorted(df["State"].unique()))
selected_season = st.sidebar.selectbox("Season", sorted(df["Season"].unique()))

state_crops = sorted(df[df["State"] == selected_state]["Crop"].unique())
selected_crop = st.sidebar.selectbox("Evaluate Specific Crop", state_crops)

st.sidebar.header("2. Farm Resources & Weather")
area = st.sidebar.number_input("Cultivated Area (Hectares)", min_value=1.0, max_value=100000.0, value=100.0, step=10.0)
rainfall = st.sidebar.slider("Annual Rainfall (mm)", min_value=100.0, max_value=4000.0, value=1150.0, step=25.0)
fertilizer_total = st.sidebar.number_input("Total Fertilizer (kg)", min_value=0.0, max_value=5000000.0, value=15000.0, step=500.0)
pesticide_total = st.sidebar.number_input("Total Pesticide (kg)", min_value=0.0, max_value=100000.0, value=30.0, step=5.0)

fert_per_ha = fertilizer_total / area
pest_per_ha = pesticide_total / area


# CREATE MAIN NAVIGATION TABS

tab1, tab2 = st.tabs(["Crop Forecaster & Local SHAP", "Model Diagnostics (Confusion Matrix & Global SHAP)"])


# TAB 1: FARMER PREDICTION & LOCAL EXPLAINABILITY

with tab1:
    input_df = pd.DataFrame([{
        "Crop": selected_crop,
        "Season": selected_season,
        "State": selected_state,
        "Area": area,
        "Annual_Rainfall": rainfall,
        "Fertilizer_per_Ha": fert_per_ha,
        "Pesticide_per_Ha": pest_per_ha
    }])
    for col, dtype in cat_dtypes.items():
        input_df[col] = input_df[col].astype(dtype)

    probs = model.predict_proba(input_df)[0]
    pred_class = int(np.argmax(probs))
    pred_label = CLASS_NAMES[pred_class]
    pred_conf = probs[pred_class] * 100

    # Local SHAP values for this single user input

    raw_shap = explainer.shap_values(input_df)
    if isinstance(raw_shap, list):
        class_shap_values = raw_shap[pred_class][0]
    else:
        class_shap_values = raw_shap[0, :, pred_class]

    top_factor_idx = int(np.argmax(np.abs(class_shap_values)))
    top_factor_name = FEATURE_LABELS[top_factor_idx]
    top_factor_val = class_shap_values[top_factor_idx]
    sign = "+" if top_factor_val >= 0 else ""

    # Batch screen all crops in selected state

    screener_df = pd.DataFrame([{
        "Crop": c,
        "Season": selected_season,
        "State": selected_state,
        "Area": area,
        "Annual_Rainfall": rainfall,
        "Fertilizer_per_Ha": fert_per_ha,
        "Pesticide_per_Ha": pest_per_ha
    } for c in state_crops])
    for col, dtype in cat_dtypes.items():
        screener_df[col] = screener_df[col].astype(dtype)

    all_probs = model.predict_proba(screener_df)
    screener_df["Success_Prob (%)"] = ((all_probs[:, 2] + all_probs[:, 3]) * 100).round(1)
    screener_df["Predicted_Tier"] = [CLASS_NAMES[int(i)] for i in np.argmax(all_probs, axis=1)]
    top_recommended = screener_df.sort_values("Success_Prob (%)", ascending=False).reset_index(drop=True)

    # Top KPI Cards

    state_records = df[df["State"] == selected_state]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Predicted Tier ({selected_crop})", pred_label.split(": ")[1], f"{pred_conf:.1f}% Confidence")
    k2.metric(f"Total Crops Grown ({selected_state})", f"{state_records['Crop'].nunique()} Crops", f"{len(state_records):,} historical rows")
    k3.metric("Best Crop for Your Inputs", top_recommended.loc[0, "Crop"], f"{top_recommended.loc[0, 'Success_Prob (%)']:.1f}% High/Bumper Prob")
    k4.metric("Top Driving Factor (Local SHAP)", top_factor_name, f"{sign}{top_factor_val:.2f} log-odds")

    st.divider()

    col_left, col_right = st.columns([1, 1.2])
    with col_left:
        st.subheader(f"4-Tier Probability Distribution: {selected_crop}")
        prob_df = pd.DataFrame({
            "Performance Tier": [CLASS_NAMES[i] for i in range(4)],
            "Probability (%)": (probs * 100).round(1)
        })
        fig_prob = px.bar(
            prob_df, x="Probability (%)", y="Performance Tier", orientation="h",
            color="Performance Tier", color_discrete_sequence=["#E74C3C", "#F39C12", "#2ECC71", "#1E8449"]
        )
        fig_prob.update_layout(showlegend=False, xaxis_range=[0, 100], yaxis_title="")
        st.plotly_chart(fig_prob, use_container_width=True)

    with col_right:
        st.subheader(f"Local SHAP Drivers for '{pred_label.split(': ')[1]}'")
        shap_df = pd.DataFrame({
            "Factor": FEATURE_LABELS,
            "SHAP_Value": class_shap_values
        }).sort_values("SHAP_Value", key=abs, ascending=True)
        shap_df["Direction"] = np.where(shap_df["SHAP_Value"] >= 0, "Supports Tier (+)", "Opposes Tier (-)")
        fig_shap = px.bar(
            shap_df, x="SHAP_Value", y="Factor", color="Direction", orientation="h",
            color_discrete_map={"Supports Tier (+)": "#28B463", "Opposes Tier (-)": "#E74C3C"},
            labels={"SHAP_Value": "Log-Odds Contribution", "Factor": ""}
        )
        fig_shap.add_vline(x=0, line_width=1, line_color="gray")
        st.plotly_chart(fig_shap, use_container_width=True)

    st.subheader(f"Top 10 Crops Suited for Your Exact Inputs in {selected_state} ({selected_season})")
    st.dataframe(top_recommended[["Crop", "Predicted_Tier", "Success_Prob (%)"]].head(10), use_container_width=True, hide_index=True)


# TAB 2: MODEL DIAGNOSTICS & GLOBAL EXPLAINABILITY

with tab2:
    st.subheader("Held-Out Test Set Evaluation Metrics")
    
    # Evaluation KPI Cards

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Multi-Class Accuracy", f"{eval_artifacts['accuracy'] * 100:.2f}%", f"{eval_artifacts['test_size']:,} test samples")
    m2.metric("Macro F1-Score", f"{eval_artifacts['macro_f1']:.4f}", "Equal weight across 4 tiers")
    m3.metric("Weighted F1-Score", f"{eval_artifacts['weighted_f1']:.4f}", "Support-weighted F1")
    top_global_idx = int(np.argmax(global_mean_shap))
    m4.metric("#1 Global Driver (SHAP)", FEATURE_LABELS[top_global_idx], f"{global_mean_shap[top_global_idx]:.3f} mean |SHAP|")

    st.divider()

    diag_left, diag_right = st.columns([1, 1.15])

    with diag_left:
        st.subheader("Multi-Class Confusion Matrix")
        st.caption("Rows = Actual Historical Tier | Columns = LightGBM Predicted Tier")
        
        cm = eval_artifacts["confusion_matrix"]
        tier_labels = [CLASS_NAMES[i] for i in range(4)]
        
        # Toggle between raw counts and row-normalized recall percentages

        normalize_cm = st.checkbox("Normalize by True Class (Show Recall %)", value=True)
        if normalize_cm:
            cm_display = (cm.astype(float) / cm.sum(axis=1)[:, np.newaxis] * 100).round(1)
            text_template = "%{z:.1f}%"
            color_label = "Recall (%)"
        else:
            cm_display = cm
            text_template = "%{z:,}"
            color_label = "Sample Count"

        fig_cm = px.imshow(
            cm_display,
            x=tier_labels,
            y=tier_labels,
            color_continuous_scale="Blues",
            labels=dict(x="Predicted Tier", y="Actual Tier", color=color_label)
        )
        fig_cm.update_traces(text=cm_display, texttemplate=text_template, textfont_size=13)
        fig_cm.update_layout(height=450)
        st.plotly_chart(fig_cm, use_container_width=True)

    with diag_right:
        st.subheader("Global SHAP Feature Importance (Stacked by Tier)")
        st.caption("Mean absolute SHAP impact across 500 held-out test records showing which factors drive each harvest class.")
        
        # Build stacked horizontal bar chart breaking down SHAP importance per class
        
        global_df = pd.DataFrame({
            "Feature": FEATURE_LABELS,
            "Total_Impact": global_mean_shap,
            CLASS_NAMES[0]: per_class_shap[0],
            CLASS_NAMES[1]: per_class_shap[1],
            CLASS_NAMES[2]: per_class_shap[2],
            CLASS_NAMES[3]: per_class_shap[3],
        }).sort_values("Total_Impact", ascending=True)

        fig_global = go.Figure()
        colors = ["#E74C3C", "#F39C12", "#2ECC71", "#1E8449"]
        for idx in range(4):
            cname = CLASS_NAMES[idx]
            fig_global.add_trace(go.Bar(
                y=global_df["Feature"],
                x=global_df[cname],
                name=cname,
                orientation="h",
                marker_color=colors[idx]
            ))

        fig_global.update_layout(
            barmode="stack",
            xaxis_title="Mean |SHAP Value| (Average Impact on Model Log-Odds)",
            yaxis_title="",
            legend_title="Harvest Tier",
            height=450
        )
        st.plotly_chart(fig_global, use_container_width=True)
