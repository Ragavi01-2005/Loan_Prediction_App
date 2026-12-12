from pathlib import Path
import json

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import prepare_input, clean_dataset

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "loan_approval_dataset.csv"
MODEL_PATH = ROOT / "model" / "loan_model.joblib"
METRICS_PATH = ROOT / "model" / "metrics.json"

CIBIL_THRESHOLD = 650
GREEN, RED, BLUE = "#15803d", "#dc2626", "#1d4ed8"


def cibil_band(score: int) -> str:
    if score >= 750:
        return "Excellent"
    if score >= 700:
        return "Good"
    if score >= 650:
        return "Fair"
    return "Below Threshold"


def format_inr(amount: float) -> str:
    if abs(amount) >= 1e7:
        return f"₹{amount / 1e7:.2f} Cr"
    if abs(amount) >= 1e5:
        return f"₹{amount / 1e5:.1f} L"
    return f"₹{amount:,.0f}"


st.set_page_config(
    page_title="Loan Prediction App",
    page_icon="🏦",
    layout="wide",
)

# =====================================================================
#  STYLING: clean editorial financial workbench
# =====================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg-app: #f8fafc;
    --bg-card: #ffffff;
    --bg-subtle: #f1f5f9;
    --border: #e2e8f0;
    --text-main: #0f172a;
    --text-muted: #475569;
    --text-soft: #64748b;
    --primary: #0f172a;
    --primary-hover: #1e293b;
}

.stApp {
    background-color: var(--bg-app);
    color: var(--text-main);
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

[data-testid="stHeader"] {
    background: rgba(248, 250, 252, 0.85);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
}

.block-container {
    padding-top: 2rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1240px;
}

/* ---------- Header Banner ---------- */
.topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 22px 28px;
    margin-bottom: 20px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.topbar h1 {
    margin: 0;
    font-size: 1.65rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--text-main);
}
.topbar p {
    margin: 4px 0 0;
    font-size: 0.94rem;
    color: var(--text-muted);
}
.model-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 500;
    color: var(--text-main);
    background: var(--bg-subtle);
    border: 1px solid var(--border);
    padding: 6px 12px;
    border-radius: 999px;
    white-space: nowrap;
}

/* ---------- Cards & Form ---------- */
.card, [data-testid="stForm"] {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.card {
    padding: 18px 22px;
    margin-bottom: 16px;
}
[data-testid="stForm"] {
    padding: 22px 24px;
}

.section-title {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-soft);
    margin-bottom: 12px;
}

.insight {
    padding: 18px 20px;
}
.insight .big {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.85rem;
    font-weight: 700;
    color: var(--text-main);
    letter-spacing: -0.02em;
}
.insight .lbl {
    color: var(--text-muted);
    font-size: 0.88rem;
    margin-top: 4px;
}

/* ---------- Metrics ---------- */
div[data-testid="stMetric"] {
    background: var(--bg-card);
    border: 1px solid var(--border);
    padding: 14px 16px;
    border-radius: 12px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
div[data-testid="stMetricLabel"] > div {
    color: var(--text-muted);
    font-size: 0.82rem;
    font-weight: 500;
}
div[data-testid="stMetricValue"] > div {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.45rem;
    font-weight: 600;
    color: var(--text-main);
}

/* ---------- Tabs ---------- */
div[data-testid="stTabs"] [data-baseweb="tab-list"] {
    gap: 24px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 18px;
}
button[data-baseweb="tab"] {
    font-size: 0.94rem;
    font-weight: 600;
    color: var(--text-muted);
    padding: 10px 4px;
    background: transparent !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--text-main) !important;
    border-bottom: 2px solid var(--primary) !important;
}

/* ---------- Decision Banners ---------- */
.result-ok, .result-no {
    padding: 20px 24px;
    border-radius: 14px;
    margin-bottom: 16px;
    border: 1px solid;
}
.result-ok {
    background: #f0fdf4;
    border-color: #bbf7d0;
    color: #14532d;
}
.result-no {
    background: #fef2f2;
    border-color: #fecaca;
    color: #7f1d1d;
}
.result-kicker {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    opacity: 0.8;
    margin-bottom: 4px;
}
.result-ok .t, .result-no .t {
    font-size: 1.45rem;
    font-weight: 700;
    letter-spacing: -0.02em;
}
.result-ok .s, .result-no .s {
    font-size: 0.92rem;
    margin-top: 4px;
    opacity: 0.92;
}

/* ---------- CIBIL Meter ---------- */
.cibil-wrap {
    margin: 6px 0 16px;
}
.cibil-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-size: 0.9rem;
    margin-bottom: 10px;
}
.cibil-score-mono {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
}
.cibil-bar {
    height: 10px;
    border-radius: 999px;
    position: relative;
    background: linear-gradient(90deg, #dc2626 0%, #f59e0b 45%, #eab308 65%, #16a34a 100%);
}
.cibil-marker {
    position: absolute;
    top: -5px;
    width: 6px;
    height: 20px;
    border-radius: 3px;
    background: var(--text-main);
    border: 2px solid #ffffff;
    transform: translateX(-50%);
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.35);
}
.cibil-scale {
    display: flex;
    justify-content: space-between;
    color: var(--text-soft);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    margin-top: 6px;
}

/* ---------- Primary Button ---------- */
div.stButton > button[kind="primary"], div[data-testid="stFormSubmitButton"] > button {
    background: var(--primary);
    color: #ffffff;
    border: 1px solid var(--primary);
    border-radius: 10px;
    font-weight: 600;
    padding: 10px 18px;
    font-size: 0.95rem;
    transition: background-color 0.15s ease;
}
div.stButton > button[kind="primary"]:hover, div[data-testid="stFormSubmitButton"] > button:hover {
    background: var(--primary-hover);
    border-color: var(--primary-hover);
}

.footer {
    text-align: center;
    color: var(--text-soft);
    margin: 32px 0 8px;
    padding-top: 16px;
    border-top: 1px solid var(--border);
    font-size: 0.85rem;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():
    return clean_dataset(pd.read_csv(DATA_PATH))


def load_metrics():
    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def style_fig(fig, height=None):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=46, b=16, l=16, r=16),
        font=dict(family="Plus Jakarta Sans, sans-serif", size=12, color="#334155"),
    )
    if height:
        fig.update_layout(height=height)
    return fig


if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    st.error("Trained model artifacts were not found. Run `python train_model.py` first.")
    st.stop()

model = load_model()
metrics = load_metrics()
data = load_dataset()

st.markdown(f"""
<div class="topbar">
    <div>
        <h1>Loan Prediction App</h1>
        <p></p>
    </div>
    <div class="model-pill">Model: {metrics["selected_model"]}</div>
</div>
""", unsafe_allow_html=True)

tab_dash, tab_pred, tab_an, tab_data = st.tabs([
    "Dashboard",
    "Predict Eligibility",
    "Model Analytics",
    "Dataset Explorer",
])

# ---------------------------------------------------------------- Dashboard
with tab_dash:
    approved_n = int((data["loan_status"] == "Approved").sum())
    rejected_n = int((data["loan_status"] == "Rejected").sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Applications", f"{len(data):,}")
    c2.metric("Approved", f"{approved_n:,}")
    c3.metric("Rejected", f"{rejected_n:,}")
    c4.metric("Selected Model", metrics["selected_model"])

    st.write("")
    i1, i2, i3 = st.columns(3)
    avg_ok = data.loc[data["loan_status"] == "Approved", "cibil_score"].mean()
    avg_no = data.loc[data["loan_status"] == "Rejected", "cibil_score"].mean()
    i1.markdown(
        f'<div class="card insight"><div class="big">{approved_n / len(data):.1%}</div>'
        f'<div class="lbl">Historical approval rate</div></div>',
        unsafe_allow_html=True,
    )
    i2.markdown(
        f'<div class="card insight"><div class="big">{avg_ok:.0f}</div>'
        f'<div class="lbl">Mean CIBIL score (Approved)</div></div>',
        unsafe_allow_html=True,
    )
    i3.markdown(
        f'<div class="card insight"><div class="big">{avg_no:.0f}</div>'
        f'<div class="lbl">Mean CIBIL score (Rejected)</div></div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns(2, gap="medium")
    colors = {"Approved": GREEN, "Rejected": RED}
    with left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        counts = data["loan_status"].value_counts().rename_axis("Status").reset_index(name="Applications")
        fig = px.pie(
            counts, names="Status", values="Applications", hole=0.58,
            title="Application outcomes", color="Status", color_discrete_map=colors
        )
        fig.update_traces(textinfo="percent+label", textposition="outside")
        st.plotly_chart(style_fig(fig, 330), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        fig = px.histogram(
            data, x="cibil_score", color="loan_status", nbins=25, barmode="overlay",
            opacity=0.72, title="CIBIL score distribution by outcome", color_discrete_map=colors
        )
        fig.update_xaxes(showgrid=False, linecolor="#cbd5e1")
        fig.update_yaxes(gridcolor="#f1f5f9")
        st.plotly_chart(style_fig(fig, 330), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # st.markdown(
    #     '<div class="card"><div class="section-title">Scope & Disclaimer</div>'
    #     'This application estimates loan eligibility from applicant demographics, income, asset holdings, '
    #     'and CIBIL score using a trained classification model. Built for academic and analytical '
    #     'demonstration rather than real-world credit underwriting.</div>',
    #     unsafe_allow_html=True,
    # )

# ------------------------------------------------------------------ Predict
with tab_pred:
    with st.form("loan_form"):
        st.markdown('<div class="section-title">Applicant & Income Details</div>', unsafe_allow_html=True)
        a, b, c = st.columns(3)
        with a:
            dependents = st.number_input("Number of dependents", 0, 5, 1, step=1)
            education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        with b:
            self_employed = st.selectbox("Self-employed", ["No", "Yes"])
            income = st.number_input("Annual income (₹)", min_value=100000, max_value=9900000, value=5000000, step=50000)
        with c:
            cibil = st.slider("CIBIL score", 300, 900, 700)
            term = st.selectbox("Loan term (years)", [2, 4, 6, 8, 10, 12, 14, 16, 18, 20], index=4)

        st.divider()
        st.markdown('<div class="section-title">Loan & Asset Valuation</div>', unsafe_allow_html=True)
        d, e, f = st.columns(3)
        with d:
            loan_amount = st.number_input("Loan amount (₹)", min_value=50000, max_value=39500000, value=10000000, step=50000)
            residential = st.number_input("Residential assets value (₹)", 0, 29100000, 5000000, step=100000)
        with e:
            commercial = st.number_input("Commercial assets value (₹)", 0, 19400000, 3000000, step=100000)
            luxury = st.number_input("Luxury assets value (₹)", 300000, 39200000, 10000000, step=100000)
        with f:
            bank_assets = st.number_input("Bank assets value (₹)", 0, 14700000, 3000000, step=100000)
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            submitted = st.form_submit_button("Predict approval", type="primary", use_container_width=True)

    if submitted:
        applicant = {
            "no_of_dependents": int(dependents),
            "education": education,
            "self_employed": self_employed,
            "income_annum": int(income),
            "loan_amount": int(loan_amount),
            "loan_term": int(term),
            "cibil_score": int(cibil),
            "residential_assets_value": int(residential),
            "commercial_assets_value": int(commercial),
            "luxury_assets_value": int(luxury),
            "bank_asset_value": int(bank_assets),
        }
        X_new = prepare_input(applicant)
        prediction = model.predict(X_new)[0]
        probabilities = model.predict_proba(X_new)[0]
        classes = list(model.named_steps["classifier"].classes_)
        prob = float(probabilities[classes.index("Approved")])

        st.write("")
        if income < 200000 or loan_amount < 300000:
            st.warning("Income or loan amount is below the typical training range; treat the estimate with caution.")

        res_left, res_right = st.columns([1.1, 1], gap="large")

        total_assets = residential + commercial + luxury + bank_assets
        emi = loan_amount / (term * 12)            # simple monthly EMI (no interest)
        eti = emi / (income / 12)                  # EMI-to-income ratio

        with res_left:
            if prediction == "Approved":
                st.markdown(
                    f'<div class="result-ok"><div class="result-kicker">Model Prediction</div>'
                    f'<div class="t">Likely Approved</div>'
                    f'<div class="s">Estimated approval probability: <strong>{prob:.1%}</strong></div></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="result-no"><div class="result-kicker">Model Prediction</div>'
                    f'<div class="t">Likely Rejected</div>'
                    f'<div class="s">Estimated approval probability: <strong>{prob:.1%}</strong></div></div>',
                    unsafe_allow_html=True,
                )

            pos = (cibil - 300) / 600 * 100
            st.markdown(
                f'<div class="card cibil-wrap">'
                f'<div class="cibil-header"><span>CIBIL Credit Band</span>'
                f'<span class="cibil-score-mono">{cibil} · {cibil_band(cibil)}</span></div>'
                f'<div class="cibil-bar"><div class="cibil-marker" style="left:{pos:.1f}%"></div></div>'
                f'<div class="cibil-scale"><span>300</span><span>500</span><span>650</span>'
                f'<span>750</span><span>900</span></div></div>',
                unsafe_allow_html=True,
            )

            m1, m2 = st.columns(2)
            m1.metric("EMI-to-income (ETI)", f"{eti:.0%}")
            m2.metric("Est. EMI / month", f"₹{emi:,.0f}")
            m3, m4 = st.columns(2)
            m3.metric("Total assets", format_inr(total_assets))
            m4.metric("Loan term", f"{term} yrs")

        with res_right:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={"suffix": "%", "font": {"family": "JetBrains Mono, monospace", "size": 36}},
                title={"text": "Approval probability", "font": {"size": 15}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94a3b8"},
                    "bar": {"color": BLUE, "thickness": 0.28},
                    "bgcolor": "#f8fafc",
                    "borderwidth": 1,
                    "bordercolor": "#e2e8f0",
                    "steps": [
                        {"range": [0, 40], "color": "#fee2e2"},
                        {"range": [40, 60], "color": "#fef9c3"},
                        {"range": [60, 100], "color": "#dcfce7"},
                    ],
                },
            ))
            st.plotly_chart(style_fig(fig, 285), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

            tips = []
            if cibil < CIBIL_THRESHOLD:
                tips.append(f"CIBIL score is below {CIBIL_THRESHOLD}. Timely repayments and lower credit utilization can strengthen the profile.")
            if eti > 0.4:
                tips.append("EMI-to-income (ETI) exceeds 40%. Lowering the loan amount or extending tenure reduces monthly burden.")
            if not tips:
                tips.append("CIBIL score and EMI-to-income ratio are within standard comfortable ranges.")
            st.info("**Key observations**\n\n" + "\n".join(f"- {t}" for t in tips))

        st.caption("Model estimate generated from historical training data; not a lending commitment or official credit decision.")
    else:
        st.markdown(
            '<div class="card">Enter applicant and asset details above, then select <b>Predict approval</b> to view the score breakdown.</div>',
            unsafe_allow_html=True,
        )

# --------------------------------------------------------- Model Analytics
with tab_an:
    rows = []
    for name, values in metrics["models"].items():
        rows.append({
            "Model": name,
            "CV ROC-AUC": values["cv_roc_auc_mean"],
            "Test Accuracy": values["test_accuracy"],
            "Test Precision": values["test_precision_approved"],
            "Test Recall": values["test_recall_approved"],
            "Test F1": values["test_f1_approved"],
            "Test ROC-AUC": values["test_roc_auc"],
        })
    comparison = pd.DataFrame(rows).sort_values("CV ROC-AUC", ascending=False)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown(f'<div class="section-title">Selected Model: {metrics["selected_model"]}</div>', unsafe_allow_html=True)
    st.dataframe(comparison, use_container_width=True, hide_index=True)
    st.caption("Model selection is based on mean 5-fold cross-validation ROC-AUC on the training split.")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    cm = metrics["models"][metrics["selected_model"]]["confusion_matrix"]
    fig = go.Figure(go.Heatmap(
        z=cm,
        x=["Pred: Rejected", "Pred: Approved"],
        y=["Actual: Rejected", "Actual: Approved"],
        text=cm,
        texttemplate="%{text}",
        textfont={"family": "JetBrains Mono, monospace", "size": 15},
        colorscale="Blues",
        showscale=False,
    ))
    fig.update_layout(title="Confusion matrix (test set)")
    st.plotly_chart(style_fig(fig, 360), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# -------------------------------------------------------- Dataset Explorer
with tab_data:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    search = st.text_input("Search records", placeholder="Filter by education, loan status, or any field")
    filtered = data.copy()
    if search.strip():
        mask = filtered.astype(str).apply(
            lambda col: col.str.contains(search.strip(), case=False, na=False)
        ).any(axis=1)
        filtered = filtered[mask]

    st.caption(f"Showing {len(filtered):,} of {len(data):,} records")
    st.dataframe(filtered, use_container_width=True, height=430, hide_index=True)
    st.download_button(
        "Download dataset as CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="loan_approval_dataset.csv",
        mime="text/csv",
    )

    with st.expander("Dataset quality notes"):
        st.write(f"Missing values: {int(data.isna().sum().sum())}")
        st.write(f"Duplicate rows: {int(data.duplicated().sum())}")
        if "residential_assets_value" in data.columns:
            neg = int((data["residential_assets_value"] < 0).sum())
            st.write(f"Negative residential asset values: {neg}.")
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="footer">Loan Approval Predictor · Python, scikit-learn, Plotly & Streamlit · Academic demonstration</div>',
    unsafe_allow_html=True,
)