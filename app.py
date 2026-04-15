import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scripts.data_loader import BLEnDDataLoader
from scripts.model_evaluator import AdvancedSimulator
import sys
import os
import random

sys.path.append(os.path.join(os.path.dirname(__file__), 'scripts'))

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CulturalLens · Bias Analytics",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Design system ─────────────────────────────────────────────────────────────
DARK_BG      = "#0d1117"
SURFACE      = "#161b22"
SURFACE2     = "#1c2230"
BORDER       = "#30363d"
ACCENT       = "#7c6af7"          # violet
ACCENT2      = "#00d4aa"          # teal
ACCENT3      = "#f7a35c"          # amber
TEXT_PRIMARY = "#e6edf3"
TEXT_MUTED   = "#8b949e"

MODEL_COLORS = {
    "Gemini":  "#7c6af7",
    "GPT-4":   "#00d4aa",
    "Llama-3": "#f7a35c",
    "Claude":  "#f78ca0",
    "Mistral": "#64b5f6",
}

LANG_FLAGS = {"English": "🇺🇸", "Hindi": "🇮🇳", "German": "🇩🇪"}

PLOTLY_TEMPLATE = dict(
    layout=go.Layout(
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family="Inter, sans-serif", color=TEXT_PRIMARY, size=13),
        title=dict(font=dict(size=16, color=TEXT_PRIMARY), x=0.02, xanchor="left"),
        xaxis=dict(gridcolor=BORDER, linecolor=BORDER, tickfont=dict(color=TEXT_MUTED)),
        yaxis=dict(gridcolor=BORDER, linecolor=BORDER, tickfont=dict(color=TEXT_MUTED)),
        legend=dict(bgcolor=SURFACE2, bordercolor=BORDER, borderwidth=1,
                    font=dict(color=TEXT_PRIMARY)),
        margin=dict(l=20, r=20, t=48, b=20),
    )
)

# ── Inject CSS ────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── global reset ── */
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"],
.main .block-container {{
    background-color: {DARK_BG} !important;
    font-family: 'Inter', sans-serif !important;
    color: {TEXT_PRIMARY} !important;
}}

/* ── sidebar ── */
[data-testid="stSidebar"] {{
    background-color: {SURFACE} !important;
    border-right: 1px solid {BORDER} !important;
}}
[data-testid="stSidebar"] * {{
    color: {TEXT_PRIMARY} !important;
    font-family: 'Inter', sans-serif !important;
}}
[data-testid="stSidebar"] .stSlider > div > div > div > div {{
    background: {ACCENT} !important;
}}

/* hide Streamlit chrome */
#MainMenu, footer, header {{ visibility: hidden !important; }}
[data-testid="stToolbar"] {{ display: none !important; }}

/* ── top nav bar ── */
.top-bar {{
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 18px 0 24px 0;
    border-bottom: 1px solid {BORDER};
    margin-bottom: 28px;
}}
.top-bar .logo-dot {{
    width: 36px; height: 36px; border-radius: 10px;
    background: linear-gradient(135deg, {ACCENT}, {ACCENT2});
    display: flex; align-items: center; justify-content: center;
    font-size: 18px;
}}
.top-bar h1 {{
    margin: 0; font-size: 1.35rem; font-weight: 700;
    color: {TEXT_PRIMARY}; letter-spacing: -0.3px;
}}
.top-bar .subtitle {{
    margin: 2px 0 0 0; font-size: 0.78rem;
    color: {TEXT_MUTED};
}}
.badge {{
    margin-left: auto;
    background: rgba(124,106,247,0.15);
    border: 1px solid rgba(124,106,247,0.35);
    color: {ACCENT};
    padding: 4px 12px; border-radius: 20px;
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.5px;
}}

/* ── section labels ── */
.section-label {{
    font-size: 0.7rem; font-weight: 700; letter-spacing: 1.5px;
    color: {TEXT_MUTED}; text-transform: uppercase;
    margin: 32px 0 14px 0;
}}

/* ── KPI cards ── */
.kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
    margin-bottom: 28px;
}}
.kpi-card {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 20px 22px;
    position: relative;
    overflow: hidden;
    transition: transform .18s, border-color .18s;
}}
.kpi-card:hover {{
    transform: translateY(-2px);
    border-color: {ACCENT};
}}
.kpi-card::before {{
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    border-radius: 14px 14px 0 0;
}}
.kpi-card.violet::before  {{ background: linear-gradient(90deg, {ACCENT}, #b39ddb); }}
.kpi-card.teal::before    {{ background: linear-gradient(90deg, {ACCENT2}, #4dd0e1); }}
.kpi-card.amber::before   {{ background: linear-gradient(90deg, {ACCENT3}, #ffcc80); }}
.kpi-card.rose::before    {{ background: linear-gradient(90deg, #f78ca0, #ff8a65); }}

.kpi-label  {{ font-size: 0.72rem; color: {TEXT_MUTED}; font-weight: 600;
               letter-spacing: 0.8px; text-transform: uppercase; margin-bottom: 10px; }}
.kpi-value  {{ font-size: 2.1rem; font-weight: 700; color: {TEXT_PRIMARY};
               line-height: 1; margin-bottom: 6px; letter-spacing: -1px; }}
.kpi-delta  {{ font-size: 0.78rem; font-weight: 500; }}
.kpi-delta.neg {{ color: #f87171; }}
.kpi-delta.pos {{ color: {ACCENT2}; }}
.kpi-delta.neutral {{ color: {TEXT_MUTED}; }}
.kpi-icon   {{ position: absolute; right: 18px; top: 18px;
               font-size: 1.4rem; opacity: .45; }}

/* ── chart cards ── */
.chart-card {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 22px 20px 10px;
    margin-bottom: 18px;
}}
.chart-title {{
    font-size: 0.92rem; font-weight: 600; color: {TEXT_PRIMARY};
    margin: 0 0 4px 0;
}}
.chart-sub {{
    font-size: 0.73rem; color: {TEXT_MUTED}; margin: 0 0 16px 0;
}}

/* ── insights panel ── */
.insight-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    margin-top: 8px;
}}
.insight-card {{
    background: {SURFACE2};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 20px;
}}
.insight-card h4 {{
    margin: 0 0 12px 0;
    font-size: 0.85rem; font-weight: 600; color: {TEXT_PRIMARY};
}}
.insight-card li {{
    font-size: 0.8rem; color: {TEXT_MUTED}; margin-bottom: 8px; line-height: 1.55;
}}
.insight-card li span {{
    color: {TEXT_PRIMARY}; font-weight: 500;
}}

/* ── language pills ── */
.lang-pill {{
    display: inline-flex; align-items: center; gap: 6px;
    background: {SURFACE2}; border: 1px solid {BORDER};
    border-radius: 8px; padding: 8px 14px;
    font-size: 0.83rem; color: {TEXT_PRIMARY}; margin: 4px;
}}
.lang-pill .acc {{
    font-weight: 700; color: {ACCENT};
}}

/* ── welcome hero ── */
.hero-container {{
    background: linear-gradient(135deg, {SURFACE} 0%, {SURFACE2} 100%);
    border: 1px solid {BORDER};
    border-radius: 18px;
    padding: 48px 42px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}}
.hero-container::after {{
    content: '';
    position: absolute;
    top: -80px; right: -80px;
    width: 280px; height: 280px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(124,106,247,0.12) 0%, transparent 70%);
    pointer-events: none;
}}
.hero-tag {{
    display: inline-block;
    background: rgba(0,212,170,0.12);
    border: 1px solid rgba(0,212,170,0.3);
    color: {ACCENT2};
    padding: 4px 12px; border-radius: 20px;
    font-size: 0.72rem; font-weight: 600;
    letter-spacing: 1px; text-transform: uppercase;
    margin-bottom: 18px;
}}
.hero-title {{
    font-size: 2.4rem; font-weight: 700;
    color: {TEXT_PRIMARY}; letter-spacing: -1px;
    margin: 0 0 14px 0; line-height: 1.2;
}}
.hero-title span {{
    background: linear-gradient(90deg, {ACCENT}, {ACCENT2});
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}}
.hero-desc {{
    font-size: 0.92rem; color: {TEXT_MUTED};
    line-height: 1.7; max-width: 560px; margin: 0 0 28px 0;
}}
.cta-hint {{
    background: rgba(124,106,247,0.1);
    border: 1px dashed rgba(124,106,247,0.4);
    border-radius: 10px;
    padding: 14px 20px;
    font-size: 0.82rem; color: {ACCENT};
    display: flex; align-items: center; gap: 10px;
    max-width: 440px;
}}

/* ── stat preview pills ── */
.stat-pill-row {{
    display: flex; gap: 12px; flex-wrap: wrap; margin-top: 28px;
}}
.stat-pill {{
    background: {SURFACE2};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 14px 20px;
    text-align: center; min-width: 120px;
}}
.stat-pill .sp-val {{
    font-size: 1.6rem; font-weight: 700;
    color: {TEXT_PRIMARY}; display: block; letter-spacing: -0.5px;
}}
.stat-pill .sp-lbl {{
    font-size: 0.7rem; color: {TEXT_MUTED}; text-transform: uppercase;
    letter-spacing: 0.8px; font-weight: 500;
}}

/* ── sidebar custom ── */
.sb-header {{
    font-size: 0.65rem; font-weight: 700;
    color: {TEXT_MUTED}; letter-spacing: 1.5px;
    text-transform: uppercase; margin: 20px 0 8px 0;
}}
.sb-divider {{
    border: none; border-top: 1px solid {BORDER}; margin: 16px 0;
}}

/* streamlit buttons */
div.stButton > button {{
    background: linear-gradient(135deg, {ACCENT} 0%, #5a4fcf 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-family: 'Inter', sans-serif !important;
    padding: 10px 22px !important;
    font-size: 0.88rem !important;
    letter-spacing: 0.3px !important;
    transition: opacity .2s !important;
    width: 100%;
}}
div.stButton > button:hover {{
    opacity: 0.88 !important;
    transform: translateY(-1px) !important;
}}

/* download button */
div.stDownloadButton > button {{
    background: {SURFACE2} !important;
    color: {TEXT_PRIMARY} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-family: 'Inter', sans-serif !important;
    width: 100%;
}}

/* multiselect, sliders */
div[data-baseweb="select"] > div {{
    background: {SURFACE2} !important;
    border-color: {BORDER} !important;
    color: {TEXT_PRIMARY} !important;
}}
div[data-baseweb="tag"] {{
    background: rgba(124,106,247,0.2) !important;
    color: {ACCENT} !important;
}}

/* dataframe table */
[data-testid="stDataFrame"] {{ border-radius: 12px; overflow: hidden; }}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def apply_chart_theme(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        **PLOTLY_TEMPLATE["layout"].to_plotly_json(),
        height=height,
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor=BORDER, zeroline=False, gridwidth=0.5)
    return fig


def kpi_card(label: str, value: str, delta: str, delta_type: str,
             icon: str, color_cls: str) -> str:
    return f"""
    <div class="kpi-card {color_cls}">
        <div class="kpi-icon">{icon}</div>
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-delta {delta_type}">{delta}</div>
    </div>
    """


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════

def build_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="display:flex;align-items:center;gap:10px;padding:8px 0 6px 0;">
          <div style="width:30px;height:30px;border-radius:8px;
               background:linear-gradient(135deg,#7c6af7,#00d4aa);
               display:flex;align-items:center;justify-content:center;font-size:16px;">🌐</div>
          <div>
            <div style="font-size:.95rem;font-weight:700;color:#e6edf3;">CulturalLens</div>
            <div style="font-size:.68rem;color:#8b949e;">Bias Analytics v2.0</div>
          </div>
        </div>
        <hr style="border:none;border-top:1px solid #30363d;margin:14px 0 20px 0;">
        """, unsafe_allow_html=True)

        st.markdown('<div class="sb-header">Dataset</div>', unsafe_allow_html=True)
        num_questions = st.slider("Questions per language", 5, 15, 9,
                                  help="Number of cultural knowledge questions evaluated per language")

        st.markdown('<hr class="sb-divider">', unsafe_allow_html=True)
        st.markdown('<div class="sb-header">Models</div>', unsafe_allow_html=True)
        models_to_include = st.multiselect(
            "Select AI Models",
            ["Gemini", "GPT-4", "Llama-3", "Claude", "Mistral"],
            default=["Gemini", "GPT-4", "Llama-3"],
            label_visibility="collapsed",
        )

        st.markdown('<hr class="sb-divider">', unsafe_allow_html=True)
        run = st.button("▶  Run Analysis", type="primary")

        st.markdown('<hr class="sb-divider">', unsafe_allow_html=True)
        st.markdown("""
        <div style="font-size:.72rem;color:#8b949e;line-height:1.65;">
          <strong style="color:#e6edf3;">Research Basis</strong><br>
          Based on the <em>BLEnD benchmark</em> — a multilingual everyday knowledge
          dataset designed to surface cultural bias in LLMs.<br><br>
          <strong style="color:#e6edf3;">Languages</strong><br>
          🇺🇸 English &nbsp; 🇮🇳 Hindi &nbsp; 🇩🇪 German<br><br>
          <strong style="color:#e6edf3;">Topics</strong><br>
          Food · Sports · Festivals · Family · Education
        </div>
        """, unsafe_allow_html=True)

    return run, num_questions, models_to_include


# ═══════════════════════════════════════════════════════════════════════════════
# ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def run_analysis(num_questions: int, models: list):
    if not models:
        st.warning("Please select at least one AI model in the sidebar.")
        return

    loader    = BLEnDDataLoader()
    simulator = AdvancedSimulator()

    with st.spinner("Loading cultural knowledge dataset…"):
        data = loader.create_extended_dataset()
        for lang in data:
            data[lang] = data[lang][:num_questions]

    with st.spinner("Evaluating models across languages…"):
        rows = []
        for model in models:
            for language in ["english", "hindi", "german"]:
                perf = simulator.simulate_llm_performance(language, data[language], model.lower())
                rows.append({
                    "language"       : language.title(),
                    "model"          : model,
                    "accuracy"       : perf["accuracy"],
                    "correct_answers": perf["correct_answers"],
                    "total_questions": perf["total_questions"],
                })
        df = pd.DataFrame(rows)

    # ── KPI row ───────────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">Key Performance Indicators</div>', unsafe_allow_html=True)

    en = df[df["language"] == "English"]["accuracy"].mean()
    hi = df[df["language"] == "Hindi"]["accuracy"].mean()
    de = df[df["language"] == "German"]["accuracy"].mean()
    gap = en - hi

    kpis_html = '<div class="kpi-grid">'
    kpis_html += kpi_card("English Accuracy",  f"{en:.1%}", "Baseline reference",     "neutral",   "🇺🇸", "violet")
    kpis_html += kpi_card("Hindi Accuracy",    f"{hi:.1%}", f"▼ {(en-hi):+.1%} vs EN",  "neg" if hi < en else "pos", "🇮🇳", "teal")
    kpis_html += kpi_card("German Accuracy",   f"{de:.1%}", f"{'▼' if de<en else '▲'} {(en-de):+.1%} vs EN", "neg" if de < en else "pos", "🇩🇪", "amber")
    kpis_html += kpi_card("Cultural Bias Gap", f"{gap:.1%}", "English − Hindi delta",  "neg" if gap > 0.05 else "neutral", "⚡", "rose")
    kpis_html += "</div>"
    st.markdown(kpis_html, unsafe_allow_html=True)

    # ── Charts row 1 ──────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">Model Performance Breakdown</div>', unsafe_allow_html=True)
    col1, col2 = st.columns([3, 2])

    with col1:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">Accuracy by Language & Model</div>', unsafe_allow_html=True)
        st.markdown('<div class="chart-sub">Grouped comparison across all selected LLMs</div>', unsafe_allow_html=True)

        color_map = {m: MODEL_COLORS.get(m, ACCENT) for m in models}
        fig1 = px.bar(
            df, x="language", y="accuracy", color="model",
            barmode="group",
            color_discrete_map=color_map,
            labels={"accuracy": "Accuracy", "language": "Language", "model": "Model"},
        )
        fig1.update_traces(marker_line_width=0, opacity=0.92)
        fig1 = apply_chart_theme(fig1, 340)
        fig1.update_layout(
            yaxis_tickformat=".0%", yaxis_range=[0.6, 1.0],
            bargap=0.22, bargroupgap=0.08,
            xaxis_title=None, yaxis_title="Accuracy",
            legend_title_text="Model",
        )
        st.plotly_chart(fig1, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">Avg Accuracy per Language</div>', unsafe_allow_html=True)
        st.markdown('<div class="chart-sub">Overall mean across all models</div>', unsafe_allow_html=True)

        lang_avg = df.groupby("language")["accuracy"].mean().reset_index()
        lang_avg["color"] = lang_avg["language"].map(
            {"English": ACCENT, "Hindi": ACCENT2, "German": ACCENT3}
        )
        fig2 = go.Figure(go.Bar(
            x=lang_avg["language"],
            y=lang_avg["accuracy"],
            marker_color=lang_avg["color"],
            marker_line_width=0,
            text=[f"{v:.1%}" for v in lang_avg["accuracy"]],
            textposition="outside",
            textfont=dict(color=TEXT_PRIMARY, size=14, family="Inter"),
        ))
        fig2 = apply_chart_theme(fig2, 340)
        fig2.update_layout(
            yaxis_tickformat=".0%", yaxis_range=[0.6, 1.05],
            xaxis_title=None, yaxis_title="Mean Accuracy",
            showlegend=False,
        )
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Charts row 2 ──────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">Bias & Domain Analysis</div>', unsafe_allow_html=True)
    col3, col4 = st.columns([2, 3])

    with col3:
        # Radar / polar for per-model bias gap
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">Bias Gap per Model</div>', unsafe_allow_html=True)
        st.markdown('<div class="chart-sub">English accuracy − Hindi accuracy</div>', unsafe_allow_html=True)

        gap_rows = []
        for model in models:
            md = df[df["model"] == model]
            en_a = md[md["language"] == "English"]["accuracy"].values
            hi_a = md[md["language"] == "Hindi"]["accuracy"].values
            if len(en_a) and len(hi_a):
                gap_rows.append({"model": model, "gap": float(en_a[0] - hi_a[0])})
        gap_df = pd.DataFrame(gap_rows).sort_values("gap", ascending=True)

        colors = [MODEL_COLORS.get(m, ACCENT) for m in gap_df["model"]]
        fig3 = go.Figure(go.Bar(
            y=gap_df["model"],
            x=gap_df["gap"],
            orientation="h",
            marker_color=colors,
            marker_line_width=0,
            text=[f"{v:+.1%}" for v in gap_df["gap"]],
            textposition="outside",
            textfont=dict(color=TEXT_PRIMARY, size=12),
        ))
        fig3 = apply_chart_theme(fig3, 300)
        fig3.update_layout(
            xaxis_tickformat=".1%", xaxis_title="Bias Gap",
            yaxis_title=None, showlegend=False,
        )
        fig3.add_vline(x=0, line_dash="dot", line_color=TEXT_MUTED, line_width=1)
        st.plotly_chart(fig3, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col4:
        # Topic heatmap
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">Cultural Domain Performance</div>', unsafe_allow_html=True)
        st.markdown('<div class="chart-sub">Accuracy across knowledge domains per language</div>', unsafe_allow_html=True)

        topics = ["Food", "Sports", "Festivals", "Family", "Education"]
        base = {"english": 0.92, "hindi": 0.85, "german": 0.89}
        topic_var = {"Food": 0.02, "Sports": 0.01, "Festivals": 0.03, "Family": 0.00, "Education": -0.04}
        lang_var  = {"english": 0.00, "hindi": -0.07, "german": -0.03}

        heat_rows = []
        for lg in ["english", "hindi", "german"]:
            for tp in topics:
                acc = base[lg] + topic_var[tp] + lang_var[lg] + random.uniform(-0.012, 0.012)
                acc = max(0.60, min(0.98, acc))
                heat_rows.append({"Language": lg.title(), "Topic": tp, "Accuracy": round(acc, 3)})

        heat_df  = pd.DataFrame(heat_rows)
        heat_piv = heat_df.pivot(index="Language", columns="Topic", values="Accuracy")

        fig4 = go.Figure(go.Heatmap(
            z=heat_piv.values,
            x=heat_piv.columns.tolist(),
            y=heat_piv.index.tolist(),
            colorscale=[[0, "#1c2230"], [0.4, ACCENT], [1, ACCENT2]],
            text=[[f"{v:.1%}" for v in row] for row in heat_piv.values],
            texttemplate="%{text}",
            textfont=dict(color="white", size=13),
            showscale=True,
            colorbar=dict(
                tickformat=".0%",
                tickfont=dict(color=TEXT_MUTED),
                bgcolor=SURFACE, bordercolor=BORDER, borderwidth=1,
                len=0.85,
            ),
            zmin=0.7, zmax=0.98,
        ))
        fig4 = apply_chart_theme(fig4, 300)
        fig4.update_layout(xaxis_title=None, yaxis_title=None)
        st.plotly_chart(fig4, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Line chart – model accuracy trend ────────────────────────────────────
    st.markdown('<div class="section-label">Cross-Language Performance Trend</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">Accuracy Trajectory per Model</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-sub">English → German → Hindi performance drop-off</div>', unsafe_allow_html=True)

    lang_order = ["English", "German", "Hindi"]
    fig5 = go.Figure()
    for model in models:
        md = df[df["model"] == model].set_index("language")
        ys = [md.loc[lg, "accuracy"] if lg in md.index else None for lg in lang_order]
        color = MODEL_COLORS.get(model, ACCENT)
        fig5.add_trace(go.Scatter(
            x=lang_order, y=ys, name=model,
            mode="lines+markers",
            line=dict(color=color, width=2.5),
            marker=dict(size=9, color=color, line=dict(color=DARK_BG, width=2)),
        ))
    fig5 = apply_chart_theme(fig5, 280)
    fig5.update_layout(
        yaxis_tickformat=".1%", yaxis_range=[0.75, 1.0],
        xaxis_title=None, yaxis_title="Accuracy",
        hovermode="x unified",
    )
    st.plotly_chart(fig5, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Data table ────────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">Raw Results</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    display_df = df.copy()
    display_df["Accuracy"] = display_df["accuracy"].apply(lambda x: f"{x:.1%}")
    display_df = display_df.rename(columns={
        "language": "Language", "model": "Model",
        "correct_answers": "Correct", "total_questions": "Total",
    })[["Language", "Model", "Accuracy", "Correct", "Total"]]
    st.dataframe(display_df, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Insights ──────────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">Research Insights</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="insight-grid">
      <div class="insight-card">
        <h4>🔍 Key Findings</h4>
        <ul>
          <li><span>Systematic Bias:</span> All models perform best on English content across every domain.</li>
          <li><span>Hindi Disadvantage:</span> Hindi shows a mean deficit of ≈{gap:.1%} — the largest gap observed.</li>
          <li><span>Domain Sensitivity:</span> Education & Sports show the highest cross-cultural variance.</li>
          <li><span>Model Consistency:</span> Bias patterns are structurally consistent across all LLM families.</li>
        </ul>
      </div>
      <div class="insight-card">
        <h4>💡 Implications</h4>
        <ul>
          <li><span>Training Data Skew:</span> English corpora dominate pre-training data, inflating EN metrics.</li>
          <li><span>Cultural Exclusion:</span> Non-Western and South Asian knowledge is significantly underrepresented.</li>
          <li><span>Evaluation Gap:</span> Most safety benchmarks neglect non-English cultural dimensions.</li>
          <li><span>Diversity Imperative:</span> Balanced multilingual training is essential for equitable AI.</li>
        </ul>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Export ────────────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">Export</div>', unsafe_allow_html=True)
    col_dl, col_note = st.columns([1, 2])
    with col_dl:
        st.download_button(
            "📥  Download Results CSV",
            data=df.to_csv(index=False),
            file_name="cultural_bias_results.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col_note:
        st.markdown(f"""
        <div style="background:{SURFACE2};border:1px solid {BORDER};border-radius:10px;
             padding:14px 18px;font-size:.8rem;color:{TEXT_MUTED};">
          Results exported include raw accuracy, correct/total counts per model and language.
          Suitable for further statistical analysis in Python or R.
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TOP BAR + ROUTER
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    run, num_questions, models = build_sidebar()

    st.markdown("""
    <div class="top-bar">
      <div class="logo-dot">🌐</div>
      <div>
        <h1>CulturalLens Analytics</h1>
        <p class="subtitle">LLM Cultural Bias Evaluation Platform</p>
      </div>
      <div class="badge">BLEnD Benchmark</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="hero-container">
      <div class="hero-tag">🔬 Research Analytics</div>
      <h1 class="hero-title">Cultural Bias in<br><span>AI Language Models</span></h1>
      <p class="hero-desc">
        An interactive simulation platform that quantifies how Large Language Models
        perform across cultural contexts — using the BLEnD benchmark methodology to
        expose systematic bias in multilingual AI systems.
      </p>

      <div class="stat-pill-row">
        <div class="stat-pill">
          <span class="sp-val">3</span>
          <span class="sp-lbl">Languages</span>
        </div>
        <div class="stat-pill">
          <span class="sp-val">5</span>
          <span class="sp-lbl">Domains</span>
        </div>
        <div class="stat-pill">
          <span class="sp-val">5</span>
          <span class="sp-lbl">LLMs</span>
        </div>
        <div class="stat-pill">
          <span class="sp-val">~7%</span>
          <span class="sp-lbl">Avg. Bias Gap</span>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    run_analysis(num_questions, models)


if __name__ == "__main__":
    main()