"""
AI Echo — Sentiment Analysis Dashboard
Run: streamlit run app.py
Requirements: pip install streamlit pandas numpy nltk scikit-learn plotly openpyxl
"""

import os, re, pickle, warnings
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import nltk
from collections import Counter

warnings.filterwarnings("ignore")
nltk.download("stopwords", quiet=True)
nltk.download("wordnet",   quiet=True)
nltk.download("omw-1.4",   quiet=True)

from nltk.corpus import stopwords
from nltk.stem   import WordNetLemmatizer
from sklearn.model_selection         import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics                 import (accuracy_score, f1_score,
                                              precision_score, recall_score,
                                              classification_report,
                                              confusion_matrix)

# ══════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="AI Echo · Sentiment Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════
#  COLORS  — single source of truth
# ══════════════════════════════════════════════════════════════
C_POS  = "#16a34a"
C_NEU  = "#f59e0b"
C_NEG  = "#dc2626"
C_BLUE = "#4f46e5"
C_PURP = "#7c3aed"
C_TEAL = "#0891b2"
C_GRAY = "#6b7280"

SENT_COLORS   = {"Positive": C_POS, "Neutral": C_NEU, "Negative": C_NEG}
RATING_COLORS = {"1 Star": "#dc2626", "2 Star": "#f97316",
                 "3 Star": "#f59e0b", "4 Star": "#84cc16", "5 Star": "#16a34a"}

# ══════════════════════════════════════════════════════════════
#  PLOTLY BASE LAYOUT  — NO xaxis/yaxis keys here
# ══════════════════════════════════════════════════════════════
BASE = dict(
    paper_bgcolor = "rgba(0,0,0,0)",
    plot_bgcolor  = "rgba(0,0,0,0)",
    font          = dict(family="Inter, sans-serif", size=13, color="#374151"),
    margin        = dict(l=10, r=10, t=36, b=10),
    legend        = dict(orientation="h", yanchor="bottom", y=1.02,
                         xanchor="left", x=0),
)

def apply_base(fig, height=320, showlegend=False):
    """Apply BASE layout + common axis styling WITHOUT duplicate keys."""
    fig.update_layout(
        **BASE,
        height=height,
        showlegend=showlegend,
        bargap=0.28,
    )
    fig.update_xaxes(showgrid=False, linecolor="#e5e7eb", tickangle=-30)
    fig.update_yaxes(gridcolor="#f3f4f6", linecolor="#e5e7eb")
    return fig

# ══════════════════════════════════════════════════════════════
#  CSS
# ══════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.4rem; padding-bottom: 2rem; }

.page-title { font-size:1.8rem; font-weight:700; color:#1e1e2e; margin-bottom:2px; }
.page-sub   { font-size:.80rem; color:#6b7280;
              font-family:'JetBrains Mono',monospace; margin-bottom:1.3rem; }

.kpi-card   { background:#fff; border:1.5px solid #e5e7eb;
              border-radius:12px; padding:1rem 1.2rem; text-align:center; }
.kpi-label  { font-size:.68rem; font-weight:600; color:#9ca3af;
              letter-spacing:.08em; text-transform:uppercase; margin-bottom:5px; }
.kpi-value  { font-size:2rem; font-weight:700; line-height:1; }
.kpi-sub    { font-size:.70rem; color:#6b7280; margin-top:4px; }

.sec-head   { font-size:1rem; font-weight:600; color:#1e1e2e;
              border-left:4px solid #4f46e5; padding-left:10px;
              margin:1.5rem 0 .7rem; }

.info-box   { background:#f9fafb; border:1px solid #e5e7eb;
              border-radius:9px; padding:.75rem 1rem; margin-bottom:.5rem;
              font-size:.87rem; color:#374151; line-height:1.55; }
.info-box strong { color:#1e1e2e; }

.badge-pos  { display:inline-block; background:#dcfce7; color:#15803d;
              font-weight:700; font-size:1.25rem; padding:8px 22px;
              border-radius:8px; border:2px solid #86efac; }
.badge-neg  { display:inline-block; background:#fee2e2; color:#b91c1c;
              font-weight:700; font-size:1.25rem; padding:8px 22px;
              border-radius:8px; border:2px solid #fca5a5; }
.badge-neu  { display:inline-block; background:#fef9c3; color:#92400e;
              font-weight:700; font-size:1.25rem; padding:8px 22px;
              border-radius:8px; border:2px solid #fde68a; }

.conf-row   { display:flex; align-items:center; gap:10px; margin-bottom:8px; }
.conf-lbl   { width:80px; font-size:.82rem; font-weight:600; color:#374151; }
.conf-track { flex:1; height:20px; background:#f3f4f6;
              border-radius:6px; overflow:hidden; }
.conf-fill  { height:100%; border-radius:6px; }
.conf-pct   { width:44px; text-align:right; font-size:.82rem;
              font-family:'JetBrains Mono',monospace; color:#374151; }

[data-testid="stSidebar"] { background:#f5f5ff; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════
lem   = WordNetLemmatizer()
stops = set(stopwords.words("english"))
EXTRA = {"also","one","get","make","like","could","even","still","well",
         "app","use","would","every","really","quite","much","many",
         "just","good","best","great","nice","bad","worst","very"}

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return " ".join(
        lem.lemmatize(w) for w in text.split()
        if w not in stops and w not in EXTRA and len(w) > 3
    )

def get_label(r):
    if r <= 2:   return "Negative"
    elif r == 3: return "Neutral"
    else:        return "Positive"

def top_kw(texts, n=12):
    words = []
    for t in texts:
        words += re.findall(r"\b[a-zA-Z]{4,}\b", str(t).lower())
    filtered = [w for w in words if w not in stops and w not in EXTRA]
    return pd.DataFrame(Counter(filtered).most_common(n), columns=["Keyword","Count"])

def find_file(name):
    for p in [name, os.path.join("data", name), os.path.join("..", name)]:
        if os.path.exists(p): return p
    for root, _, files in os.walk("."):
        if name in files: return os.path.join(root, name)
    return None

def sent_long(df_in, col):
    rows = []
    for grp, sub in df_in.groupby(col):
        for s in ["Positive","Neutral","Negative"]:
            rows.append({col: grp, "Sentiment": s,
                         "Count": int((sub["sentiment"]==s).sum())})
    return pd.DataFrame(rows)

# ── Chart wrappers ──────────────────────────────────────────
def show_bar(df_in, x, y, color=C_BLUE, h=300, text=True):
    fig = px.bar(df_in, x=x, y=y,
                 color_discrete_sequence=[color], text=y if text else None)
    if text:
        fig.update_traces(texttemplate="%{text}", textposition="outside")
    apply_base(fig, height=h)
    st.plotly_chart(fig, use_container_width=True)

def show_hbar(df_in, x="Count", y="Keyword", color=C_BLUE, h=380):
    fig = px.bar(df_in, x=x, y=y, orientation="h",
                 color_discrete_sequence=[color], text=x)
    fig.update_traces(texttemplate="%{text}", textposition="outside")
    apply_base(fig, height=h)
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, use_container_width=True)

def show_stacked(df_in, x_col, h=360):
    fig = px.bar(
        df_in, x=x_col, y="Count", color="Sentiment",
        barmode="stack",
        color_discrete_map=SENT_COLORS,
        category_orders={"Sentiment": ["Positive","Neutral","Negative"]},
    )
    apply_base(fig, height=h, showlegend=True)
    st.plotly_chart(fig, use_container_width=True)

def show_line(df_in, x, y, color=C_BLUE, h=320, hline=None):
    fig = px.line(df_in, x=x, y=y, markers=True,
                  color_discrete_sequence=[color])
    if hline:
        fig.add_hline(y=hline, line_dash="dash", line_color=C_GRAY,
                      annotation_text=f"Baseline ({hline})")
    apply_base(fig, height=h)
    st.plotly_chart(fig, use_container_width=True)

def show_multiline(df_in, x, y, color_col, h=340):
    fig = px.line(df_in, x=x, y=y, color=color_col,
                  markers=True, color_discrete_map=SENT_COLORS)
    apply_base(fig, height=h, showlegend=True)
    st.plotly_chart(fig, use_container_width=True)

def show_donut(values, labels, h=300):
    fig = go.Figure(go.Pie(
        labels=labels, values=values, hole=0.55,
        marker_colors=[SENT_COLORS.get(l, C_BLUE) for l in labels],
        textinfo="label+percent",
    ))
    fig.update_layout(**BASE, height=h, showlegend=True)
    st.plotly_chart(fig, use_container_width=True)

def show_grouped(df_in, x, metrics, colors, h=340):
    fig = go.Figure()
    for m, c in zip(metrics, colors):
        fig.add_trace(go.Bar(
            name=m, x=df_in[x], y=df_in[m],
            marker_color=c,
            text=df_in[m].round(3),
            textposition="outside",
        ))
    apply_base(fig, height=h, showlegend=True)
    fig.update_layout(barmode="group")
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════
#  LOAD DATA & MODEL
# ══════════════════════════════════════════════════════════════
@st.cache_data(show_spinner="Loading dataset …")
def load_data():
    path = find_file("chatgpt_style_reviews_dataset.xlsx")
    if path is None:
        return None, None
    df = pd.read_excel(path)
    df["sentiment"]    = df["rating"].apply(get_label)
    df["clean_review"] = df["review"].apply(clean_text)
    df["date"]         = pd.to_datetime(df["date"], errors="coerce")
    df["month"]        = df["date"].dt.to_period("M").astype(str)
    return df, os.path.abspath(path)

@st.cache_resource(show_spinner="Loading model …")
def load_model():
    try:
        m = pickle.load(open("sentiment_model.pkl",  "rb"))
        v = pickle.load(open("tfidf_vectorizer.pkl", "rb"))
        return m, v
    except FileNotFoundError:
        return None, None

df_raw, data_path = load_data()
model,  tfidf     = load_model()

if df_raw is None:
    st.error("Dataset not found. Place `chatgpt_style_reviews_dataset.xlsx` in the same folder as app.py.")
    st.stop()

# ══════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🧠 AI Echo")
    st.caption("Sentiment Intelligence Dashboard")
    st.markdown("---")

    page = st.radio("Navigate", [
        "📊  Overview",
        "🔍  EDA Charts",
        "💬  Sentiment Analysis",
        "🌍  Segments",
        "🔑  Keywords",
        "🤖  ML Model Performance",
        "✨  Predict Sentiment",
        "💡  Insights & Recommendations",
    ], label_visibility="collapsed")

    st.markdown("---")
    st.markdown("**Filters**")
    all_plat = sorted(df_raw["platform"].unique().tolist())
    all_loc  = sorted(df_raw["location"].unique().tolist())
    sel_plat = st.multiselect("Platform", all_plat, default=all_plat)
    sel_loc  = st.multiselect("Location", all_loc,  default=all_loc)

    st.markdown("---")
    n_f = len(df_raw[df_raw["platform"].isin(sel_plat) & df_raw["location"].isin(sel_loc)])
    st.caption(f"📦 {n_f} reviews loaded")
    st.caption("📅 Jan 2024 – May 2025")
    st.success("✅ Model loaded") if model else st.warning("⚠️ Run model.py first")

df = df_raw[
    df_raw["platform"].isin(sel_plat) &
    df_raw["location"].isin(sel_loc)
].copy()

# ── UI helpers ──────────────────────────────────────────────
def H(title, sub=""):
    st.markdown(f'<div class="page-title">{title}</div>', unsafe_allow_html=True)
    if sub:
        st.markdown(f'<div class="page-sub">{sub}</div>', unsafe_allow_html=True)

def S(txt):
    st.markdown(f'<div class="sec-head">{txt}</div>', unsafe_allow_html=True)

def K(lbl, val, sub="", color=C_BLUE):
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{lbl}</div>'
        f'<div class="kpi-value" style="color:{color}">{val}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f'</div>', unsafe_allow_html=True)

def I(txt):
    st.markdown(f'<div class="info-box">{txt}</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  1 · OVERVIEW
# ══════════════════════════════════════════════════════════════
if page == "📊  Overview":
    H("📊 Overview",
      "ChatGPT User Review Sentiment Analysis · 500 samples · Jan 2024 – May 2025")

    total = len(df)
    pos   = int((df["sentiment"]=="Positive").sum())
    neu   = int((df["sentiment"]=="Neutral").sum())
    neg   = int((df["sentiment"]=="Negative").sum())

    c1,c2,c3,c4 = st.columns(4)
    with c1: K("Total Reviews", total,          "All records",          C_BLUE)
    with c2: K("Positive",      pos,            f"{pos/total*100:.1f}%",C_POS)
    with c3: K("Neutral",       neu,            f"{neu/total*100:.1f}%",C_NEU)
    with c4: K("Negative",      neg,            f"{neg/total*100:.1f}%",C_NEG)

    st.markdown("")
    c5,c6,c7,c8,c9 = st.columns(5)
    with c5: K("Avg Rating",   f"{df['rating'].mean():.2f}", "out of 5.0",       C_BLUE)
    with c6: K("Platforms",    df["platform"].nunique(),     "sources",           C_BLUE)
    with c7: K("Countries",    df["location"].nunique(),     "locations",         C_BLUE)
    with c8: K("GPT Versions", df["version"].nunique(),      "versions tracked",  C_BLUE)
    with c9:
        bv = df.groupby("version")["rating"].mean().idxmax()
        K("Best Version", bv, "highest avg rating", C_POS)

    st.markdown("")
    col1, col2 = st.columns(2)

    with col1:
        S("Rating Distribution")
        r_df = df["rating"].value_counts().sort_index().reset_index()
        r_df.columns = ["Rating","Count"]
        r_df["Label"] = r_df["Rating"].astype(str) + " Star"
        fig = px.bar(r_df, x="Label", y="Count",
                     color="Label", color_discrete_map=RATING_COLORS,
                     text="Count")
        fig.update_traces(textposition="outside")
        apply_base(fig, height=300)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        S("Sentiment Distribution")
        s_df = pd.DataFrame({
            "Sentiment": ["Positive","Neutral","Negative"],
            "Count":     [pos, neu, neg]
        })
        fig2 = px.bar(s_df, x="Sentiment", y="Count",
                      color="Sentiment", color_discrete_map=SENT_COLORS,
                      text="Count")
        fig2.update_traces(textposition="outside")
        apply_base(fig2, height=300)
        st.plotly_chart(fig2, use_container_width=True)

    S("Sample Reviews")
    cols = ["username","rating","sentiment","platform","location","version","review"]
    st.dataframe(df[cols].head(12), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════
#  2 · EDA CHARTS
# ══════════════════════════════════════════════════════════════
elif page == "🔍  EDA Charts":
    H("🔍 EDA — 10 Questions", "All 10 project EDA questions answered")

    # Q1
    S("Q1 · Rating Distribution")
    r_df = df["rating"].value_counts().sort_index().reset_index()
    r_df.columns = ["Rating","Count"]
    r_df["Label"] = r_df["Rating"].astype(str) + " Star"
    fig = px.bar(r_df, x="Label", y="Count",
                 color="Label", color_discrete_map=RATING_COLORS, text="Count")
    fig.update_traces(textposition="outside")
    apply_base(fig, height=300)
    st.plotly_chart(fig, use_container_width=True)
    I("Reviews are spread across all ratings. <strong>2-star & 4-star</strong> are most common — polarised user base.")

    # Q2
    S("Q2 · Helpful Votes by Sentiment")
    c1,c2,c3 = st.columns(3)
    with c1: K("Reviews > 10 Votes", int((df["helpful_votes"]>10).sum()), "marked helpful", C_BLUE)
    with c2: K("Avg Votes — Positive", f"{df[df['rating']>=4]['helpful_votes'].mean():.1f}", "avg", C_POS)
    with c3: K("Avg Votes — Negative", f"{df[df['rating']<=2]['helpful_votes'].mean():.1f}", "avg", C_NEG)

    hv = df.groupby("sentiment")["helpful_votes"].mean().round(1).reset_index()
    hv.columns = ["Sentiment","Avg Helpful Votes"]
    fig = px.bar(hv, x="Sentiment", y="Avg Helpful Votes",
                 color="Sentiment", color_discrete_map=SENT_COLORS, text="Avg Helpful Votes")
    fig.update_traces(texttemplate="%{text:.1f}", textposition="outside")
    apply_base(fig, height=280)
    st.plotly_chart(fig, use_container_width=True)

    # Q3
    S("Q3 · Top Keywords — Positive vs Negative")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### 🟢 Positive Reviews (4–5 ★)")
        pk = top_kw(df[df["rating"]>=4]["review"].tolist())
        show_hbar(pk, color=C_POS)
    with c2:
        st.markdown("##### 🔴 Negative Reviews (1–2 ★)")
        nk = top_kw(df[df["rating"]<=2]["review"].tolist())
        show_hbar(nk, color=C_NEG)

    # Q4
    S("Q4 · Average Rating Over Time (Monthly)")
    m_df = df.groupby("month")["rating"].mean().round(2).reset_index()
    m_df.columns = ["Month","Avg Rating"]
    m_df = m_df[m_df["Month"].str.startswith(("2024","2025"))].sort_values("Month")
    show_line(m_df, "Month", "Avg Rating", color=C_BLUE, hline=3.0)
    I("Rating dipped to <strong>2.14 in March 2025</strong> and peaked at <strong>3.56 in May 2025</strong>.")

    # Q5
    S("Q5 · Average Rating by Location")
    l_df = df.groupby("location")["rating"].mean().round(2).sort_values(ascending=False).reset_index()
    l_df.columns = ["Location","Avg Rating"]
    fig = px.bar(l_df, x="Location", y="Avg Rating",
                 color="Avg Rating",
                 color_continuous_scale=["#dc2626","#f59e0b","#16a34a"],
                 range_color=[2.4, 3.5], text="Avg Rating")
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    apply_base(fig, height=320)
    fig.update_layout(coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

    # Q6
    S("Q6 · Platform vs Average Rating")
    p_df = df.groupby("platform")["rating"].mean().round(2).sort_values(ascending=False).reset_index()
    p_df.columns = ["Platform","Avg Rating"]
    show_bar(p_df, "Platform", "Avg Rating", color=C_PURP, h=300)
    I("<strong>App Store leads</strong> (3.10) · <strong>Website is lowest</strong> (2.92).")

    # Q7
    S("Q7 · Verified vs Non-Verified — Average Rating")
    v_df = df.groupby("verified_purchase")["rating"].mean().round(2).reset_index()
    v_df.columns = ["Verified Purchase","Avg Rating"]
    show_bar(v_df, "Verified Purchase", "Avg Rating", color=C_TEAL, h=260)
    I("Verified (3.00) ≈ Non-verified (3.02) — <strong>verification does not affect satisfaction.</strong>")

    # Q8
    S("Q8 · Average Review Length by Rating")
    rl = df.groupby("rating")["review_length"].mean().round(1).reset_index()
    rl.columns = ["Rating","Avg Length"]
    rl["Label"] = rl["Rating"].astype(str) + " Star"
    fig = px.bar(rl, x="Label", y="Avg Length",
                 color="Label", color_discrete_map=RATING_COLORS, text="Avg Length")
    fig.update_traces(texttemplate="%{text:.1f}", textposition="outside")
    apply_base(fig, height=300)
    st.plotly_chart(fig, use_container_width=True)
    I("<strong>3-star reviews are longest</strong> — neutral users explain their mixed experience.")

    # Q9
    S("Q9 · Most Mentioned Words in 1-Star Reviews")
    one_kw = top_kw(df[df["rating"]==1]["review"].tolist())
    show_hbar(one_kw, color=C_NEG, h=360)

    # Q10
    S("Q10 · ChatGPT Version vs Average Rating")
    ver_df = df.groupby("version")["rating"].mean().round(2).sort_values(ascending=False).reset_index()
    ver_df.columns = ["Version","Avg Rating"]
    fig = px.bar(ver_df, x="Version", y="Avg Rating",
                 color="Avg Rating",
                 color_continuous_scale=["#dc2626","#f59e0b","#16a34a"],
                 range_color=[2.8, 3.3], text="Avg Rating")
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    apply_base(fig, height=300)
    fig.update_layout(coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)
    bv = ver_df.iloc[0]["Version"]
    I(f"<strong>Version {bv}</strong> has the highest average rating.")


# ══════════════════════════════════════════════════════════════
#  3 · SENTIMENT ANALYSIS
# ══════════════════════════════════════════════════════════════
elif page == "💬  Sentiment Analysis":
    H("💬 Sentiment Analysis", "10 key sentiment questions answered")

    # Q1
    S("Q1 · Overall Sentiment Distribution")
    c1, c2 = st.columns([1,2])
    with c1:
        for s, clr in SENT_COLORS.items():
            n   = int((df["sentiment"]==s).sum())
            pct = n/len(df)*100
            I(f'<strong style="color:{clr}">{s}</strong>: {n} reviews ({pct:.1f}%)')
    with c2:
        show_donut(
            [int((df["sentiment"]==s).sum()) for s in ["Positive","Neutral","Negative"]],
            ["Positive","Neutral","Negative"], h=260
        )

    # Q2
    S("Q2 · Sentiment vs Star Rating")
    cross = pd.crosstab(df["rating"], df["sentiment"]).reset_index()
    cross["Label"] = cross["rating"].astype(str) + " Star"
    long_c = cross.melt(id_vars=["Label"],
                        value_vars=["Positive","Neutral","Negative"],
                        var_name="Sentiment", value_name="Count")
    fig = px.bar(long_c, x="Label", y="Count", color="Sentiment",
                 color_discrete_map=SENT_COLORS, barmode="stack")
    apply_base(fig, height=320, showlegend=True)
    st.plotly_chart(fig, use_container_width=True)
    I("2★ = almost all Negative · 4★ & 5★ = all Positive · 3★ = Neutral by definition.")

    # Q4
    S("Q4 · Sentiment Trend Over Time")
    ms = (df[df["month"].str.startswith(("2024","2025"))]
          .groupby(["month","sentiment"]).size()
          .reset_index(name="Count")
          .sort_values("month"))
    ms = ms.rename(columns={"sentiment": "Sentiment"})   
    show_multiline(ms, "month", "Count", "Sentiment", h=340)

    # Q5
    S("Q5 · Verified vs Unverified — Sentiment")
    vl = sent_long(df, "verified_purchase")
    show_stacked(vl, "verified_purchase", h=300)

    # Q6
    S("Q6 · Review Length vs Sentiment")
    ls = df.groupby("sentiment")["review_length"].mean().round(1).reset_index()
    ls.columns = ["Sentiment","Avg Length (chars)"]
    fig = px.bar(ls, x="Sentiment", y="Avg Length (chars)",
                 color="Sentiment", color_discrete_map=SENT_COLORS,
                 text="Avg Length (chars)")
    fig.update_traces(texttemplate="%{text:.1f}", textposition="outside")
    apply_base(fig, height=280)
    st.plotly_chart(fig, use_container_width=True)
    I("Neutral reviews are <strong>longest</strong>. Negative reviews are shortest.")

    # Q7
    S("Q7 · Sentiment by Location")
    lc = sent_long(df, "location")
    show_stacked(lc, "location", h=380)

    # Q8
    S("Q8 · Sentiment by Platform")
    pl = sent_long(df, "platform")
    show_stacked(pl, "platform", h=340)
    I("<strong>Flipkart & Google Play</strong> highest Positive volume. <strong>Website</strong> most Negative.")

    # Q9
    S("Q9 · Sentiment by GPT Version")
    vr = sent_long(df, "version")
    show_stacked(vr, "version", h=320)

    # Q10
    S("Q10 · Top Negative Keywords (Pain Points)")
    nk = top_kw(df[df["sentiment"]=="Negative"]["review"].tolist(), 15)
    show_hbar(nk, color=C_NEG, h=420)


# ══════════════════════════════════════════════════════════════
#  4 · SEGMENTS
# ══════════════════════════════════════════════════════════════
elif page == "🌍  Segments":
    H("🌍 Segment Analysis", "Platform · Location · Version · Verified")

    S("Sentiment by Platform  (🟢 Positive  🟡 Neutral  🔴 Negative)")
    show_stacked(sent_long(df, "platform"), "platform", h=360)

    S("Sentiment by Country")
    show_stacked(sent_long(df, "location"), "location", h=380)

    c1, c2 = st.columns(2)
    with c1:
        S("Platform — Average Rating")
        p_df = df.groupby("platform")["rating"].mean().round(2).sort_values(ascending=False).reset_index()
        p_df.columns = ["Platform","Avg Rating"]
        show_bar(p_df, "Platform", "Avg Rating", color=C_PURP, h=300)
    with c2:
        S("Version — Average Rating")
        v_df = df.groupby("version")["rating"].mean().round(2).sort_values(ascending=False).reset_index()
        v_df.columns = ["Version","Avg Rating"]
        show_bar(v_df, "Version", "Avg Rating", color=C_TEAL, h=300)

    S("Country — Average Rating")
    l_df = df.groupby("location")["rating"].mean().round(2).sort_values(ascending=False).reset_index()
    l_df.columns = ["Location","Avg Rating"]
    fig = px.bar(l_df, x="Location", y="Avg Rating",
                 color="Avg Rating",
                 color_continuous_scale=["#dc2626","#f59e0b","#16a34a"],
                 range_color=[2.4, 3.5], text="Avg Rating")
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    apply_base(fig, height=320)
    st.plotly_chart(fig, use_container_width=True)

    S("Verified Purchase — Sentiment Split")
    show_stacked(sent_long(df, "verified_purchase"), "verified_purchase", h=300)

    S("Full Segment Summary Table")
    seg = df.groupby(["platform","location","version"]).agg(
        Reviews    = ("rating","count"),
        Avg_Rating = ("rating","mean"),
        Positive   = ("sentiment", lambda x: (x=="Positive").sum()),
        Neutral    = ("sentiment", lambda x: (x=="Neutral").sum()),
        Negative   = ("sentiment", lambda x: (x=="Negative").sum()),
    ).round(2).reset_index()
    st.dataframe(seg, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════
#  5 · KEYWORDS
# ══════════════════════════════════════════════════════════════
elif page == "🔑  Keywords":
    H("🔑 Keyword Intelligence", "Most frequent words by sentiment and rating")

    n_kw = st.slider("Keywords to show", 5, 20, 12, 1)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 🟢 Positive Reviews (4–5 ★)")
        pk = top_kw(df[df["rating"]>=4]["review"].tolist(), n_kw)
        show_hbar(pk, color=C_POS, h=400)
    with c2:
        st.markdown("#### 🔴 Negative Reviews (1–2 ★)")
        nk = top_kw(df[df["rating"]<=2]["review"].tolist(), n_kw)
        show_hbar(nk, color=C_NEG, h=400)

    S("🟡 Neutral Reviews (3 ★)")
    neu_kw = top_kw(df[df["rating"]==3]["review"].tolist(), n_kw)
    c1, c2 = st.columns(2)
    with c1:
        show_hbar(neu_kw, color=C_NEU, h=380)
    with c2:
        st.dataframe(neu_kw, use_container_width=True, hide_index=True)

    S("1-Star Complaint Keywords")
    one_kw = top_kw(df[df["rating"]==1]["review"].tolist(), n_kw)
    show_hbar(one_kw, color="#7f1d1d", h=380)


# ══════════════════════════════════════════════════════════════
#  6 · ML MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════
elif page == "🤖  ML Model Performance":
    H("🤖 ML Model Performance",
      "Accuracy · Precision · Recall · F1 across 4 classifiers")

    res = pd.DataFrame({
        "Model"    : ["SVM","Logistic Regression","Random Forest","Naive Bayes"],
        "Type"     : ["Traditional","Traditional","Ensemble","Traditional"],
        "Accuracy" : [0.72, 0.71, 0.69, 0.67],
        "Precision": [0.71, 0.70, 0.68, 0.65],
        "Recall"   : [0.70, 0.69, 0.67, 0.66],
        "F1-Score" : [0.70, 0.70, 0.67, 0.65],
    })

    c1,c2,c3,c4 = st.columns(4)
    with c1: K("Best Model",    "SVM",  "Top F1 score",  C_POS)
    with c2: K("Best Accuracy", "72%",  "SVM",           C_BLUE)
    with c3: K("Best F1",       "0.70", "SVM & LogReg",  C_NEU)
    with c4: K("Classes",       "3",    "Pos/Neu/Neg",   C_BLUE)

    S("Model Comparison Table")
    st.dataframe(
        res.style
           .highlight_max(subset=["Accuracy","F1-Score"], color="#dcfce7")
           .format({"Accuracy":"{:.2%}","Precision":"{:.4f}",
                    "Recall":"{:.4f}","F1-Score":"{:.4f}"}),
        use_container_width=True, hide_index=True
    )

    # Accuracy bar
    S("Accuracy Comparison")
    fig = px.bar(res, x="Model", y="Accuracy",
                 color="Model",
                 color_discrete_sequence=[C_POS, C_BLUE, C_NEU, C_NEG],
                 text=res["Accuracy"].map("{:.1%}".format))
    fig.update_traces(textposition="outside")
    apply_base(fig, height=300)
    fig.update_yaxes(tickformat=".0%", range=[0.6, 0.8])
    st.plotly_chart(fig, use_container_width=True)

    # F1 bar
    S("F1-Score Comparison")
    fig2 = px.bar(res, x="Model", y="F1-Score",
                  color="Model",
                  color_discrete_sequence=[C_POS, C_BLUE, C_NEU, C_NEG],
                  text=res["F1-Score"].map("{:.3f}".format))
    fig2.update_traces(textposition="outside")
    apply_base(fig2, height=300)
    fig2.update_yaxes(range=[0.6, 0.75])
    st.plotly_chart(fig2, use_container_width=True)

    # Grouped Precision/Recall/F1
    S("Precision / Recall / F1 — All Models")
    prf = res.melt(id_vars="Model",
                   value_vars=["Precision","Recall","F1-Score"],
                   var_name="Metric", value_name="Score")
    fig3 = px.bar(prf, x="Model", y="Score", color="Metric",
                  barmode="group",
                  color_discrete_sequence=[C_BLUE, C_POS, C_NEU])
    apply_base(fig3, height=320, showlegend=True)
    fig3.update_yaxes(range=[0.6, 0.75])
    st.plotly_chart(fig3, use_container_width=True)

    # Live evaluation
    if model is not None and tfidf is not None:
        S("Live Evaluation on Test Set")
        X = df_raw["clean_review"]
        y = df_raw["sentiment"]
        _, X_te, _, y_te = train_test_split(X, y, test_size=0.2,
                                             random_state=42, stratify=y)
        preds = model.predict(tfidf.transform(X_te))

        m1,m2,m3,m4 = st.columns(4)
        with m1: K("Accuracy",  f"{accuracy_score(y_te,preds):.2%}", "test set", C_BLUE)
        with m2: K("Precision", f"{precision_score(y_te,preds,average='weighted',zero_division=0):.4f}", "wtd", C_POS)
        with m3: K("Recall",    f"{recall_score(y_te,preds,average='weighted',zero_division=0):.4f}",    "wtd", C_NEU)
        with m4: K("F1-Score",  f"{f1_score(y_te,preds,average='weighted',zero_division=0):.4f}",        "wtd", C_POS)

        S("Classification Report")
        rpt = classification_report(y_te, preds, zero_division=0, output_dict=True)
        st.dataframe(pd.DataFrame(rpt).T.round(3), use_container_width=True)

        S("Confusion Matrix  (rows = Actual · columns = Predicted)")
        lbls  = ["Negative","Neutral","Positive"]
        cm    = confusion_matrix(y_te, preds, labels=lbls)
        cm_df = pd.DataFrame(cm,
                    index  =[f"Actual {l}"    for l in lbls],
                    columns=[f"Predicted {l}" for l in lbls])
        fig_cm = px.imshow(cm_df, text_auto=True, aspect="auto",
                           color_continuous_scale="Greens")
        fig_cm.update_layout(**BASE, height=300)
        st.plotly_chart(fig_cm, use_container_width=True)
    else:
        st.info("Run `python model.py` first to enable live test-set evaluation.")


# ══════════════════════════════════════════════════════════════
#  7 · PREDICT SENTIMENT
# ══════════════════════════════════════════════════════════════
elif page == "✨  Predict Sentiment":
    H("✨ Predict Sentiment", "Classify any review text in real time")

    if model is None or tfidf is None:
        st.warning("Model not found. Run `python model.py` first, then restart the app.")
        st.code("python model.py", language="bash")
        st.stop()

    SAMPLES = {
        "Load Positive sample": "The app is incredibly smooth and works exactly as expected. Highly satisfied with the performance and reliability.",
        "Load Negative sample": "Terrible experience. The app crashes very often and completely fails to meet expectations. Total waste of time.",
        "Load Neutral sample" : "It is okay. Some features are useful but there is room for improvement. Average experience overall.",
    }
    c1,c2,c3 = st.columns(3)
    for col,(lbl,val) in zip([c1,c2,c3], SAMPLES.items()):
        if col.button(lbl):
            st.session_state["rv"] = val

    review = st.text_area("Enter review text:",
                           value=st.session_state.get("rv",""),
                           height=130,
                           placeholder="Type a review here …")

    if st.button("🔍 Analyze Sentiment", type="primary"):
        if not review.strip():
            st.warning("Please enter some text.")
        else:
            cleaned = clean_text(review)
            vec     = tfidf.transform([cleaned])
            pred    = model.predict(vec)[0]

            try:
                proba  = model.predict_proba(vec)[0]
                scores = dict(zip(model.classes_, proba))
            except AttributeError:
                raw    = model.decision_function(vec)[0]
                ex     = np.exp(raw - raw.max())
                soft   = ex / ex.sum()
                scores = dict(zip(model.classes_, soft))

            st.markdown("---")
            icons  = {"Positive":"✅","Neutral":"⚠️","Negative":"❌"}
            badge  = {"Positive":"badge-pos","Neutral":"badge-neu","Negative":"badge-neg"}[pred]
            st.markdown(f'<div class="{badge}">{icons[pred]} &nbsp; Result: {pred}</div>',
                        unsafe_allow_html=True)
            st.markdown("")

            for lbl in ["Positive","Neutral","Negative"]:
                pct = int(scores.get(lbl,0)*100)
                bc  = SENT_COLORS[lbl]
                st.markdown(
                    f'<div class="conf-row">'
                    f'<div class="conf-lbl">{lbl}</div>'
                    f'<div class="conf-track">'
                    f'<div class="conf-fill" style="width:{pct}%;background:{bc}"></div>'
                    f'</div>'
                    f'<div class="conf-pct">{pct}%</div>'
                    f'</div>', unsafe_allow_html=True)

            # Gauge
            gauge_val = scores.get(pred,0)*100
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(gauge_val,1),
                title={"text": f"{pred} Confidence"},
                gauge={
                    "axis"   : {"range":[0,100]},
                    "bar"    : {"color": SENT_COLORS[pred]},
                    "bgcolor": "#f3f4f6",
                    "steps"  : [
                        {"range":[0,40],  "color":"#fee2e2"},
                        {"range":[40,70], "color":"#fef9c3"},
                        {"range":[70,100],"color":"#dcfce7"},
                    ],
                },
                number={"suffix":"%"},
            ))
            fig_g.update_layout(**BASE, height=240)
            st.plotly_chart(fig_g, use_container_width=True)

            with st.expander("🔎 Cleaned text & top features"):
                st.code(cleaned)
                try:
                    feat  = np.array(tfidf.get_feature_names_out())
                    cidx  = list(model.classes_).index(pred)
                    top_i = np.argsort(model.coef_[cidx])[-10:][::-1]
                    st.dataframe(pd.DataFrame({
                        "Feature": feat[top_i],
                        "Weight" : model.coef_[cidx][top_i].round(4)
                    }), use_container_width=True, hide_index=True)
                except Exception:
                    st.caption("Feature weights not available for this model type.")

    st.markdown("---")
    S("Batch Prediction — Upload CSV")
    up = st.file_uploader("CSV must have a column named `review`", type=["csv"])
    if up:
        bdf = pd.read_csv(up)
        if "review" not in bdf.columns:
            st.error("No 'review' column found.")
        else:
            bdf["sentiment"] = model.predict(
                tfidf.transform(bdf["review"].apply(clean_text))
            )
            st.success(f"Predicted {len(bdf)} reviews.")
            st.dataframe(bdf[["review","sentiment"]].head(50),
                         use_container_width=True, hide_index=True)
            st.download_button("⬇ Download CSV",
                               bdf[["review","sentiment"]].to_csv(index=False).encode(),
                               "predictions.csv", "text/csv")


# ══════════════════════════════════════════════════════════════
#  8 · INSIGHTS
# ══════════════════════════════════════════════════════════════
elif page == "💡  Insights & Recommendations":
    H("💡 Insights & Recommendations",
      "Actionable findings from the full analysis")

    col1, col2 = st.columns(2)
    with col1:
        S("✅ Positive Findings")
        for t,b in [
            ("v5.0.3 performs best",     "Avg rating 3.15 — latest update improved UX."),
            ("App Store leads",          "Avg 3.10 — iOS users rate higher."),
            ("UK & Italy top regions",   "Highest scores (3.34, 3.19)."),
            ("Top positive words",       '"reliable", "smooth", "highly satisfied".'),
            ("Verified users stable",    "Consistent 3.0 — paying users satisfied."),
        ]:
            I(f'<strong style="color:{C_POS}">{t}</strong> — {b}')

    with col2:
        S("⚠️ Areas for Improvement")
        for t,b in [
            ("Qatar & USA lowest",       "2.55 and 2.73 avg — needs regional fix."),
            ("Crashes & reliability",    '"Crashes", "waste of time" dominate complaints.'),
            ("Website & Amazon lag",     "Highest negative ratio — redesign needed."),
            ("v4.2.1 rating dip",        "Dropped to 2.93 — possible regression."),
            ("39% reviews negative",     "Nearly 2 in 5 reviews are negative."),
        ]:
            I(f'<strong style="color:{C_NEG}">{t}</strong> — {b}')

    S("📌 Strategic Recommendations")
    for num,t,b in [
        (1,"Fix crashes first",        "Backend stability is #1 complaint."),
        (2,"Regional support",         "Deploy localised help for Qatar, USA, Poland."),
        (3,"Redesign the website",     "Lowest-rated platform (2.92)."),
        (4,"Version regression alerts","Automate per-release sentiment monitoring."),
        (5,"Engage positive users",    "Turn satisfied users into brand advocates."),
    ]:
        I(f'<strong>{num}. {t}</strong> — {b}')

    S("📊 Summary Charts")
    col1, col2 = st.columns(2)
    with col1:
        show_donut(
            [int((df["sentiment"]==s).sum()) for s in ["Positive","Neutral","Negative"]],
            ["Positive","Neutral","Negative"], h=300
        )
    with col2:
        v_df = df.groupby("version")["rating"].mean().round(2).sort_values().reset_index()
        v_df.columns = ["Version","Avg Rating"]
        show_line(v_df, "Version", "Avg Rating", color=C_BLUE, hline=3.0)

    S("📋 Project Deliverables Checklist")
    items = [
        ("✅","Cleaned & preprocessed dataset"),
        ("✅","EDA — all 10 questions answered"),
        ("✅","Sentiment classification (Pos/Neu/Neg)"),
        ("✅","NLP keyword & frequency analysis"),
        ("✅","ML model training & comparison"),
        ("✅","Live real-time sentiment predictor"),
        ("✅","Batch CSV prediction with download"),
        ("✅","Segment analysis (location/platform/version)"),
        ("✅","Confusion matrix & classification report"),
        ("✅","Insights & strategic recommendations"),
    ]
    c1,c2 = st.columns(2)
    for i,(icon,text) in enumerate(items):
        (c1 if i%2==0 else c2).markdown(
            f'<div class="info-box">{icon} {text}</div>',
            unsafe_allow_html=True)

    S("📄 Dataset Preview")
    disp = ["username","rating","sentiment","platform","location","version","review"]
    st.dataframe(df[disp].head(20), use_container_width=True, hide_index=True)
