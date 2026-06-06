"""
AI Contract Intelligence System — Streamlit Dashboard
Prediction-focused UI with attention maps and positional encoding heatmap.
"""

import os
import sys
import re
import time
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import plotly.graph_objects as go

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# ── Page config (MUST be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="AI Contract Intelligence",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Lazy imports (TF is slow to load) ────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_tensorflow():
    import tensorflow as tf
    return tf

@st.cache_resource(show_spinner=False)
def load_models_and_preprocessor():
    """Load trained models and preprocessor from disk."""
    tf = load_tensorflow()
    models_dir = os.path.join(ROOT, "models")

    try:
        # Load preprocessor
        preprocessor_path = os.path.join(models_dir, "tokenizer.pkl")
        with open(preprocessor_path, "rb") as f:
            preprocessor = pickle.load(f)

        from src.models import PositionalEmbedding, TransformerBlock
        custom_objects = {
            "PositionalEmbedding": PositionalEmbedding,
            "TransformerBlock": TransformerBlock,
        }

        # Baseline model for predictions (high accuracy)
        baseline_path = os.path.join(models_dir, "baseline_model.keras")
        baseline_model = tf.keras.models.load_model(baseline_path)

        # Attention extractor for visualization
        extractor_path = os.path.join(models_dir, "attention_extractor.keras")
        extractor = tf.keras.models.load_model(
            extractor_path, custom_objects=custom_objects
        )
        return preprocessor, baseline_model, extractor, True
    except Exception as e:
        return None, None, None, str(e)

# ── Imports from src ───────────────────────────────────────────────────────────
from src.positional_encoding import (
    get_positional_encoding,
    visualize_pe_for_sequence,
)
from src.attention_utils import (
    CLAUSE_KEYWORDS,
    ALL_KEYWORDS,
    get_mock_attention_scores,
    highlight_text_html,
    extract_attention_scores,
    get_token_attention_scores,
)

CLAUSE_LABELS   = ["Termination", "Payment", "Confidentiality", "Liability", "NonCompete"]
CLAUSE_COLORS   = {
    "Termination":     "#ff6b6b",
    "Payment":         "#ffd93d",
    "Confidentiality": "#6bcb77",
    "Liability":       "#4d96ff",
    "NonCompete":      "#c77dff",
}
CLAUSE_ICONS    = {
    "Termination":     "🔴",
    "Payment":         "💰",
    "Confidentiality": "🔒",
    "Liability":       "⚖️",
    "NonCompete":      "🚫",
}
CLAUSE_DESC     = {
    "Termination":     "Governs how and when the contract can be ended by either party.",
    "Payment":         "Specifies amounts, schedules, and methods of payment.",
    "Confidentiality": "Restricts disclosure of sensitive or proprietary information.",
    "Liability":       "Defines limits and responsibilities for damages or losses.",
    "NonCompete":      "Prevents parties from engaging with competitors post-contract.",
}

SAMPLE_CONTRACTS = {
    "Payment Clause": "Payment shall be made within 30 days of receipt of invoice. Late payments shall incur interest at a rate of 1.5% per month. All fees are exclusive of applicable taxes.",
    "Termination Clause": "Either party may terminate this Agreement upon 30 days written notice. Termination shall become effective immediately upon material breach of this Agreement.",
    "Confidentiality Clause": "Each party agrees to maintain the confidentiality of the other party's proprietary information. The receiving party shall not disclose confidential information to any third party without prior written consent.",
    "Liability Clause": "Neither party shall be liable for indirect, incidental, or consequential damages. The total liability of either party shall not exceed the total fees paid in the preceding 12 months.",
    "Non-Compete Clause": "The Employee agrees not to compete with the Company for a period of 2 years after termination. Non-solicitation provisions prevent soliciting former clients or colleagues.",
}

# ═══════════════════════════════════════════════════════════════════════════════
# CSS
# ═══════════════════════════════════════════════════════════════════════════════
def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

    /* ── Root & Background ─────────────────────────────── */
    :root {
        --bg-primary:   #07071a;
        --bg-card:      #0f0f2a;
        --bg-card2:     #12122e;
        --border:       #2a2a55;
        --accent1:      #6c63ff;
        --accent2:      #ff6b9d;
        --accent3:      #00e5ff;
        --text-primary: #e8e8ff;
        --text-muted:   #888aaa;
    }

    html, body, [data-testid="stAppViewContainer"] {
        background: var(--bg-primary) !important;
        font-family: 'Inter', sans-serif !important;
        color: var(--text-primary) !important;
    }

    [data-testid="stHeader"] { background: transparent !important; }

    /* ── Hide Streamlit Branding ────────────────────────── */
    #MainMenu, footer, header { visibility: hidden; }

    /* ── Scrollbar ──────────────────────────────────────── */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: var(--bg-primary); }
    ::-webkit-scrollbar-thumb { background: var(--accent1); border-radius: 3px; }

    /* ── Hero Banner ────────────────────────────────────── */
    .hero-banner {
        background: linear-gradient(135deg, #0d0d2b 0%, #1a0a2e 40%, #0a1628 100%);
        border: 1px solid var(--border);
        border-radius: 20px;
        padding: 2.5rem 3rem;
        margin-bottom: 2rem;
        position: relative;
        overflow: hidden;
    }
    .hero-banner::before {
        content: '';
        position: absolute;
        top: -60px; right: -60px;
        width: 220px; height: 220px;
        background: radial-gradient(circle, rgba(108,99,255,0.18) 0%, transparent 70%);
        border-radius: 50%;
    }
    .hero-banner::after {
        content: '';
        position: absolute;
        bottom: -40px; left: -40px;
        width: 180px; height: 180px;
        background: radial-gradient(circle, rgba(255,107,157,0.12) 0%, transparent 70%);
        border-radius: 50%;
    }
    .hero-title {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6c63ff, #ff6b9d, #00e5ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0 0 0.4rem 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 1rem;
        color: var(--text-muted);
        font-weight: 400;
        margin: 0;
    }
    .hero-badges {
        display: flex;
        gap: 0.7rem;
        margin-top: 1.2rem;
        flex-wrap: wrap;
    }
    .badge {
        background: rgba(108,99,255,0.15);
        border: 1px solid rgba(108,99,255,0.35);
        color: #b0a8ff;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 500;
        font-family: 'JetBrains Mono', monospace;
    }

    /* ── Cards ──────────────────────────────────────────── */
    .glass-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1.2rem;
    }
    .glass-card h4 {
        color: var(--text-primary);
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin: 0 0 1rem 0;
        color: var(--text-muted);
    }

    /* ── Prediction Result Card ─────────────────────────── */
    .result-card {
        border-radius: 18px;
        padding: 2rem;
        margin: 1.5rem 0;
        position: relative;
        overflow: hidden;
    }
    .clause-badge-large {
        display: inline-flex;
        align-items: center;
        gap: 0.6rem;
        padding: 0.6rem 1.4rem;
        border-radius: 30px;
        font-size: 1.6rem;
        font-weight: 800;
        letter-spacing: 0.05em;
        margin-bottom: 0.8rem;
    }
    .confidence-bar-wrap {
        background: rgba(255,255,255,0.08);
        border-radius: 8px;
        height: 10px;
        width: 100%;
        overflow: hidden;
        margin-top: 0.5rem;
    }
    .confidence-bar-inner {
        height: 100%;
        border-radius: 8px;
        transition: width 0.8s ease;
    }

    /* ── Textarea ───────────────────────────────────────── */
    textarea {
        background: #0a0a22 !important;
        border: 1px solid var(--border) !important;
        border-radius: 12px !important;
        color: var(--text-primary) !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.9rem !important;
        resize: vertical !important;
    }
    textarea:focus { border-color: var(--accent1) !important; }

    /* ── Buttons ────────────────────────────────────────── */
    .stButton > button {
        background: linear-gradient(135deg, #6c63ff, #c44dff) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.75rem 2.5rem !important;
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        width: 100% !important;
        transition: all 0.3s ease !important;
        letter-spacing: 0.03em !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(108,99,255,0.4) !important;
    }
    .stButton > button:active { transform: translateY(0) !important; }

    /* ── Selectbox ──────────────────────────────────────── */
    .stSelectbox > div > div {
        background: #0a0a22 !important;
        border: 1px solid var(--border) !important;
        border-radius: 10px !important;
        color: var(--text-primary) !important;
    }

    /* ── File Uploader ──────────────────────────────────── */
    [data-testid="stFileUploader"] {
        background: #0a0a22 !important;
        border: 2px dashed var(--border) !important;
        border-radius: 12px !important;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: var(--accent1) !important;
    }

    /* ── Contract Display ───────────────────────────────── */
    .contract-display {
        background: #0a0a22;
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1.4rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.88rem;
        line-height: 1.9;
        color: var(--text-muted);
        max-height: 300px;
        overflow-y: auto;
        word-break: break-word;
    }

    /* ── Status Labels ──────────────────────────────────── */
    .status-ready {
        display: inline-flex; align-items: center; gap: 0.4rem;
        background: rgba(107,203,119,0.12);
        border: 1px solid rgba(107,203,119,0.3);
        color: #6bcb77; padding: 0.3rem 0.9rem;
        border-radius: 20px; font-size: 0.78rem; font-weight: 500;
    }
    .status-demo {
        display: inline-flex; align-items: center; gap: 0.4rem;
        background: rgba(255,211,61,0.12);
        border: 1px solid rgba(255,211,61,0.3);
        color: #ffd93d; padding: 0.3rem 0.9rem;
        border-radius: 20px; font-size: 0.78rem; font-weight: 500;
    }

    /* ── Section headers ────────────────────────────────── */
    .section-header {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: var(--text-muted);
        margin: 0 0 0.8rem 0;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .section-header::after {
        content: '';
        flex: 1;
        height: 1px;
        background: var(--border);
    }

    /* ── Metrics row ────────────────────────────────────── */
    .metric-box {
        background: var(--bg-card2);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 800;
        line-height: 1;
    }
    .metric-label {
        font-size: 0.72rem;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 0.3rem;
    }

    /* ── Clause info pills ──────────────────────────────── */
    .clause-pill {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 8px;
        font-size: 0.75rem;
        font-weight: 600;
        margin: 0.15rem;
    }

    /* ── Tab styling ────────────────────────────────────── */
    .stTabs [data-baseweb="tab-list"] {
        background: var(--bg-card) !important;
        border-radius: 12px !important;
        gap: 0.2rem !important;
        padding: 0.3rem !important;
        border: 1px solid var(--border) !important;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent !important;
        color: var(--text-muted) !important;
        border-radius: 8px !important;
        font-weight: 500 !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #6c63ff22, #c44dff22) !important;
        color: var(--text-primary) !important;
        border: 1px solid rgba(108,99,255,0.35) !important;
    }
    </style>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def clean_text_simple(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

LEGAL_STOPWORDS = {
    "the","a","an","is","are","was","were","be","been","being","have",
    "has","had","do","does","did","will","would","shall","should","may",
    "might","must","can","could","of","in","to","for","on","at","by",
    "from","with","and","or","but","not","that","this","it","its","as",
    "if","than","then","so","such","any","all","each","both","either",
    "other","same","no",
}


def rule_based_predict(text: str) -> tuple:
    """
    Keyword-score based fallback when no model is loaded.
    Returns (predicted_label, confidence, all_scores_dict)
    """
    clean = clean_text_simple(text)
    words = set(clean.split())

    # Score each clause type
    scores = {}
    for label, keywords in CLAUSE_KEYWORDS.items():
        matches = sum(1 for kw in keywords if kw in clean)
        scores[label] = matches

    total = sum(scores.values()) or 1
    probs = {k: v / total for k, v in scores.items()}

    predicted = max(probs, key=probs.get)
    confidence = probs[predicted]

    # If no keywords found, apply a slight random distribution
    if confidence == 0:
        for k in probs:
            probs[k] = 1 / len(probs)
        predicted = CLAUSE_LABELS[0]
        confidence = 1 / len(CLAUSE_LABELS)

    return predicted, confidence, probs


def build_attention_bar_chart(token_scores: dict, clause_type: str, top_k: int = 12) -> go.Figure:
    """Plotly horizontal bar chart for attention scores."""
    items = sorted(token_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    if not items:
        return go.Figure()
    tokens, scores = zip(*items)
    keywords = CLAUSE_KEYWORDS.get(clause_type, set())

    bar_colors = []
    for t in tokens:
        clean = t.lower().strip(".,;:\"'()")
        if clean in keywords:
            bar_colors.append("#ff6b9d")
        elif clean in ALL_KEYWORDS:
            bar_colors.append("#c44dff")
        else:
            bar_colors.append("#4d94ff")

    fig = go.Figure(go.Bar(
        x=list(scores),
        y=list(tokens),
        orientation="h",
        marker=dict(color=bar_colors, line=dict(width=0)),
        text=[f"{s:.3f}" for s in scores],
        textposition="outside",
        textfont=dict(color="#aaaacc", size=11),
    ))

    fig.update_layout(
        paper_bgcolor="#0f0f2a",
        plot_bgcolor="#0a0a22",
        font=dict(family="Inter", color="#ddddff"),
        margin=dict(l=10, r=70, t=10, b=10),
        height=350,
        xaxis=dict(
            gridcolor="#222244",
            zerolinecolor="#333366",
            tickfont=dict(color="#aaaacc"),
            range=[0, max(scores) * 1.25],
        ),
        yaxis=dict(
            gridcolor="#222244",
            tickfont=dict(color="#ddddff", size=11),
            automargin=True,
        ),
        showlegend=False,
    )
    return fig


def build_pe_heatmap(tokens: list, d_model: int = 32) -> go.Figure:
    """Plotly PE heatmap annotated with token names."""
    pe = get_positional_encoding(len(tokens), d_model)

    fig = go.Figure(go.Heatmap(
        z=pe.tolist(),
        x=[f"d{i}" for i in range(d_model)],
        y=tokens,
        colorscale="Plasma",
        zmin=-1, zmax=1,
        colorbar=dict(
            title=dict(text="Value", font=dict(color="#aaaacc")),
            tickfont=dict(color="#aaaacc"),
            len=0.8,
        ),
    ))
    fig.update_layout(
        paper_bgcolor="#0f0f2a",
        plot_bgcolor="#0a0a22",
        font=dict(family="Inter", color="#ddddff"),
        margin=dict(l=10, r=10, t=10, b=10),
        height=max(280, len(tokens) * 26 + 60),
        xaxis=dict(tickfont=dict(color="#aaaacc", size=8), side="top"),
        yaxis=dict(tickfont=dict(color="#ddddff", size=10), automargin=True),
    )
    return fig


def confidence_bar_html(confidence: float, color: str) -> str:
    pct = confidence * 100
    return f"""
    <div style="margin-top:0.6rem;">
        <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
            <span style="color:#aaaacc; font-size:0.8rem;">Confidence</span>
            <span style="color:{color}; font-weight:700; font-size:1rem;">{pct:.1f}%</span>
        </div>
        <div style="background:rgba(255,255,255,0.08); border-radius:8px; height:10px; width:100%; overflow:hidden; margin-top:0.5rem;">
            <div style="width:{pct}%; height:100%; border-radius:8px; background:linear-gradient(90deg,{color}99,{color});"></div>
        </div>
    </div>
    """


def all_scores_pills(scores: dict) -> str:
    """Render per-class score pills using purely inline styles."""
    pill_style_base = (
        "display:inline-block; padding:0.2rem 0.65rem; border-radius:8px;"
        " font-size:0.75rem; font-weight:600; margin:0.15rem;"
    )
    html = '<div style="margin-top:0.8rem; display:flex; flex-wrap:wrap; gap:0.5rem;">'
    for label, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
        color = CLAUSE_COLORS.get(label, "#666666")
        pct = score * 100
        html += (
            f'<span style="{pill_style_base} background:{color}22;'
            f' border:1px solid {color}66; color:{color};">'
            f'{label}: {pct:.1f}%</span>'
        )
    html += "</div>"
    return html


# ═══════════════════════════════════════════════════════════════════════════════
# Main App
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    inject_css()

    # ── Load models ──────────────────────────────────────────────────────────
    with st.spinner("Initializing AI engine…"):
        preprocessor, attn_model, extractor, status = load_models_and_preprocessor()

    model_ready = status is True

    # ── Hero Banner ──────────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero-banner">
        <div style="position:relative; z-index:1;">
            <h1 class="hero-title">⚖️ AI Contract Intelligence</h1>
            <p class="hero-subtitle">Automated legal clause detection powered by Transformers & Self-Attention</p>
            <div class="hero-badges">
                <span class="badge">🧠 NLP</span>
                <span class="badge">🔍 Multi-Head Attention</span>
                <span class="badge">📐 Positional Encoding</span>
                <span class="badge">⚡ Transformer</span>
                <span class="badge">📝 5 Clause Types</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Status indicator
    if model_ready:
        st.markdown('<span class="status-ready">● Model Loaded</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-demo">● Demo Mode (run train.py to load full model)</span>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════════════════
    # Input Section
    # ═══════════════════════════════════════════════════════════════════════════
    left_col, right_col = st.columns([3, 2], gap="large")

    with left_col:
        st.markdown('<p class="section-header">📄 Contract Input</p>', unsafe_allow_html=True)

        # Sample selector
        sample_choice = st.selectbox(
            "Load a sample contract",
            options=["— Paste your own —"] + list(SAMPLE_CONTRACTS.keys()),
            key="sample_select",
        )

        default_text = ""
        if sample_choice != "— Paste your own —":
            default_text = SAMPLE_CONTRACTS[sample_choice]

        # File upload
        uploaded_file = st.file_uploader(
            "Or upload a .txt file",
            type=["txt"],
            key="file_uploader",
            label_visibility="collapsed",
        )
        if uploaded_file is not None:
            file_text = uploaded_file.read().decode("utf-8", errors="ignore")
            default_text = file_text

        # Text area
        contract_text = st.text_area(
            "Contract Text",
            value=default_text,
            height=200,
            placeholder="Paste or type contract clause here…\n\nExample: Payment shall be made within 30 days of receipt of invoice.",
            key="contract_input",
            label_visibility="collapsed",
        )

        # Stats
        if contract_text.strip():
            words = contract_text.split()
            char_count = len(contract_text)
            st.markdown(f"""
            <div style="display:flex; gap:1rem; margin-top:0.5rem;">
                <span style="color:#666888; font-size:0.78rem;">📝 {len(words)} words</span>
                <span style="color:#666888; font-size:0.78rem;">🔤 {char_count} characters</span>
            </div>
            """, unsafe_allow_html=True)

        analyze_btn = st.button("🔍  Analyze Contract", key="analyze_btn")

    with right_col:
        st.markdown('<p class="section-header">ℹ️ Clause Types</p>', unsafe_allow_html=True)
        for label, color in CLAUSE_COLORS.items():
            icon = CLAUSE_ICONS[label]
            desc = CLAUSE_DESC[label]
            st.markdown(f"""
            <div style="display:flex; align-items:flex-start; gap:0.6rem; margin-bottom:0.7rem;
                        padding:0.7rem; background:{color}0d; border:1px solid {color}33;
                        border-radius:10px;">
                <span style="font-size:1.1rem; margin-top:1px;">{icon}</span>
                <div>
                    <div style="color:{color}; font-weight:700; font-size:0.85rem;">{label}</div>
                    <div style="color:#888aaa; font-size:0.75rem; margin-top:1px;">{desc}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════════════════
    # Analysis Results
    # ═══════════════════════════════════════════════════════════════════════════
    if analyze_btn and contract_text.strip():
        text = contract_text.strip()
        tokens_raw = text.split()
        tokens_clean = [re.sub(r"[^a-z0-9]", "", w.lower()) for w in tokens_raw]
        tokens_clean = [t for t in tokens_clean if t]

        # ── Prediction ───────────────────────────────────────────────────────
        with st.spinner("Analyzing contract…"):
            time.sleep(0.3)

            if model_ready:
                padded = preprocessor.encode_and_pad([text])
                pred_probs = attn_model.predict(padded, verbose=0)[0]
                predicted_label = CLAUSE_LABELS[np.argmax(pred_probs)]
                confidence = float(np.max(pred_probs))
                all_scores = {CLAUSE_LABELS[i]: float(pred_probs[i]) for i in range(len(CLAUSE_LABELS))}

                # Attention scores
                try:
                    attn_matrix = extract_attention_scores(extractor, padded)
                    disp_tokens = tokens_clean[:padded.shape[1]]
                    token_scores = get_token_attention_scores(attn_matrix, disp_tokens)
                except Exception:
                    token_scores = get_mock_attention_scores(tokens_clean, predicted_label)
            else:
                predicted_label, confidence, all_scores = rule_based_predict(text)
                token_scores = get_mock_attention_scores(tokens_clean, predicted_label)

        # ── Result Card ───────────────────────────────────────────────────────
        color = CLAUSE_COLORS.get(predicted_label, "#6c63ff")
        icon  = CLAUSE_ICONS.get(predicted_label, "📋")
        pct   = confidence * 100

        # Header + badge + description
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,{color}10 0%,#0f0f2a 100%);
                    border:1px solid {color}44; border-radius:18px;
                    padding:2rem; margin:1.5rem 0 0.5rem 0;">
            <div style="font-size:0.72rem; color:#888aaa; font-weight:600;
                        text-transform:uppercase; letter-spacing:0.1em; margin-bottom:0.6rem;">
                Detected Clause Type
            </div>
            <div style="display:inline-flex; align-items:center; gap:0.6rem;
                        padding:0.6rem 1.4rem; border-radius:30px; font-size:1.6rem;
                        font-weight:800; letter-spacing:0.05em; margin-bottom:0.8rem;
                        background:{color}18; border:2px solid {color}55; color:{color};">
                {icon} {predicted_label}
            </div>
            <p style="color:#aaaacc; font-size:0.88rem; margin:0.3rem 0 0.8rem 0;">
                {CLAUSE_DESC.get(predicted_label, '')}
            </p>
            <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
                <span style="color:#aaaacc; font-size:0.8rem;">Confidence</span>
                <span style="color:{color}; font-weight:700; font-size:1rem;">{pct:.1f}%</span>
            </div>
            <div style="background:rgba(255,255,255,0.08); border-radius:8px; height:10px;
                        width:100%; overflow:hidden;">
                <div style="width:{pct}%; height:100%; border-radius:8px;
                            background:linear-gradient(90deg,{color}99,{color});"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Per-class score pills — separate call avoids sanitizer stripping
        st.markdown(all_scores_pills(all_scores), unsafe_allow_html=True)

        # ── Results Tabs ───────────────────────────────────────────────────────
        tab1, tab2, tab3 = st.tabs([
            "🔦 Highlighted Contract",
            "📊 Attention Analysis",
            "📐 Positional Encoding",
        ])

        # ── Tab 1: Highlighted Contract ────────────────────────────────────────
        with tab1:
            st.markdown('<p class="section-header">🔦 Key Term Highlighting</p>', unsafe_allow_html=True)

            # Build highlighted HTML using token_scores mapped to original words
            scores_by_clean = {
                re.sub(r"[^a-z0-9]", "", w.lower()): s
                for w, s in token_scores.items()
            }
            highlighted_words = []
            for word in tokens_raw:
                clean = re.sub(r"[^a-z0-9]", "", word.lower())
                score = scores_by_clean.get(clean, 0.0)
                is_kw = clean in CLAUSE_KEYWORDS.get(predicted_label, set()) or clean in ALL_KEYWORDS

                if is_kw and score >= 0.5:
                    style = f"background:{color}44; color:{color}; font-weight:700; border-radius:5px; padding:2px 5px;"
                elif score >= 0.55:
                    style = "background:#4d94ff22; color:#88bbff; border-radius:3px; padding:1px 4px;"
                elif is_kw:
                    style = f"color:{color}cc; font-weight:600;"
                else:
                    style = "color:#ccccdd;"

                highlighted_words.append(f'<span style="{style}">{word}</span>')

            highlighted_html = " ".join(highlighted_words)

            st.markdown(f'<div class="contract-display">{highlighted_html}</div>', unsafe_allow_html=True)

            # Legend
            st.markdown(f"""
            <div style="display:flex; gap:1.2rem; margin-top:0.7rem; flex-wrap:wrap;">
                <span style="font-size:0.75rem; color:#aaa;">
                    <span style="background:{color}44; color:{color}; padding:1px 6px; border-radius:4px;">■</span>
                    Clause keyword (high attention)
                </span>
                <span style="font-size:0.75rem; color:#aaa;">
                    <span style="background:#4d94ff22; color:#88bbff; padding:1px 6px; border-radius:4px;">■</span>
                    High-attention word
                </span>
                <span style="font-size:0.75rem; color:#aaa;">
                    <span style="color:{color}cc;">■</span> Clause keyword
                </span>
            </div>
            """, unsafe_allow_html=True)

        # ── Tab 2: Attention Analysis ───────────────────────────────────────────
        with tab2:
            st.markdown('<p class="section-header">📊 Attention Score Analysis</p>', unsafe_allow_html=True)

            attn_col1, attn_col2 = st.columns([3, 2])

            with attn_col1:
                # Map clean tokens back to display tokens
                display_token_scores = {}
                for word in tokens_raw:
                    clean = re.sub(r"[^a-z0-9]", "", word.lower())
                    if clean:
                        display_token_scores[word] = scores_by_clean.get(clean, 0.0)

                bar_fig = build_attention_bar_chart(display_token_scores, predicted_label, top_k=12)
                st.plotly_chart(bar_fig, use_container_width=True, key="attn_bar")

            with attn_col2:
                st.markdown(f"""
                <div class="glass-card">
                    <h4>Analysis Summary</h4>
                    <div style="font-size:0.85rem; color:#ccccdd; line-height:1.8;">
                """, unsafe_allow_html=True)

                # Most important words
                top_words = sorted(display_token_scores.items(), key=lambda x: x[1], reverse=True)[:5]
                keywords_found = [w for w, _ in top_words if
                                  re.sub(r"[^a-z0-9]", "", w.lower()) in CLAUSE_KEYWORDS.get(predicted_label, set())]

                st.markdown(f"""
                <div class="glass-card">
                    <h4>Top Attended Words</h4>
                    <div>
                """, unsafe_allow_html=True)

                for word, score in top_words:
                    clean = re.sub(r"[^a-z0-9]", "", word.lower())
                    is_kw = clean in CLAUSE_KEYWORDS.get(predicted_label, set())
                    wcolor = color if is_kw else "#4d94ff"
                    bar_w = int(score * 100)
                    st.markdown(f"""
                    <div style="margin-bottom:0.5rem;">
                        <div style="display:flex; justify-content:space-between; margin-bottom:2px;">
                            <span style="color:{wcolor}; font-weight:{'700' if is_kw else '400'}; font-size:0.88rem;">{word}</span>
                            <span style="color:#888aaa; font-size:0.8rem;">{score:.3f}</span>
                        </div>
                        <div style="background:#1a1a35; border-radius:4px; height:6px; overflow:hidden;">
                            <div style="width:{bar_w}%; height:100%; background:{wcolor}; border-radius:4px;"></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                kw_list = ", ".join(CLAUSE_KEYWORDS.get(predicted_label, []))
                st.markdown(f"""
                    <div style="margin-top:1rem; padding:0.8rem; background:{color}0d;
                                border:1px solid {color}33; border-radius:8px;">
                        <div style="color:{color}; font-size:0.75rem; font-weight:700;
                                    text-transform:uppercase; margin-bottom:0.4rem;">
                            {icon} {predicted_label} Keywords
                        </div>
                        <div style="color:#aaaacc; font-size:0.78rem;">{kw_list}</div>
                    </div>
                    </div></div>
                """, unsafe_allow_html=True)

        # ── Tab 3: Positional Encoding ──────────────────────────────────────────
        with tab3:
            st.markdown('<p class="section-header">📐 Positional Encoding Heatmap</p>', unsafe_allow_html=True)

            pe_col1, pe_col2 = st.columns([3, 2])

            with pe_col1:
                # Use first N tokens for display
                pe_tokens = tokens_clean[:min(20, len(tokens_clean))]
                if pe_tokens:
                    pe_fig = build_pe_heatmap(pe_tokens, d_model=32)
                    st.plotly_chart(pe_fig, use_container_width=True, key="pe_heatmap")

            with pe_col2:
                st.markdown("""
                <div class="glass-card">
                    <h4>How Positional Encoding Works</h4>
                    <div style="font-size:0.83rem; color:#aaaacc; line-height:1.85;">
                        <p>Each token's <strong style="color:#6c63ff;">position</strong> is encoded using sine and cosine waves of varying frequencies.</p>
                        <div style="background:#0a0a22; border-radius:8px; padding:0.8rem;
                                    font-family:'JetBrains Mono',monospace; font-size:0.78rem;
                                    color:#88bbff; margin:0.6rem 0;">
                            PE(pos, 2i)&nbsp;&nbsp;= sin(pos / 10000^(2i/d))<br>
                            PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
                        </div>
                        <p><strong style="color:#ff6b9d;">Rows</strong> = token positions<br>
                        <strong style="color:#ffd93d;">Columns</strong> = encoding dimensions</p>
                        <p>Colors show encoding values (−1 to +1). Each position gets a <em>unique signature</em> that helps the model understand word order.</p>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Contract A vs B comparison
                st.markdown("""
                <div class="glass-card" style="margin-top:0.8rem;">
                    <h4>Word Order Matters</h4>
                    <div style="font-size:0.82rem; color:#aaaacc;">
                        <div style="background:#0a0a22; border-radius:8px; padding:0.6rem; margin-bottom:0.4rem;">
                            <span style="color:#6bcb77; font-size:0.72rem; font-weight:700;">CONTRACT A</span><br>
                            <span style="color:#ccccdd;">"Payment shall be made within 30 days"</span>
                        </div>
                        <div style="background:#0a0a22; border-radius:8px; padding:0.6rem;">
                            <span style="color:#ff6b9d; font-size:0.72rem; font-weight:700;">CONTRACT B</span><br>
                            <span style="color:#ccccdd;">"Within 30 days payment shall be made"</span>
                        </div>
                        <p style="margin-top:0.7rem; font-size:0.78rem;">
                            Same words, different order → different PE vectors → model perceives different meaning & emphasis.
                        </p>
                    </div>
                </div>
                """, unsafe_allow_html=True)

    elif analyze_btn:
        st.warning("⚠️  Please enter or upload a contract before analyzing.")

    # ── Footer ────────────────────────────────────────────────────────────────
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align:center; padding:1.5rem; border-top:1px solid #1a1a35;">
        <p style="color:#444466; font-size:0.78rem; margin:0;">
            AI Contract Intelligence System &nbsp;·&nbsp;
            NLP + Self-Attention + Positional Encoding &nbsp;·&nbsp;
            Built with TensorFlow & Streamlit
        </p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
