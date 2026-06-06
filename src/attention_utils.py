"""
Attention Utilities — Extract and visualize attention scores from the model.
Task 7: Attention Analysis
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import List, Tuple, Dict, Optional
import tensorflow as tf


# ── Key legal terms by clause type ────────────────────────────────────────────
CLAUSE_KEYWORDS = {
    "Termination":     ["terminate", "termination", "cancel", "expire", "notice", "breach", "end"],
    "Payment":         ["payment", "pay", "invoice", "amount", "fee", "due", "transfer", "cost"],
    "Confidentiality": ["confidential", "disclose", "secret", "proprietary", "nda", "privacy", "sensitive"],
    "Liability":       ["liable", "liability", "damages", "indemnify", "claim", "loss", "limit"],
    "NonCompete":      ["compete", "non-compete", "noncompete", "solicitation", "restrict", "prohibit"],
}

ALL_KEYWORDS = {kw for kws in CLAUSE_KEYWORDS.values() for kw in kws}


def extract_attention_scores(
    extractor_model,
    padded_input: np.ndarray,
    head_idx: int = 0,
) -> np.ndarray:
    """
    Run the attention extractor model and return attention weights
    for a specific head.
    
    Args:
        extractor_model : Keras model returning (preds, attn_weights)
        padded_input    : Shape (1, max_len)
        head_idx        : Which attention head to visualize (0-indexed)
    
    Returns:
        attention_matrix : Shape (max_len, max_len) for the chosen head
    """
    _, attn_weights = extractor_model.predict(padded_input, verbose=0)
    # attn_weights shape: (batch, heads, seq_len, seq_len)
    return attn_weights[0, head_idx, :, :]  # (seq_len, seq_len)


def get_token_attention_scores(
    attention_matrix: np.ndarray,
    tokens: List[str],
    strategy: str = "mean_rows",
) -> Dict[str, float]:
    """
    Aggregate attention matrix into per-token importance scores.
    
    strategy options:
      - 'mean_rows'  : mean attention each token receives (column-wise)
      - 'mean_cols'  : mean attention each token pays (row-wise)
      - 'cls_row'    : attention from first token (like BERT CLS)
    """
    n = len(tokens)
    matrix = attention_matrix[:n, :n]

    if strategy == "mean_rows":
        scores = matrix.mean(axis=0)
    elif strategy == "mean_cols":
        scores = matrix.mean(axis=1)
    else:
        scores = matrix[0, :]

    # Normalize to [0, 1]
    if scores.max() > scores.min():
        scores = (scores - scores.min()) / (scores.max() - scores.min())

    return {token: float(score) for token, score in zip(tokens, scores)}


def visualize_attention_bar(
    token_scores: Dict[str, float],
    clause_type: str,
    top_k: int = 10,
    figsize: tuple = (10, 5),
) -> plt.Figure:
    """
    Bar chart: top-K words by attention score with keyword highlighting.
    """
    # Sort by score
    sorted_items = sorted(token_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    tokens, scores = zip(*sorted_items) if sorted_items else ([], [])

    keywords = CLAUSE_KEYWORDS.get(clause_type, set())
    colors = []
    for t in tokens:
        if t in keywords:
            colors.append("#ff6b9d")   # keyword — pink
        elif t in ALL_KEYWORDS:
            colors.append("#c44dff")   # other clause keyword — purple
        else:
            colors.append("#4d94ff")   # regular token — blue

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#0f0f1a")
    ax.set_facecolor("#0f0f1a")

    bars = ax.barh(range(len(tokens)), scores, color=colors, edgecolor="none", height=0.65)
    ax.set_yticks(range(len(tokens)))
    ax.set_yticklabels(tokens, color="#ddddff", fontsize=11)
    ax.set_xlabel("Attention Score", color="#aaaacc", fontsize=10)
    ax.set_title(f"Top {top_k} Words by Attention — {clause_type}", color="white", fontsize=13)
    ax.tick_params(axis="x", colors="#aaaacc")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")

    # Add score labels
    for i, (bar, score) in enumerate(zip(bars, scores)):
        ax.text(score + 0.01, i, f"{score:.3f}", va="center", color="#aaaacc", fontsize=9)

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor="#ff6b9d", label="Clause Keyword"),
        mpatches.Patch(facecolor="#c44dff", label="Related Keyword"),
        mpatches.Patch(facecolor="#4d94ff", label="Other Token"),
    ]
    ax.legend(handles=legend_elements, loc="lower right",
              facecolor="#1a1a2e", edgecolor="#444466", labelcolor="white", fontsize=9)

    plt.tight_layout()
    return fig


def visualize_attention_heatmap(
    attention_matrix: np.ndarray,
    tokens: List[str],
    figsize: tuple = (10, 8),
) -> plt.Figure:
    """Full attention matrix heatmap (token × token)."""
    n = min(len(tokens), attention_matrix.shape[0])
    matrix = attention_matrix[:n, :n]
    tok = tokens[:n]

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#0f0f1a")
    ax.set_facecolor("#0f0f1a")

    im = ax.imshow(matrix, cmap="magma", aspect="auto")
    ax.set_xticks(range(n))
    ax.set_xticklabels(tok, rotation=45, ha="right", color="#ddddff", fontsize=8)
    ax.set_yticks(range(n))
    ax.set_yticklabels(tok, color="#ddddff", fontsize=8)
    ax.set_title("Attention Score Matrix (Token × Token)", color="white", fontsize=13, pad=10)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.tight_layout()
    return fig


def highlight_text_html(
    text: str,
    token_scores: Dict[str, float],
    clause_type: str,
    threshold: float = 0.5,
) -> str:
    """
    Return HTML string with important words highlighted.
    High-attention + keyword words get bright highlight.
    """
    keywords = CLAUSE_KEYWORDS.get(clause_type, set())
    words = text.split()
    html_parts = []

    for word in words:
        clean = word.lower().strip(".,;:\"'()[]")
        score = token_scores.get(clean, 0.0)
        is_kw = clean in keywords or clean in ALL_KEYWORDS

        if is_kw and score >= threshold:
            style = "background-color:#ff6b9d33; color:#ff6b9d; font-weight:700; border-radius:4px; padding:1px 4px;"
        elif score >= threshold:
            style = "background-color:#4d94ff22; color:#88bbff; border-radius:3px; padding:1px 3px;"
        elif is_kw:
            style = "color:#c44dff; font-weight:600;"
        else:
            style = "color:#ccccdd;"

        html_parts.append(f'<span style="{style}">{word}</span>')

    return " ".join(html_parts)


def get_mock_attention_scores(tokens: List[str], clause_type: str) -> Dict[str, float]:
    """
    Fallback: rule-based attention simulation when extractor not available.
    Useful for demonstration without a trained model.
    """
    keywords = CLAUSE_KEYWORDS.get(clause_type, set())
    scores = {}
    for token in tokens:
        clean = token.lower().strip(".,;:\"'()")
        if clean in keywords:
            scores[token] = np.random.uniform(0.75, 1.0)
        elif clean in ALL_KEYWORDS:
            scores[token] = np.random.uniform(0.4, 0.75)
        else:
            scores[token] = np.random.uniform(0.0, 0.35)

    # Normalize
    vals = list(scores.values())
    min_v, max_v = min(vals), max(vals)
    if max_v > min_v:
        scores = {k: (v - min_v) / (max_v - min_v) for k, v in scores.items()}
    return scores
