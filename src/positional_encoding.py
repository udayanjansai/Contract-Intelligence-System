"""
Positional Encoding — Implemented from scratch.
Based on: "Attention Is All You Need" (Vaswani et al., 2017)

Formula:
  PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
  PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from typing import Optional


def get_positional_encoding(seq_len: int, d_model: int) -> np.ndarray:
    """
    Compute positional encoding matrix.
    
    Args:
        seq_len  : Length of the sequence (number of positions)
        d_model  : Dimension of the model (embedding size)
    
    Returns:
        PE matrix of shape (seq_len, d_model)
    
    Intuition:
    ──────────
    Each position gets a unique vector using sine/cosine waves of different
    frequencies. Lower dimensions capture fine-grained position differences;
    higher dimensions capture coarser patterns. The model can attend to
    relative positions because sin(a+b) can be expressed as a linear function
    of sin(a) and cos(a).
    """
    pe = np.zeros((seq_len, d_model))
    positions = np.arange(seq_len)[:, np.newaxis]          # (seq_len, 1)
    div_term = np.power(
        10000.0, np.arange(0, d_model, 2) / d_model
    )                                                       # (d_model/2,)

    pe[:, 0::2] = np.sin(positions / div_term)             # even indices → sin
    pe[:, 1::2] = np.cos(positions / div_term)             # odd indices  → cos

    return pe


def visualize_pe_heatmap(
    seq_len: int = 20,
    d_model: int = 64,
    title: str = "Positional Encoding Heatmap",
    figsize: tuple = (14, 6),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Generate a heatmap visualizing the positional encoding matrix.
    
    Rows    = positions (0, 1, 2, ...)
    Columns = encoding dimensions
    Color   = encoding value (−1 to +1)
    """
    pe = get_positional_encoding(seq_len, d_model)

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    fig.patch.set_facecolor("#0f0f1a")

    # ── Full PE Heatmap ──
    ax1 = axes[0]
    ax1.set_facecolor("#0f0f1a")
    im = ax1.imshow(pe, cmap="RdYlBu_r", aspect="auto", vmin=-1, vmax=1)
    ax1.set_title("Full Positional Encoding", color="white", fontsize=13, pad=10)
    ax1.set_xlabel("Encoding Dimension", color="#aaaacc", fontsize=10)
    ax1.set_ylabel("Sequence Position", color="#aaaacc", fontsize=10)
    ax1.tick_params(colors="#aaaacc")
    for spine in ax1.spines.values():
        spine.set_edgecolor("#333355")
    plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04).ax.yaxis.set_tick_params(color="white")

    # ── Per-Position Line Plot (first 5 positions) ──
    ax2 = axes[1]
    ax2.set_facecolor("#0f0f1a")
    colors = ["#ff6b9d", "#c44dff", "#4d94ff", "#00e5ff", "#ffd700"]
    for pos in range(min(5, seq_len)):
        ax2.plot(pe[pos], color=colors[pos], linewidth=1.8,
                 label=f"Position {pos}", alpha=0.9)
    ax2.set_title("PE Values per Position (first 5)", color="white", fontsize=13, pad=10)
    ax2.set_xlabel("Encoding Dimension", color="#aaaacc", fontsize=10)
    ax2.set_ylabel("Encoding Value", color="#aaaacc", fontsize=10)
    ax2.tick_params(colors="#aaaacc")
    ax2.set_facecolor("#0f0f1a")
    for spine in ax2.spines.values():
        spine.set_edgecolor("#333355")
    legend = ax2.legend(facecolor="#1a1a2e", edgecolor="#444466", labelcolor="white",
                        fontsize=9)

    fig.suptitle(title, color="white", fontsize=15, y=1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
    return fig


def get_pe_for_tokens(tokens: list, d_model: int = 64) -> np.ndarray:
    """Return positional encoding rows for a given list of tokens."""
    return get_positional_encoding(len(tokens), d_model)


def visualize_pe_for_sequence(
    tokens: list,
    d_model: int = 32,
    title: str = "Positional Encoding for Input Sequence",
    figsize: tuple = (12, 5),
) -> plt.Figure:
    """
    Show PE heatmap annotated with actual token names on the y-axis.
    """
    pe = get_positional_encoding(len(tokens), d_model)

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#0f0f1a")
    ax.set_facecolor("#0f0f1a")

    im = ax.imshow(pe, cmap="plasma", aspect="auto", vmin=-1, vmax=1)
    ax.set_yticks(range(len(tokens)))
    ax.set_yticklabels(tokens, color="#ddddff", fontsize=9)
    ax.set_xlabel("Encoding Dimension", color="#aaaacc", fontsize=10)
    ax.set_title(title, color="white", fontsize=13, pad=10)
    ax.tick_params(axis="x", colors="#aaaacc")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="white")
    cbar.ax.set_ylabel("Value", color="white", fontsize=9)

    plt.tight_layout()
    return fig
