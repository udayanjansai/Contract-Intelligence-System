"""
Model Architectures for Contract Intelligence System
Task 3: Baseline Model  (Embedding → Dense)
Task 4: Attention Model (Embedding → MultiHeadAttention → Dense)
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from typing import Tuple, Optional

# ─── Clause Labels ────────────────────────────────────────────────────────────
CLAUSE_LABELS = ["Termination", "Payment", "Confidentiality", "Liability", "NonCompete"]
NUM_CLASSES = len(CLAUSE_LABELS)


# ═══════════════════════════════════════════════════════════════════════════════
# Task 3: Baseline Model
# Architecture: Input → Embedding → GlobalAvgPool → Dense → Output
# ═══════════════════════════════════════════════════════════════════════════════

def build_baseline_model(
    vocab_size: int,
    embedding_dim: int = 64,
    max_len: int = 64,
    num_classes: int = NUM_CLASSES,
    hidden_units: int = 128,
) -> keras.Model:
    """
    Baseline model: simple embedding + dense classifier.
    No attention mechanism — serves as performance benchmark.
    
    Architecture:
        Input (max_len,)
        ↓
        Embedding (vocab_size, embedding_dim)  — learns word vectors
        ↓
        GlobalAveragePooling1D                 — collapses sequence to vector
        ↓
        Dense(hidden_units, relu)              — non-linear feature mapping
        ↓
        Dropout(0.3)
        ↓
        Dense(num_classes, softmax)            — clause type probabilities
    """
    inputs = keras.Input(shape=(max_len,), name="token_ids")
    x = layers.Embedding(
        input_dim=vocab_size,
        output_dim=embedding_dim,
        mask_zero=True,                        # ignore PAD tokens
        name="embedding",
    )(inputs)
    x = layers.GlobalAveragePooling1D(name="global_avg_pool")(x)
    x = layers.Dense(hidden_units, activation="relu", name="hidden_dense")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)

    model = keras.Model(inputs, outputs, name="baseline_model")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ═══════════════════════════════════════════════════════════════════════════════
# Task 4: Self-Attention Model
# Architecture: Input → Embedding → PE → MultiHeadAttention → Dense → Output
# ═══════════════════════════════════════════════════════════════════════════════

class PositionalEmbedding(layers.Layer):
    """
    Combines token embeddings with sinusoidal positional encodings.
    This layer injects order information into the model.
    """

    def __init__(self, vocab_size: int, embedding_dim: int, max_len: int, **kwargs):
        super().__init__(**kwargs)
        self.embedding = layers.Embedding(vocab_size, embedding_dim, mask_zero=True)
        self.embedding_dim = embedding_dim
        self.max_len = max_len

    def _positional_encoding(self, seq_len: int) -> tf.Tensor:
        positions = np.arange(seq_len)[:, np.newaxis]
        dims = np.arange(0, self.embedding_dim, 2)
        div_term = np.power(10000.0, dims / self.embedding_dim)

        pe = np.zeros((seq_len, self.embedding_dim))
        pe[:, 0::2] = np.sin(positions / div_term)
        pe[:, 1::2] = np.cos(positions / div_term)
        return tf.cast(pe[np.newaxis, :, :], dtype=tf.float32)  # (1, seq_len, d_model)

    def call(self, token_ids):
        seq_len = tf.shape(token_ids)[1]
        x = self.embedding(token_ids)
        pe = self._positional_encoding(self.max_len)[:, :seq_len, :]
        return x + pe

    def compute_mask(self, inputs, mask=None):
        return self.embedding.compute_mask(inputs, mask)


class TransformerBlock(layers.Layer):
    """
    Single Transformer encoder block:
        MultiHeadAttention → Add & Norm → FFN → Add & Norm
    """

    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int, dropout: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads)
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(embed_dim),
        ])
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = layers.Dropout(dropout)
        self.drop2 = layers.Dropout(dropout)

    def call(self, x, training=False):
        attn_output = self.att(x, x, training=training)
        x = self.norm1(x + self.drop1(attn_output, training=training))
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.drop2(ffn_output, training=training))
        return x


def build_attention_model(
    vocab_size: int,
    embedding_dim: int = 64,
    max_len: int = 64,
    num_heads: int = 4,
    ff_dim: int = 128,
    num_classes: int = NUM_CLASSES,
) -> keras.Model:
    """
    Transformer-based attention model for clause classification.
    
    Architecture:
        Input (max_len,)
        ↓
        PositionalEmbedding                    — word + position info
        ↓
        TransformerBlock (MultiHeadAttention)  — attends to all positions
        ↓
        GlobalAveragePooling1D                 — aggregate sequence
        ↓
        Dense(64, relu) → Dropout(0.3)
        ↓
        Dense(num_classes, softmax)            — clause probabilities
    """
    inputs = keras.Input(shape=(max_len,), name="token_ids")
    x = PositionalEmbedding(vocab_size, embedding_dim, max_len, name="pos_emb")(inputs)
    x = TransformerBlock(embedding_dim, num_heads, ff_dim, name="transformer")(x)
    x = layers.GlobalAveragePooling1D(name="global_avg_pool")(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)

    model = keras.Model(inputs, outputs, name="attention_model")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=5e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ═══════════════════════════════════════════════════════════════════════════════
# Attention Extractor — extracts attention weights at inference time
# ═══════════════════════════════════════════════════════════════════════════════

def get_attention_model_with_weights(
    vocab_size: int,
    embedding_dim: int = 64,
    max_len: int = 64,
    num_heads: int = 4,
    ff_dim: int = 128,
    num_classes: int = NUM_CLASSES,
) -> Tuple[keras.Model, keras.Model]:
    """
    Returns (full_model, attention_extractor_model).
    The extractor model outputs attention weights for visualization.
    """
    inputs = keras.Input(shape=(max_len,), name="token_ids")
    emb = PositionalEmbedding(vocab_size, embedding_dim, max_len, name="pos_emb")(inputs)

    # Build attention layer separately to capture weights
    mha = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=embedding_dim // num_heads,
        name="mha",
    )
    attn_output, attn_weights = mha(emb, emb, return_attention_scores=True)

    norm1 = layers.LayerNormalization(epsilon=1e-6)(emb + attn_output)
    ffn = keras.Sequential([
        layers.Dense(ff_dim, activation="relu"),
        layers.Dense(embedding_dim),
    ], name="ffn")(norm1)
    norm2 = layers.LayerNormalization(epsilon=1e-6)(norm1 + ffn)

    pooled = layers.GlobalAveragePooling1D()(norm2)
    dense = layers.Dense(64, activation="relu")(pooled)
    drop = layers.Dropout(0.3)(dense)
    outputs = layers.Dense(num_classes, activation="softmax", name="output")(drop)

    full_model = keras.Model(inputs, outputs, name="attention_model")
    full_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=5e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Extractor: same input, outputs (predictions, attention_weights)
    extractor = keras.Model(inputs, [outputs, attn_weights], name="attn_extractor")
    return full_model, extractor
