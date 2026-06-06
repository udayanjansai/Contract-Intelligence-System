"""
Training Pipeline — Trains both Baseline and Attention models.
Saves models + tokenizer to models/ directory.
Prints evaluation metrics: Accuracy, Precision, Recall, F1.
"""

import os
import sys
import numpy as np
import pandas as pd
import pickle

# Allow imports from parent directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support
import tensorflow as tf
from tensorflow import keras

from src.preprocessor import ContractPreprocessor
from src.models import (
    build_baseline_model,
    get_attention_model_with_weights,
    CLAUSE_LABELS,
)

# ─── Configuration ─────────────────────────────────────────────────────────────
VOCAB_SIZE   = 3000
MAX_LEN      = 64
EMBED_DIM    = 64
BATCH_SIZE   = 32
DATA_PATH    = "data/contracts_dataset.csv"
MODELS_DIR   = "models"


def load_or_generate_data() -> pd.DataFrame:
    """Load dataset, or generate it if not found."""
    if os.path.exists(DATA_PATH):
        print(f"[Data] Loading from {DATA_PATH}")
        return pd.read_csv(DATA_PATH)
    else:
        print("[Data] Dataset not found -- generating synthetic dataset...")
        sys.path.insert(0, "data")
        from generate_dataset import generate_dataset
        df = generate_dataset(n_per_class=200)
        os.makedirs("data", exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
        return df


def evaluate_model(model, X_test, y_test, model_name: str) -> dict:
    """Evaluate and print classification metrics."""
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )

    print(f"\n{'='*60}")
    print(f"  {model_name} -- Evaluation Metrics")
    print(f"{'='*60}")
    print(f"  Accuracy  : {accuracy:.4f}  ({accuracy*100:.2f}%)")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"\n  Per-Class Report:")
    print(classification_report(y_test, y_pred, target_names=CLAUSE_LABELS, zero_division=0))
    print(f"{'='*60}\n")

    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}


def train():
    """Full training pipeline."""
    os.makedirs(MODELS_DIR, exist_ok=True)

    # ── 1. Load Data ──────────────────────────────────────────────────────────
    df = load_or_generate_data()
    print(f"[Data] Total samples: {len(df)}")
    print(f"[Data] Class distribution:\n{df['clause_type'].value_counts()}\n")

    texts  = df["text"].tolist()
    labels = df["label"].values

    # ── 2. Preprocess ─────────────────────────────────────────────────────────
    preprocessor = ContractPreprocessor(vocab_size=VOCAB_SIZE, max_len=MAX_LEN)
    preprocessor.build_vocabulary(texts)
    X = preprocessor.encode_and_pad(texts)
    y = labels

    print(f"[Prep] Input shape: {X.shape}")
    print(f"[Prep] Vocabulary size: {len(preprocessor.word2idx)}")
    oov = preprocessor.get_oov_rate(texts)
    print(f"[Prep] OOV rate on training corpus: {oov:.2%}")

    # Train/Val/Test split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    print(f"[Split] Train:{len(X_train)} | Val:{len(X_val)} | Test:{len(X_test)}")

    # ── 3. Save Preprocessor ──────────────────────────────────────────────────
    preprocessor.save(f"{MODELS_DIR}/tokenizer.pkl")

    # ── 4. Train Baseline Model (fast convergence, tight callbacks) ───────────
    print("\n[Train] Training Baseline Model...")
    baseline_callbacks = [
        keras.callbacks.EarlyStopping(
            patience=5, restore_best_weights=True, monitor="val_loss"
        ),
        keras.callbacks.ReduceLROnPlateau(
            patience=3, factor=0.5, monitor="val_loss", verbose=0
        ),
    ]
    baseline = build_baseline_model(
        vocab_size=VOCAB_SIZE, embedding_dim=EMBED_DIM, max_len=MAX_LEN
    )
    baseline.summary()
    baseline.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=30,
        batch_size=BATCH_SIZE,
        callbacks=baseline_callbacks,
        verbose=1,
    )
    baseline_metrics = evaluate_model(baseline, X_test, y_test, "Baseline Model")
    baseline.save(f"{MODELS_DIR}/baseline_model.keras")
    print(f"[Save] Baseline model -> {MODELS_DIR}/baseline_model.keras")

    # ── 5. Train Attention Model (needs more patience to converge) ────────────
    print("\n[Train] Training Attention Model...")

    # Transformers need a warmup period — use larger patience + more epochs
    attn_callbacks = [
        keras.callbacks.EarlyStopping(
            patience=15,               # much more patient
            restore_best_weights=True,
            monitor="val_accuracy",    # monitor accuracy, not loss
            mode="max",
        ),
        keras.callbacks.ReduceLROnPlateau(
            patience=6,
            factor=0.5,
            monitor="val_accuracy",
            mode="max",
            min_lr=1e-6,
            verbose=0,
        ),
    ]

    attn_model, extractor = get_attention_model_with_weights(
        vocab_size=VOCAB_SIZE, embedding_dim=EMBED_DIM, max_len=MAX_LEN,
        num_heads=4, ff_dim=128,
    )
    attn_model.summary()
    attn_model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=60,                     # enough epochs to converge
        batch_size=16,                 # smaller batch for better gradient signal
        callbacks=attn_callbacks,
        verbose=1,
    )
    attn_metrics = evaluate_model(attn_model, X_test, y_test, "Attention Model")
    attn_model.save(f"{MODELS_DIR}/attention_model.keras")
    print(f"[Save] Attention model -> {MODELS_DIR}/attention_model.keras")

    extractor.save(f"{MODELS_DIR}/attention_extractor.keras")
    print(f"[Save] Attention extractor -> {MODELS_DIR}/attention_extractor.keras")

    # ── 6. Summary Comparison ─────────────────────────────────────────────────
    print("\n" + "="*58)
    print("  Model Comparison Summary")
    print("="*58)
    print(f"  {'Metric':<15} {'Baseline':>12} {'Attention':>12}")
    print("-"*58)
    for metric in ["accuracy", "precision", "recall", "f1"]:
        b = baseline_metrics[metric]
        a = attn_metrics[metric]
        print(f"  {metric.capitalize():<15} {b:>12.4f} {a:>12.4f}")
    print("="*58 + "\n")

    # Save metrics
    metrics_df = pd.DataFrame([
        {"model": "Baseline", **baseline_metrics},
        {"model": "Attention", **attn_metrics},
    ])
    metrics_df.to_csv(f"{MODELS_DIR}/metrics.csv", index=False)
    print(f"[Save] Metrics -> {MODELS_DIR}/metrics.csv")

    return preprocessor, baseline, attn_model, extractor


if __name__ == "__main__":
    train()
