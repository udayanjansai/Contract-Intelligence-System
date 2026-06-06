"""
Text Preprocessor for Contract Intelligence System
Handles: Cleaning, Tokenization, Vocabulary, Padding, OOV
"""

import re
import pickle
import numpy as np
from collections import Counter
from typing import List, Tuple, Dict, Optional
import os

# ─── Constants ────────────────────────────────────────────────────────────────
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
DEFAULT_VOCAB_SIZE = 5000
DEFAULT_MAX_LEN = 64

LEGAL_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall",
    "should", "may", "might", "must", "can", "could", "of", "in", "to",
    "for", "on", "at", "by", "from", "with", "and", "or", "but", "not",
    "that", "this", "it", "its", "as", "if", "than", "then", "so", "such",
    "any", "all", "each", "both", "either", "other", "same", "no",
}


class ContractPreprocessor:
    """
    Full NLP preprocessing pipeline for legal contracts.
    
    Why padding is required?
    ─────────────────────────
    Neural networks process fixed-size tensors. Since contracts vary in length,
    we pad shorter sequences with zeros and truncate longer ones, ensuring
    all inputs to the model have identical shape (max_len,).
    
    Why vocabulary size matters?
    ─────────────────────────────
    A large vocabulary increases memory and computation. A small vocabulary
    increases OOV (out-of-vocabulary) collisions, hurting accuracy. We balance
    this by selecting top-N most frequent words and mapping rare words to <UNK>.
    """

    def __init__(
        self,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        max_len: int = DEFAULT_MAX_LEN,
        remove_stopwords: bool = False,
    ):
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.remove_stopwords = remove_stopwords

        # Vocabulary mappings
        self.word2idx: Dict[str, int] = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        self.idx2word: Dict[int, str] = {0: PAD_TOKEN, 1: UNK_TOKEN}
        self.word_freq: Counter = Counter()
        self.fitted = False

    # ── Cleaning ──────────────────────────────────────────────────────────────
    def clean_text(self, text: str) -> str:
        """
        Clean raw contract text:
        1. Lowercase
        2. Remove special characters (keep alphanumerics + spaces)
        3. Collapse whitespace
        4. Optionally remove stopwords
        """
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        if self.remove_stopwords:
            tokens = [w for w in text.split() if w not in LEGAL_STOPWORDS]
            text = " ".join(tokens)
        return text

    # ── Tokenization ──────────────────────────────────────────────────────────
    def tokenize(self, text: str) -> List[str]:
        """Simple whitespace tokenizer after cleaning."""
        return self.clean_text(text).split()

    # ── Vocabulary Building ───────────────────────────────────────────────────
    def build_vocabulary(self, texts: List[str]) -> None:
        """
        Build vocabulary from corpus.
        Only the top (vocab_size - 2) words are kept.
        Index 0 = <PAD>, Index 1 = <UNK>.
        """
        for text in texts:
            tokens = self.tokenize(text)
            self.word_freq.update(tokens)

        # Select top-N most frequent words
        most_common = self.word_freq.most_common(self.vocab_size - 2)
        for idx, (word, _) in enumerate(most_common, start=2):
            self.word2idx[word] = idx
            self.idx2word[idx] = word

        self.fitted = True
        print(f"[Vocab] Built vocabulary with {len(self.word2idx)} tokens")
        print(f"[Vocab] OOV will map to '{UNK_TOKEN}' (index 1)")

    # ── Encoding ──────────────────────────────────────────────────────────────
    def encode(self, text: str) -> List[int]:
        """Convert text to integer sequence using vocabulary."""
        if not self.fitted:
            raise RuntimeError("Call build_vocabulary() before encoding.")
        tokens = self.tokenize(text)
        return [self.word2idx.get(token, 1) for token in tokens]  # 1 = UNK

    def decode(self, indices: List[int]) -> str:
        """Convert integer sequence back to text."""
        return " ".join(self.idx2word.get(i, UNK_TOKEN) for i in indices if i != 0)

    # ── Padding ───────────────────────────────────────────────────────────────
    def pad_sequence(self, sequence: List[int]) -> List[int]:
        """
        Pad or truncate sequence to max_len.
        
        Why padding?
        ─────────────
        Neural networks require fixed-size inputs. Padding adds zeros to
        short sequences; truncation removes tokens from long ones.
        The embedding layer ignores pad tokens (index 0).
        """
        if len(sequence) >= self.max_len:
            return sequence[: self.max_len]
        return sequence + [0] * (self.max_len - len(sequence))

    def encode_and_pad(self, texts: List[str]) -> np.ndarray:
        """Encode + pad a list of texts → numpy array of shape (N, max_len)."""
        sequences = [self.encode(t) for t in texts]
        padded = [self.pad_sequence(s) for s in sequences]
        return np.array(padded, dtype=np.int32)

    # ── Stats ─────────────────────────────────────────────────────────────────
    def get_sequence_lengths(self, texts: List[str]) -> List[int]:
        """Return token counts for each text (before padding)."""
        return [len(self.tokenize(t)) for t in texts]

    def get_oov_rate(self, texts: List[str]) -> float:
        """Fraction of tokens that map to <UNK>."""
        total, oov = 0, 0
        for text in texts:
            tokens = self.tokenize(text)
            for t in tokens:
                total += 1
                if t not in self.word2idx:
                    oov += 1
        return oov / total if total > 0 else 0.0

    # ── Persistence ───────────────────────────────────────────────────────────
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"[Preprocessor] Saved to {path}")

    @staticmethod
    def load(path: str) -> "ContractPreprocessor":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        print(f"[Preprocessor] Loaded from {path}")
        return obj
