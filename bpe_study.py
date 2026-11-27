"""Minimal BPE trainer and morphological fertility analyzer."""
from __future__ import annotations
from collections import Counter
from typing import Dict, List, Sequence, Tuple


def learn_bpe(words: Sequence[str], num_merges: int) -> List[Tuple[str, str]]:
    vocab: Dict[Tuple[str, ...], int] = Counter(tuple(list(w) + ['</w>']) for w in words if w)
    merges: List[Tuple[str, str]] = []
    for _ in range(num_merges):
        pairs: Counter[Tuple[str, str]] = Counter()
        for sym, freq in vocab.items():
            for i in range(len(sym) - 1):
                pairs[(sym[i], sym[i + 1])] += freq
        if not pairs:
            break
        best = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))[0]
        if pairs[best] < 2:
            break
        merges.append(best)
        new_vocab: Dict[Tuple[str, ...], int] = {}
        a, b = best
        merged = a + b
        for sym, freq in vocab.items():
            out = []
            i = 0
            while i < len(sym):
                if i < len(sym) - 1 and sym[i] == a and sym[i + 1] == b:
                    out.append(merged)
                    i += 2
                else:
                    out.append(sym[i])
                    i += 1
            new_vocab[tuple(out)] = freq
        vocab = new_vocab
    return merges


def encode_word(word: str, merges: Sequence[Tuple[str, str]]) -> List[str]:
    symbols = list(word) + ['</w>']
    for a, b in merges:
        out = []
        i = 0
        while i < len(symbols):
            if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        symbols = out
    return symbols


def fertility_stats(words: Sequence[str], merges: Sequence[Tuple[str, str]]) -> Dict[str, float]:
    encoded = [encode_word(w, merges) for w in words if w]
    total_tokens = sum(len(e) for e in encoded)
    total_chars = sum(len(w) for w in words if w)
    split_words = sum(1 for e in encoded if len(e) > 1)
    n = len(encoded)
    return {
        'fertility': round(total_tokens / n, 4) if n else 0.0,
        'chars_per_token': round(total_chars / total_tokens, 4) if total_tokens else 0.0,
        'continued_word_rate': round(split_words / n, 4) if n else 0.0,
    }
