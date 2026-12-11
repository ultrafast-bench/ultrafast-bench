"""Engram n-gram hash tables (token map, multipliers, primes, offsets).  Host-side, built once at load.
Transcribed from SGLang v0.5.21 srt/layers/engram.py (EngramLayout / EngramHasher / compute_hash_multipliers /
build_compressed_token_map) so the hash ids are identical; importing that module would pull in SGLang's
scheduler and executor layers."""
from __future__ import annotations

import numpy as np
import torch

_MILLER_RABIN_WITNESSES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
MM_PAD_SHIFT_VALUE = 1_000_000  # sglang.srt.managers.schedule_batch.MM_PAD_SHIFT_VALUE


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in _MILLER_RABIN_WITNESSES:
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d, r = d // 2, r + 1
    for a in _MILLER_RABIN_WITNESSES:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _find_next_prime(start: int, seen: set) -> int:
    c = start + 1
    while not _is_prime(c) or c in seen:
        c += 1
    return c


def build_compressed_token_map(tokenizer):
    from tokenizers import Regex, normalizers
    sentinel = ""
    normalizer = normalizers.Sequence([
        normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "), normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(), normalizers.Replace(sentinel, " ")])
    backend = tokenizer.backend_tokenizer
    key_to_new, lookup = {}, [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "�" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


def compute_hash_multipliers(layer_ids, max_ngram_size, vocab_size):
    max_long = np.iinfo(np.int64).max
    bound = max(1, (max_long // vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        g = np.random.default_rng(10007 * layer_id)
        values = g.integers(low=0, high=bound, size=(max_ngram_size,), dtype=np.int64)
        rows.append(torch.tensor(values * 2 + 1))
    return torch.stack(rows)


def build_engram_tables(tc: dict, tokenizer, device) -> dict:
    layer_ids = tuple(tc["engram_layer_ids"])
    n, heads, vocab = tc["engram_max_ngram_size"], tc["engram_n_heads"], tc["engram_vocab_size"]
    primes, seen = [], set()
    for _ in layer_ids:
        per_ngram = []
        for _ in range(n - 1):
            sizes, cur = [], vocab - 1
            for _ in range(heads):
                cur = _find_next_prime(cur, seen)
                seen.add(cur)
                sizes.append(cur)
            per_ngram.append(tuple(sizes))
        primes.append(tuple(per_ngram))
    token_map, cvocab = build_compressed_token_map(tokenizer)
    assert cvocab == tc["engram_compressed_vocab_size"], (cvocab, tc["engram_compressed_vocab_size"])
    flat = [[p for per in layer for p in per] for layer in primes]
    offsets = np.array([np.cumsum([0, *sizes[:-1]]) for sizes in flat])
    return dict(
        token_map=torch.tensor(token_map).to(device), multipliers=compute_hash_multipliers(layer_ids, n, cvocab).to(device),
        primes=torch.tensor(primes).to(device), offsets=torch.tensor(offsets).to(device),
        pad_id=token_map[tc["engram_pad_token_id"]], mm_pad_shift=MM_PAD_SHIFT_VALUE)
