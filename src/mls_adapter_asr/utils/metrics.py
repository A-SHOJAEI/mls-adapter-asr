from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable

import numpy as np
import torch


def levenshtein(ref: list[str], hyp: list[str]) -> int:
    rows = len(ref) + 1
    cols = len(hyp) + 1
    dp = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        dp[i][0] = i
    for j in range(cols):
        dp[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return dp[-1][-1]


def wer(ref: str, hyp: str) -> tuple[float, int, int]:
    ref_words = ref.split()
    hyp_words = hyp.split()
    edits = levenshtein(ref_words, hyp_words)
    denom = max(1, len(ref_words))
    return edits / denom, edits, denom


def cer(ref: str, hyp: str) -> tuple[float, int, int]:
    ref_chars = list(ref.replace(" ", ""))
    hyp_chars = list(hyp.replace(" ", ""))
    edits = levenshtein(ref_chars, hyp_chars)
    denom = max(1, len(ref_chars))
    return edits / denom, edits, denom


def ctc_greedy_decode(log_probs: torch.Tensor, blank_id: int) -> list[list[int]]:
    pred_ids = log_probs.argmax(dim=-1).cpu().tolist()
    decoded: list[list[int]] = []
    for sequence in pred_ids:
        prev = None
        tokens: list[int] = []
        for token in sequence:
            if token != blank_id and token != prev:
                tokens.append(token)
            prev = token
        decoded.append(tokens)
    return decoded


def _logsumexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def ctc_prefix_beam_search(log_probs: np.ndarray, blank_id: int, beam_size: int) -> list[int]:
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, -math.inf)}
    for frame in log_probs:
        next_beams: dict[tuple[int, ...], tuple[float, float]] = defaultdict(lambda: (-math.inf, -math.inf))
        top_ids = np.argsort(frame)[-max(beam_size * 2, 4):]

        for prefix, (p_b, p_nb) in beams.items():
            for token in top_ids:
                p = float(frame[token])
                if token == blank_id:
                    n_b, n_nb = next_beams[prefix]
                    next_beams[prefix] = (_logsumexp(n_b, _logsumexp(p_b + p, p_nb + p)), n_nb)
                    continue

                end_token = prefix[-1] if prefix else None
                next_prefix = prefix + (token,)
                n_b, n_nb = next_beams[next_prefix]

                if token == end_token:
                    n_same_b, n_same_nb = next_beams[prefix]
                    next_beams[prefix] = (n_same_b, _logsumexp(n_same_nb, p_nb + p))
                    next_beams[next_prefix] = (n_b, _logsumexp(n_nb, p_b + p))
                else:
                    next_beams[next_prefix] = (n_b, _logsumexp(n_nb, _logsumexp(p_b + p, p_nb + p)))

        beams = dict(
            sorted(
                next_beams.items(),
                key=lambda kv: _logsumexp(kv[1][0], kv[1][1]),
                reverse=True,
            )[:beam_size]
        )

    best = max(beams.items(), key=lambda kv: _logsumexp(kv[1][0], kv[1][1]))[0]
    return list(best)


def decode_batch(
    log_probs: torch.Tensor,
    blank_id: int,
    beam_size: int,
    output_lengths: torch.Tensor | None = None,
) -> list[list[int]]:
    if beam_size <= 1:
        if output_lengths is None:
            return ctc_greedy_decode(log_probs, blank_id=blank_id)
        decoded: list[list[int]] = []
        for seq, length in zip(log_probs, output_lengths):
            decoded.extend(ctc_greedy_decode(seq[: int(length)].unsqueeze(0), blank_id=blank_id))
        return decoded

    log_probs_np = log_probs.detach().cpu().numpy()
    if output_lengths is None:
        output_lengths = torch.full((log_probs.size(0),), log_probs.size(1), dtype=torch.long)
    return [
        ctc_prefix_beam_search(sample[: int(length)], blank_id=blank_id, beam_size=beam_size)
        for sample, length in zip(log_probs_np, output_lengths)
    ]


def macro_average(values: Iterable[float]) -> float:
    data = list(values)
    if not data:
        return float("nan")
    return float(sum(data) / len(data))
