"""Synthetic world with known ground truth.

A query is a full binary context c in {0,1}^m. The world's answer law is
p*(y|c) = softmax(s * W c); its entropy is irreducible world uncertainty.
A prompt reveals only a subset of c (prompt incompleteness).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .spaces import entropy, softmax


@dataclass
class Batch:
    c: np.ndarray        # (n, m) full context
    mask: np.ndarray     # (n, m) True = observed in prompt
    y: np.ndarray        # (n,) realised true answer
    p_full: np.ndarray   # (n, K) p*(y | c)
    p_obs: np.ndarray    # (n, K) p*(y | c_obs)  (Bayes posterior given prompt)

    @property
    def n(self) -> int:
        return len(self.y)


@dataclass
class World:
    k: int = 24
    m: int = 16
    signal: float = 2.5          # higher = less aleatoric uncertainty
    known_frac: float = 0.5      # share of answer classes already in the store
    seed: int = 0
    W: np.ndarray = field(init=False)
    known: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        self.W = rng.normal(size=(self.k, self.m))
        self.known = np.zeros(self.k, bool)
        self.known[rng.permutation(self.k)[: int(self.known_frac * self.k)]] = True

    def law(self, c: np.ndarray) -> np.ndarray:
        return softmax(self.signal * (c - 0.5) @ self.W.T)

    def sample(self, n: int, mask_rate: float, rng: np.random.Generator,
               mc: int = 48) -> Batch:
        c = (rng.random((n, self.m)) < 0.5).astype(float)
        mask = rng.random((n, self.m)) >= mask_rate
        p_full = self.law(c)
        y = np.array([rng.choice(self.k, p=p) for p in p_full])
        # Bayes posterior given the prompt: marginalise unobserved bits
        acc = np.zeros_like(p_full)
        for _ in range(mc):
            fill = (rng.random((n, self.m)) < 0.5).astype(float)
            acc += self.law(np.where(mask, c, fill))
        return Batch(c, mask, y, p_full, acc / mc)

    @property
    def h_prior(self) -> float:
        return float(np.log(self.k))

    @staticmethod
    def entropies(b: Batch) -> tuple[np.ndarray, np.ndarray]:
        return entropy(b.p_obs), entropy(b.p_full)
