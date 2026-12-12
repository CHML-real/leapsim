"""Generators (leap makers) and verifiers (independent world evaluators)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .spaces import Partition, softmax, temper
from .world import Batch, World


@dataclass
class Outcome:
    """Five separate axes of a generated answer (never collapsed into one)."""

    y_hat: np.ndarray       # answer
    truth: np.ndarray       # 1 if y_hat == realised world answer
    grounding: np.ndarray   # p*(y_hat | prompt): support from visible evidence
    novelty: np.ndarray     # 1 if y_hat lies outside the known store classes
    confidence: np.ndarray  # generator's own probability of y_hat (tau = 1)
    utility: np.ndarray     # task value: truth * (1 + novelty_bonus * novelty)


@dataclass
class Generator:
    world: World
    model_err: float = 0.6
    shared: np.ndarray | None = None   # shared error component (correlation)
    rho: float = 0.0                   # weight of shared error
    ontology: Partition | None = None
    familiarity: float = 1.0           # bias toward already-known classes
    seed: int = 1
    W_hat: np.ndarray = field(init=False)
    known: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        own = rng.normal(size=self.world.W.shape)
        sh = self.shared if self.shared is not None else np.zeros_like(own)
        err = np.sqrt(self.rho) * sh + np.sqrt(1.0 - self.rho) * own
        self.W_hat = self.world.W + self.model_err * err
        self.known = self.world.known.copy()
        if self.ontology is None:
            self.ontology = Partition.identity(self.world.k)

    def features(self, b: Batch) -> np.ndarray:
        return np.where(b.mask, b.c, 0.5) - 0.5   # mean-impute unseen bits

    def predict(self, b: Batch) -> np.ndarray:
        logits = self.world.signal * self.features(b) @ self.W_hat.T
        logits = logits + self.familiarity * self.known
        return self.ontology.project(softmax(logits))

    def generate(self, b: Batch, tau: float, rng: np.random.Generator,
                 novelty_bonus: float = 1.0) -> Outcome:
        p = self.predict(b)
        q = temper(p, tau)
        y_hat = np.array([rng.choice(self.world.k, p=r) for r in q])
        return score(self.world, b, y_hat, p, novelty_bonus)

    def learn(self, b: Batch, y_label: np.ndarray, lr: float = 0.3) -> np.ndarray:
        """Softmax-regression step on (prompt, label). Returns the update so a
        ledger can roll it back. Wrong labels corrupt the model."""
        return self.learn_contributions(b, y_label, lr).sum(axis=0)

    def learn_contributions(self, b: Batch, y_label: np.ndarray, lr: float = 0.3) -> np.ndarray:
        """Apply one batch update and return each observation's actual contribution."""
        x = self.features(b)
        p = softmax(self.world.signal * x @ self.W_hat.T)
        residual = np.eye(self.world.k)[y_label] - p
        updates = lr * residual[:, :, None] * x[:, None, :] / max(len(y_label), 1)
        self.W_hat += updates.sum(axis=0)
        self.known[np.unique(y_label)] = True
        return updates

    def undo_learning(self, updates, active_answers) -> None:
        """Remove recorded contributions and rebuild familiarity from active claims."""
        for update in updates:
            self.W_hat -= update
        self.known[:] = self.world.known
        self.known[list(active_answers)] = True


def score(world: World, b: Batch, y_hat: np.ndarray, p_gen: np.ndarray,
          novelty_bonus: float = 1.0) -> Outcome:
    idx = np.arange(b.n)
    truth = (y_hat == b.y).astype(float)
    novelty = (~world.known[y_hat]).astype(float)
    return Outcome(
        y_hat=y_hat,
        truth=truth,
        grounding=b.p_obs[idx, y_hat],
        novelty=novelty,
        confidence=p_gen[idx, y_hat],
        utility=truth * (1.0 + novelty_bonus * novelty),
    )


@dataclass
class Verifier:
    """Independent evaluator: sees the realised answer with noise."""

    fp: float = 0.08     # accepts a false claim
    fn: float = 0.08     # rejects a true claim
    cost: float = 1.0

    def check(self, truth: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        u = rng.random(len(truth))
        return np.where(truth > 0, u >= self.fn, u < self.fp)
