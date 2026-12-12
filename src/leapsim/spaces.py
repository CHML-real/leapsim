"""Compatibility layer: the spaces live in the `epistemic-space` package (import `epispace`)."""
from epispace import Partition as _Partition
from epispace import completeness, entropy, fisher_rao, softmax, sqrt_embed, temper, variation_of_information

__all__ = [
    "EPS",
    "Partition",
    "completeness",
    "entropy",
    "fisher_rao",
    "softmax",
    "sqrt_embed",
    "temper",
    "variation_of_information",
]

EPS = 1e-12


class Partition(_Partition):
    """epispace.Partition with the v0.1 alias `n_groups`; operations keep this subclass."""

    @property
    def n_groups(self) -> int:
        return self.n_blocks

    def split(self, g: int) -> "Partition":
        return Partition(super().split(g).labels)

    @classmethod
    def random_pairs(cls, k, rng, frac=1.0) -> "Partition":
        return cls(_Partition.random_pairs(k, rng, frac).labels)

    @classmethod
    def identity(cls, k: int) -> "Partition":
        return cls(tuple(range(k)))
