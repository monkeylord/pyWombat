"""
Abstract base class for cryptographic group actions.

Paper reference: Definition 2.1, Definition 2.2, Definition 2.3 (GAIP)
"""

from abc import ABC, abstractmethod
import secrets


class GroupAction(ABC):
    """
    Cryptographic group action Π = (x0, G, X, ⋆).

    Properties (Definition 2.1):
      1. Identity: e ⋆ x = x for all x ∈ X
      2. Compatibility: (g·h) ⋆ x = g ⋆ (h ⋆ x) for all g,h ∈ G, x ∈ X

    Required operations (Definition 2.2):
      - Unique set element representation
      - Unique group element representation
      - Group sampling
      - Group element inversion
      - Group action computation
    """

    @abstractmethod
    def act(self, g, x):
        """Compute g ⋆ x for g ∈ G and x ∈ X."""

    @abstractmethod
    def sample(self):
        """Sample a uniformly random group element from G."""

    @abstractmethod
    def inv(self, g):
        """Compute the inverse g^{-1}."""

    @abstractmethod
    def identity(self):
        """Return the identity group element."""

    @abstractmethod
    def base_element(self):
        """Return the base set element x0 (public parameter)."""

    @abstractmethod
    def equal(self, x1, x2):
        """Check if two set elements are equal."""

    @abstractmethod
    def serialize_set(self, x):
        """Serialize a set element to bytes."""

    @abstractmethod
    def deserialize_set(self, data):
        """Deserialize bytes to a set element."""

    @abstractmethod
    def serialize_group(self, g):
        """Serialize a group element to bytes."""

    @abstractmethod
    def deserialize_group(self, data):
        """Deserialize bytes to a group element."""

    @abstractmethod
    def mul(self, g1, g2):
        """Group multiplication: g1 · g2."""

    def act_batch(self, g_pair, x_pair):
        """Compute (g0, g1) ⋆ (x0, x1) = (g0 ⋆ x0, g1 ⋆ x1)."""
        return (self.act(g_pair[0], x_pair[0]),
                self.act(g_pair[1], x_pair[1]))

    def act_array(self, g_array, x):
        """Compute (g_1, ..., g_n) ⋆ x."""
        return tuple(self.act(g, x) for g in g_array)

    def name(self):
        """Return the name of this group action scheme."""
        return self.__class__.__name__


def rswap(a, b, rng=None):
    """
    Randomly swap two values with probability 1/2.

    Paper reference: Fig. 3, subroutine rswap(x, y).
    """
    if secrets.randbits(1) if rng is None else (rng.randint(0, 1) == 1):
        return b, a
    return a, b
