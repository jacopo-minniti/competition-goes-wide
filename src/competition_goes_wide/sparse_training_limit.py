"""Numerically integrate the sparse finite-transcript SGD limit."""

import numpy as np


class SparseTrainingLimit:
    """Track used columns and sample the law of the other output columns."""

    def __init__(
        self, features: int, aspect: float, gain: float, particles: int, seed: int,
    ) -> None:
        self.aspect = aspect
        self.gain = gain
        self.particles = particles
        self.rng = np.random.default_rng(seed)
        self.weights = np.sqrt(gain) * np.eye(features)
        self.bias = np.zeros(features)
        self.projections = np.sqrt(gain) * self.rng.standard_normal((particles, features))
        self.output_bias = np.zeros(particles)
        self.queries: list[np.ndarray] = []

    def step(self, examples: np.ndarray, learning_rate: float) -> None:
        hidden = examples @ self.weights.T
        logits = hidden @ self.weights + self.bias
        residual = (np.maximum(logits, 0) - examples) * (logits > 0)
        unused = np.maximum(hidden @ self.projections.T + self.output_bias, 0)
        encoder = residual @ self.weights.T + (self.aspect / self.particles) * (unused @ self.projections)

        # A new query reveals a new hidden direction only if it has a component
        # perpendicular to all previous queries into the unused output columns.
        new_projections, new_encoder = [], []
        norm_scale = np.sqrt(self.particles)
        for request in unused:
            remainder = request.copy()
            for direction in self.queries:
                remainder -= (remainder @ direction) * direction
            length = np.linalg.norm(remainder)
            if length <= 1e-8 * max(1.0, np.linalg.norm(request)):
                continue
            direction = remainder / length
            self.queries.append(direction)
            new_projections.append(
                np.sqrt(self.gain / self.aspect) * norm_scale * direction
                + np.sqrt(self.gain) * self.rng.standard_normal(self.particles)
            )
            new_encoder.append(np.sqrt(self.aspect * self.gain) * (unused @ direction) / norm_scale)

        if new_projections:
            added = len(new_projections)
            self.projections = np.column_stack((self.projections, *new_projections))
            encoder = np.column_stack((encoder, *new_encoder))
            self.weights = np.pad(self.weights, ((0, added), (0, 0)))
            hidden = np.pad(hidden, ((0, 0), (0, added)))

        step = 2 * learning_rate / len(examples)
        self.weights -= step * (hidden.T @ residual + encoder.T @ examples)
        self.projections -= step * (unused.T @ hidden)
        self.bias -= 2 * learning_rate * residual.mean(axis=0)
        self.output_bias -= 2 * learning_rate * unused.mean(axis=0)

    def predict(self, examples: np.ndarray) -> np.ndarray:
        return np.maximum((examples @ self.weights.T) @ self.weights + self.bias, 0)
