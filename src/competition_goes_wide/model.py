"""A linear autoencoder with ReLU readout and minibatch SGD."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Autoencoder:
    weights: np.ndarray
    bias: np.ndarray
    decoder_weights: np.ndarray | None = None

    @classmethod
    def from_standard_normal(
        cls, draws: np.ndarray, width: int, scale: float, *, untied: bool = False
    ) -> Autoencoder:
        weights = draws[:width].copy() * (scale / np.sqrt(width))
        decoder = weights.copy() if untied else None
        return cls(weights, np.zeros(weights.shape[1], dtype=weights.dtype), decoder)

    @property
    def readout_weights(self) -> np.ndarray:
        return self.weights if self.decoder_weights is None else self.decoder_weights

    def copy(self) -> Autoencoder:
        decoder = None if self.decoder_weights is None else self.decoder_weights.copy()
        return Autoencoder(self.weights.copy(), self.bias.copy(), decoder)

    def logits(self, examples: np.ndarray) -> np.ndarray:
        return (examples @ self.weights.T) @ self.readout_weights + self.bias

    def predict(self, examples: np.ndarray) -> np.ndarray:
        return np.maximum(self.logits(examples), 0)

    def step(
        self, examples: np.ndarray, learning_rate: float, *, mask_absent: int | None = None,
        mask_mixed_batch: bool = False, only_output: int | None = None,
        absent_loss_weight: float = 0.0,
    ) -> None:
        """Train on batch-mean, coordinate-sum squared loss.

        Masking gives the specified output loss its requested weight on absent
        rows. By default that weight is zero and the whole batch must be absent.
        """
        weights = self.weights
        hidden = examples @ weights.T
        logits = hidden @ self.readout_weights + self.bias
        residual = (np.maximum(logits, 0) - examples) * (logits > 0)
        if mask_absent is not None:
            absent = examples[:, mask_absent] == 0
            if not mask_mixed_batch and not absent.all():
                raise ValueError("masking diagnostic requires an absent target")
            residual[absent, mask_absent] *= absent_loss_weight

        if only_output is not None:
            residual[:, :only_output] = 0
            residual[:, only_output + 1:] = 0

        encoder_grad = (residual @ self.readout_weights.T).T @ examples
        decoder_grad = hidden.T @ residual
        step = 2 * learning_rate / len(examples)
        if self.decoder_weights is None:
            weights -= step * (encoder_grad + decoder_grad)
        else:
            weights -= step * encoder_grad
            self.decoder_weights -= step * decoder_grad
        self.bias -= 2 * learning_rate * residual.mean(axis=0)
