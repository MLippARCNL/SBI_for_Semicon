from __future__ import annotations

import inspect
from typing import Callable, Literal

import torch
from torch import nn, Tensor

from ..module import NpeModule

__all__ = ['BNPEModule']


class BNPEModule(NpeModule):
    def __init__(self,
                 density_estimator_model: str | Callable = "nsf",
                 num_transforms: int = 3,
                 hidden_features: int = 64,
                 learning_rate: float = 5e-4,
                 embedding: Literal['unet', 'scalar', 'none'] = 'scalar',
                 unet_embedding_latent: int = 10,
                 unet_embedding_channel: int = 1,
                 limit_theta: slice = slice(None),
                 lmbd: float = 100.0
                 ):
        """

        :param density_estimator_model:
        :param num_transforms:
        :param hidden_features:
        :param learning_rate:
        :param embedding:
        :param unet_embedding_latent:
        :param unet_embedding_channel:
        :param limit_theta:
        :param calibration: Float between 0 and 1. 0 means conservatiness regularizer, 1 calibration regularizer, number in between is mixture
        :param num_samples: Number of samples
        :param gamma: Lambda (strength of whole balancing regularizer)
        :param instances_subsample: Number of instances subsamples
        """
        kwargs = {k: v for k, v in locals().items() if (k in inspect.getfullargspec(super(BNPEModule, self).__init__)[0] and k not in ['self'])}

        self.ignore_parameter([])

        super().__init__(**kwargs)

    def _loss(self, theta: Tensor, x: Tensor) -> Tensor:
        """
            copied from original paper: https://arxiv.org/pdf/2408.15136v1
            https://github.com/ADelau/low_budget_sbi_with_bnn/blob/main/models/bnpe.py
        """
        theta_prime = torch.roll(theta, 1, dims=0)

        log_p = self._neural_net.log_prob(theta, x)
        log_p_prime = self._neural_net.log_prob(theta_prime, x)

        # balancing criterion
        # discriminator output = sigmoid(log ratio) = sigmoid(log posterior - log prior)
        lb = (torch.sigmoid(log_p - self._prior.log_prob(theta)) + torch.sigmoid(log_p_prime - self._prior.log_prob(theta_prime)) - 1).mean().square()

        return -log_p.mean() + self.lmbda * lb
