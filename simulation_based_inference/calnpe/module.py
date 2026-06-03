from __future__ import annotations

import inspect
from typing import Callable, Literal

import torch
from torch import nn, Tensor

from .snpe import get_calibration_error
from ..module import NpeModule
from lightning.pytorch.cli import OptimizerCallable, LRSchedulerCallable
import torch.optim as optim

__all__ = ['CalNPEModule']


class CalNPEModule(NpeModule):
    def __init__(self,
                 density_estimator_model: str | Callable = "nsf",
                 num_transforms: int = 3,
                 hidden_features: int = 64,
                 embedding: Literal['unet', 'scalar', 'none'] = 'scalar',
                 unet_embedding_latent: int = 10,
                 unet_embedding_channel: int = 1,
                 optimizer: OptimizerCallable = optim.Adam,
                 scheduler: LRSchedulerCallable = None,
                 calibration: float = 1.0,
                 num_samples: int = 16,
                 gamma: float = 5,  # `lambda` in BNRE paper
                 instances_subsample: float = 1.0,
                 force_first_round_loss: bool = False,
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
        kwargs = {k: v for k, v in locals().items() if (k in inspect.getfullargspec(super(CalNPEModule, self).__init__)[0] and k not in ['self'])}

        self.ignore_parameter([])
        self._prior = None
        super().__init__(**kwargs)

    def _loss(self, theta: Tensor, x: Tensor) -> Tensor:
        if self.current_epoch == 0 or self.hparams.force_first_round_loss:
            log_prob = self._neural_net.log_prob(theta, x)
        else:
            log_prob = self._log_prob_proposal_posterior_atomic(
                _prior=self._prior if self._prior else self.datamodule.prior,
                _neural_net=self._neural_net,
                theta=theta,
                x=x,
            )
        return - torch.mean(log_prob) + self.hparams.gamma * get_calibration_error(
            model=self._neural_net,
            x=theta,
            y=x,
            device=self._device,
            prior=self._prior if self._prior else self.datamodule.prior,
            n_samples=self.hparams.num_samples,
            calibration=self.hparams.calibration,
            logits=False,
            instances_subsample=self.hparams.instances_subsample,
        )

    @staticmethod
    def _log_prob_proposal_posterior_atomic(
            _prior: torch.distributions.Distribution, _neural_net: nn.Module, theta: Tensor, x: Tensor, _num_atoms: int = 10
    ):
        """Return log probability of the proposal posterior for atomic proposals.
        We have two main options when evaluating the proposal posterior.
            (1) Generate atoms from the proposal prior.
            (2) Generate atoms from a more targeted distribution, such as the most
                recent posterior.
        If we choose the latter, it is likely beneficial not to do this in the first
        round, since we would be sampling from a randomly-initialized neural density
        estimator.
        Args:
            theta: Batch of parameters θ.
            x: Batch of data.
            masks: Mask that is True for prior samples in the batch in order to train
                them with prior loss.
        Returns:
            Log-probability of the proposal posterior.
        """

        batch_size = theta.shape[0]

        num_atoms = int(min(max(_num_atoms, 2), batch_size))

        # Each set of parameter atoms is evaluated using the same x,
        # so we repeat rows of the data x, e.g. [1, 2] -> [1, 1, 2, 2]
        repeated_x = x.repeat(1, num_atoms).reshape(batch_size * num_atoms, -1)

        # To generate the full set of atoms for a given item in the batch,
        # we sample without replacement num_atoms - 1 times from the rest
        # of the theta in the batch.
        probs = (
                torch.ones(batch_size, batch_size)
                * (1 - torch.eye(batch_size))
                / (batch_size - 1)
        )

        choices = torch.multinomial(
            probs, num_samples=num_atoms - 1, replacement=False
        )
        contrasting_theta = theta[choices]

        # We can now create our sets of atoms from the contrasting parameter sets
        # we have generated.
        atomic_theta = torch.cat(
            (theta[:, None, :], contrasting_theta), dim=1
        ).reshape(batch_size * num_atoms, -1)

        # Evaluate large batch giving (batch_size * num_atoms) log prob posterior evals.
        log_prob_posterior = _neural_net.log_prob(
            atomic_theta, repeated_x
        )
        assert torch.isfinite(log_prob_posterior).all(), f"Posterior log prob is not finite: {torch.isfinite(log_prob_posterior).sum()}/{log_prob_posterior.numel()}"
        log_prob_posterior = log_prob_posterior.reshape(batch_size, num_atoms)

        # Get (batch_size * num_atoms) log prob prior evals.
        log_prob_prior = _prior.log_prob(atomic_theta)#.sum(-1)
        log_prob_prior = log_prob_prior.reshape(batch_size, num_atoms)
        assert torch.isfinite(log_prob_prior).all(), f"Prior log prob is not finite: {torch.isfinite(log_prob_prior).sum()}/{log_prob_prior.numel()}"

        # Compute unnormalized proposal posterior.
        unnormalized_log_prob = log_prob_posterior - log_prob_prior

        # Normalize proposal posterior across discrete set of atoms.
        log_prob_proposal_posterior = unnormalized_log_prob[
                                      :, 0
                                      ] - torch.logsumexp(unnormalized_log_prob, dim=-1)
        assert torch.isfinite(
            log_prob_proposal_posterior).all(), f"Proposal Posterior log prob is not finite: {torch.isfinite(log_prob_proposal_posterior).sum()}/{log_prob_proposal_posterior.numel()}"

        return log_prob_proposal_posterior
