__all__ = ['expected_TV', 'expected_KL', 'conditional_coverage', 'unconditional_coverage', 'build_ratio_estimation', 'conditional_classical_coverage',
           'conditional_ratio_coverage', 'unconditional_classical_coverage', 'unconditional_ratio_coverage']

from itertools import islice
from typing import *

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from lampe.data import JointLoader, JointDataset
from lampe.inference import NRE
from lampe.utils import GDStep
from pyknos.nflows.flows import Flow
from sbi.inference.posteriors.direct_posterior import DirectPosterior
from torch import Tensor
from torch.distributions import Distribution
from tqdm import tqdm

from utility import Timer, print_info


def expected_TV(g: Callable[[Tensor, Tensor], Tensor], P: JointDataset, Q: JointDataset, ) -> Tensor:
    """
        Calculates the symmetric total-variation (TV) distance between the sets :math:`P=\{\\theta,x\}` and :math:`Q=\{\\theta,x\}` given some transform :math:`g(\\theta,x)`
        .. math::
            TV(P | Q) = 0.5 | \\sum_P sgn(g(\\theta,x)) / N  - \\sum_Q sgn(g(\\theta,x))/ N|
    :param g: transform
    :param P: dataset P
    :param Q: dataset Q
    :return: TV distance
    """
    with torch.no_grad():
        return 0.5 * torch.abs(torch.sign(g(P.theta, P.x)).mean() - torch.sign(g(Q.theta, Q.x)).mean())


def expected_KL(g: Callable[[Tensor, Tensor], Tensor], P: JointDataset, ) -> Tensor:
    """
        Calculates the asymmetric Kullbeck-Leibler (KL) divergence of the set :math:`P=\{\\theta,x\}` given some transform :math:`g(\\theta,x)`
        .. math::
            KL(P) = - \\sum_P g(\\theta,x) / N
    :param g: transform
    :param P: dataset
    :return: KL divergence
    """
    with torch.no_grad():
        return -g(P.theta, P.x).mean()


def conditional_coverage(g: Callable[[Tensor, Tensor], Tensor], samples: Iterable[Tensor], pairs: Iterable[Tuple[Tensor, Tensor]]) -> Tuple[Tensor, Tensor]:
    """
        Calculates the *expected conditional classical coverage* with :math:`g(\\theta,x) = log\ p(\\theta|x)`.
    :param g: general transformation (classical choice: :math:`g(\theta,x) = log\ p(\theta|x)`)
    :param samples: samples drawn from the *posterior estimation* for each :math:`x` in ``pairs``
    :param pairs: :math:`\{\theta,x\}` pairs from the true distribution or simulator
    :return: confidence levels, coverages
    """
    ranks = []

    from torchdata.datapipes.map import SequenceWrapper

    with torch.no_grad():
        for (theta, x), sample in tqdm(SequenceWrapper(pairs).zip(SequenceWrapper(samples)), unit='pair'):
            mask = g(theta, x) < g(sample, x)
            rank = mask.sum() / mask.numel()

            ranks.append(rank)

    ranks = torch.stack(ranks).cpu()
    ranks = torch.cat((ranks, ranks.new_tensor((0.0, 1.0))))

    return (
        torch.sort(ranks).values,
        torch.linspace(0, 1, len(ranks)),
    )


def unconditional_coverage(g: Callable[[Tensor, Tensor], Tensor], theta_prime: Iterable[Tensor], x_prime: Iterable[Tensor], pairs: Iterable[Tuple[Tensor, Tensor]]) -> Tuple[
    Tensor, Tensor]:
    """
        Calculates the *unconditional classical coverage* with :math:`g(\\theta,x) = log\ p(\\theta|x)`.
    :param g: general transformation (classical choice: :math:`g(\theta,x) = log\ p(\theta|x)`)
    :param theta_prime: :math:`\theta` drawn from the *posterior estimator* for each :math:`x` in ``x_prime``
    :param x_prime: list of :math:`x`'s drawn from the prior and simulator
    :param pairs: :math:`\{\theta,x\}` pairs from the true distribution or simulator
    :return: confidence levels, coverages
    """
    ranks = []

    from torchdata.datapipes.map import SequenceWrapper

    log_probs = torch.stack([g(_theta, _x) for _theta, _x in tqdm(SequenceWrapper(theta_prime).zip(SequenceWrapper(x_prime)), unit='pair')])

    with torch.no_grad():
        for theta, x in tqdm(pairs, unit='pair'):
            mask = g(theta, x) < log_probs
            rank = mask.sum() / mask.numel()

            ranks.append(rank)

    ranks = torch.stack(ranks).cpu()
    ranks = torch.cat((ranks, ranks.new_tensor((0.0, 1.0))))

    return (
        torch.sort(ranks).values,
        torch.linspace(0, 1, len(ranks)),
    )


def build_ratio_estimation(loader: DataLoader, posterior: DirectPosterior, epochs: int = 32, epoch_size: int = 512) -> NRE:
    """
        Trains a classifier to separate :math:`\\theta` 's from the *true* and *surrogate posterior* and learns the ratio :math:`r= surrogate\ posterior / true\ posterior`
    :param loader: dataset of :math:`\{\theta,x\}` from the simulator
    :param posterior: surrogate model of the posterior
    :param epochs: number of epochs to train the classifier
    :param epoch_size: number of batches per epoch
    :return: the classifier
    """

    class my_NRELoss(nn.Module):

        def __init__(self, estimator: nn.Module):
            super().__init__()

            self.estimator = estimator

        def forward(self, theta: Tensor, theta_prime: Tensor, x: Tensor) -> Tensor:
            assert theta.shape == theta_prime.shape
            log_r, log_r_prime = self.estimator(
                torch.stack((theta, theta_prime)),
                x,
            )

            l1 = -F.logsigmoid(-log_r).mean()  # == 0
            l0 = -F.logsigmoid(log_r_prime).mean()  # == 1
            # => log (theta / theta_prime)

            return (l1 + l0) / 2

    posterior_model: Flow = posterior.posterior_estimator

    theta, x = next(loader.__iter__())

    estimator = NRE(theta_dim=theta[0].numel(), x_dim=x[0].numel(), hidden_features=[64] * 5, activation=nn.ELU)
    loss = my_NRELoss(estimator)
    optimizer = optim.AdamW(estimator.parameters(), lr=1e-3)
    step = GDStep(optimizer, clip=1.0)  # gradient descent step with gradient clipping

    estimator.train()

    with tqdm(range(epochs), unit='epoch') as tq, Timer("Training NRE"):
        for _ in tq:
            losses = torch.stack([
                step(loss(theta, posterior_model.sample(1, context=x).squeeze(1), x)) for theta, x in islice(loader, epoch_size)
            ])  # => log (model_posterior / true_posterior)

            tq.set_postfix(loss=losses.mean().item())

    estimator.eval()

    return estimator


def conditional_classical_coverage(prior: Distribution, simulator: Callable, posterior: DirectPosterior, n: torch.Size = torch.Size([1024])) -> Tuple[Tensor, Tensor]:
    """
        Calculates directly the *expected conditional classical coverage*
    :param prior: prior of the SBI task
    :param simulator: simulator of the SBI task
    :param posterior: surrogate model of the posterior
    :param n: number of samples to simulate for the estimation
    :return: confidence levels, coverages
    """
    theta = prior.sample(n)
    x = simulator(theta)
    testset = JointDataset(theta, x)

    with torch.no_grad(), Timer("Sample from posterior model"):
        samples = torch.stack([posterior.set_default_x(_x).sample(n) for _x in x])

    with torch.no_grad(), Timer("Calculating Coverage"):
        return conditional_coverage(lambda theta, x: posterior.set_default_x(x).log_prob(theta), samples, testset)


def conditional_ratio_coverage(prior: Distribution, simulator: Callable, posterior: DirectPosterior, n: torch.Size = torch.Size([1024]), epoch_size: int = 64) -> Tuple[
    Tensor, Tensor]:
    """
        Calculates directly the *expected conditional ratio coverage*
    :param prior: prior of the SBI task
    :param simulator: simulator of the SBI task
    :param posterior: surrogate model of the posterior
    :param n: number of samples to simulate for the estimation
    :param epoch_size: number of batches per epoch for training of ratio estimation
    :return: confidence levels, coverages
    """
    estimator = build_ratio_estimation(JointLoader(prior, simulator, batch_size=512, vectorized=True), posterior, epoch_size=epoch_size)

    theta = prior.sample(n)
    x = simulator(theta)
    testset = JointDataset(theta, x)

    with torch.no_grad(), Timer("Sample from posterior model"):
        samples = torch.stack([posterior.set_default_x(_x).sample(n) for _x in x])

    with torch.no_grad(), Timer("Calculating Coverage"):
        TV_metric = expected_TV(estimator, testset, JointDataset(samples, x[:, None, :]))
        KL_metric = expected_KL(estimator, testset)
        print_info(f"TV_metric: {TV_metric.item():5.3f} KL_metric: {KL_metric.item():5.3f}")
        return conditional_coverage(estimator, samples, testset)


def unconditional_classical_coverage(prior: Distribution, simulator: Callable, posterior: DirectPosterior, n: torch.Size = torch.Size([1024])) -> Tuple[Tensor, Tensor]:
    """
        Calculates directly the *unconditional classical coverage* (a.k.a. *joint classical coverage*)
    :param prior: prior of the SBI task
    :param simulator: simulator of the SBI task
    :param posterior: surrogate model of the posterior
    :param n: number of samples to simulate for the estimation
    :return: confidence levels, coverages
    """
    theta = prior.sample(n)
    x = simulator(theta)
    testset = JointDataset(theta, x)

    with torch.no_grad(), Timer("Sample from posterior model"):
        theta_prime = prior.sample(n)
        x_prime = torch.stack([simulator(_theta) for _theta in theta_prime]).squeeze(1)
        theta_prime = torch.stack([posterior.set_default_x(_x).sample() for _x in x_prime]).squeeze(1)

    with torch.no_grad(), Timer("Calculating Coverage"):
        return unconditional_coverage(lambda theta, x: posterior.set_default_x(x).log_prob(theta), x_prime=x_prime, theta_prime=theta_prime, pairs=testset)


def unconditional_ratio_coverage(prior: Distribution, simulator: Callable, posterior: DirectPosterior, n: torch.Size = torch.Size([1024]), epoch_size: int = 64) -> Tuple[
    Tensor, Tensor]:
    """
        Calculates directly the *unconditional ratio coverage* (a.k.a. *joint ratio coverage*)
    :param prior: prior of the SBI task
    :param simulator: simulator of the SBI task
    :param posterior: surrogate model of the posterior
    :param n: number of samples to simulate for the estimation
    :param epoch_size: number of batches per epoch for training of ratio estimation
    :return: confidence levels, coverages
    """
    estimator = build_ratio_estimation(JointLoader(prior, simulator, batch_size=512, vectorized=True), posterior, epoch_size=epoch_size)

    theta = prior.sample(n)
    x = simulator(theta)
    testset = JointDataset(theta, x)

    with torch.no_grad(), Timer("Sample from posterior model"):
        theta_prime = prior.sample(n)
        x_prime = torch.stack([simulator(_theta) for _theta in theta_prime]).squeeze(1)
        theta_prime = torch.stack([posterior.set_default_x(_x).sample() for _x in x_prime]).squeeze(1)

    with torch.no_grad(), Timer("Calculating Coverage"):
        KL_metric = expected_KL(estimator, testset)
        print_info(f"KL_metric: {KL_metric.item():5.3f}")
        return unconditional_coverage(estimator, x_prime=x_prime, theta_prime=theta_prime, pairs=testset)
