from typing import *

import torch
import torch.nn as nn
from torch.nn.modules.module import T
from torch.optim import Optimizer

from utility import print_warn, print_success, print_color


class my_GDStep():
    """
        Custom GDStep used with Discriminator1DLipschitz which ensures 1-lipschitz by rescaling the weights.
        Use my_GDStep.do_it_once=True to print gradients once.
    """

    def __init__(self, optimizer: Optimizer, disc: nn.Module, clip: float = None):
        self.do_it_once = True
        self.discriminator = disc
        self.optimizer = optimizer
        self.parameters = [
            p
            for group in optimizer.param_groups
            for p in group['params']
        ]
        self.clip = clip
        if not isinstance(self.discriminator, Discriminator1DLipschitz):
            print('####')
            print_warn(f'\tWrong discriminator! need Discriminator1DLipschitz and found {type(self.discriminator).__name__} for gradient normalization')
            print('####')
            self.do_norm = False
        else:
            print_success(f'\tfound Discriminator1DLipschitz for gradient normalization')
            self.do_norm = True

    def __call__(self, loss: torch.Tensor) -> torch.Tensor:
        if loss.isfinite().all():
            self.optimizer.zero_grad()
            loss.backward()

            if self.do_it_once:
                if hasattr(self.discriminator, 'print_grad'):
                    self.discriminator.print_grad()
                    self.do_it_once = False
                else:
                    print_warn(f'{type(self.discriminator).__name__} does not have `print_grad()` function')

            if self.clip is None:
                self.optimizer.step()
            else:
                norm = nn.utils.clip_grad_norm_(self.parameters, self.clip)
                if norm.isfinite():
                    self.optimizer.step()

        # if self.do_norm:
        #     if hasattr(self.discriminator, 'renormalize'):
        #         self.discriminator.renormalize()
        #         self.discriminator.print_weight()
        #     else:
        #         print_warn(f'{type(self.discriminator).__name__} does not have `renormalize()` function')

        return loss.detach()


class Discriminator1DOptimal(nn.Module):
    """
        Uses a hardcoded, non-parametric optimal Total Variation discriminator.
        Gradient backpropagation is done via multiplying and dividing by x .... not sure why it is not propagated otherwise.
    """

    def __init__(self):
        super().__init__()
        print('### Discriminator1DOptimal')

    def forward(self, x, q, p):
        return x * ((q > p).long() - (q <= p).long())[..., None] / x


class Discriminator1D(nn.Module):
    """
        Basic discriminator with many nn.Linear layer and nn.Tanh final layer.
    """

    def __init__(self, theta_dim):
        super().__init__()
        print('### Discriminator1D')
        self.temperature = torch.tensor(1.0, dtype=torch.float32, requires_grad=False)
        self.flatten = nn.Flatten()
        self.final = nn.Tanh()
        self.layers = [
            nn.Linear(theta_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            # nn.Sigmoid(),
        ]
        self.linear_relu_stack = nn.Sequential(*self.layers)

    def forward(self, theta):
        x = self.flatten(theta)
        x = self.linear_relu_stack(x)
        x = self.final(x / self.temperature)
        return x

    def print_grad(self):
        _msg = ''
        for n, p in self.named_parameters():
            if (p.requires_grad) and ("bias" not in n) and p.grad is not None:
                _msg += '{}={}\n'.format(n, p.grad.abs().mean())
        if len(_msg) > 0:
            print_color(_msg[:-1], color=[191, 0, 255])


class Discriminator1DTemperature(nn.Module):
    """
        A discriminator with many nn.Linear layer and nn.Tanh final layer and a temperature component.
    """

    def __init__(self, theta_dim):
        super().__init__()
        print('### Discriminator1D')
        self.temperature = torch.tensor(1.0, dtype=torch.float32, requires_grad=False)
        self.flatten = nn.Flatten()
        self.final = nn.Tanh()
        self.layers = [
            nn.Linear(theta_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            # nn.Sigmoid(),
        ]
        self.linear_relu_stack = nn.Sequential(*self.layers)

    def forward(self, theta):
        x = self.flatten(theta)
        x = self.linear_relu_stack(x)
        x = self.final(x / self.temperature)
        return x

    def eval(self: T) -> T:
        self.temperature = torch.tensor(100, dtype=torch.float32, requires_grad=False)
        return super().eval()

    def train(self: T, mode: bool = True) -> T:
        self.temperature = torch.tensor(1.0, dtype=torch.float32, requires_grad=False)
        return super().train(mode)

    def print_grad(self):
        _msg = ''
        for n, p in self.named_parameters():
            if (p.requires_grad) and ("bias" not in n) and p.grad is not None:
                _msg += '{}={}\n'.format(n, p.grad.abs().mean())
        if len(_msg) > 0:
            print_color(_msg[:-1], color=[191, 0, 255])


class Discriminator1DResNet(nn.Module):
    """
        1D ResNet discriminator with nn.Tanh final layer.
    """

    def __init__(self, theta_dim):
        super().__init__()
        print('### Discriminator1DResNet')
        self.flatten = nn.Flatten()
        self.layers = [
            nn.Linear(theta_dim, 512),
            nn.ReLU(),
            ResBlock1D(512),
            nn.ReLU(),
            nn.AvgPool1d(2, 2),
            ResBlock1D(256),
            nn.ReLU(),
            nn.AvgPool1d(2, 2),
            ResBlock1D(128),
            nn.ReLU(),
            nn.AvgPool1d(2, 2),
            ResBlock1D(64),
            nn.ReLU(),
            nn.AvgPool1d(2, 2),
            ResBlock1D(32),
            nn.ReLU(),
            nn.AvgPool1d(2, 2),
            ResBlock1D(16),
            nn.ReLU(),
            nn.Linear(16, 1),
            # nn.Sigmoid(),
            nn.Tanh(), ]
        self.linear_relu_stack = nn.Sequential(*self.layers)

    def forward(self, theta):
        x = self.flatten(theta)
        x = self.linear_relu_stack(x)
        return x

    def print_grad(self):
        _msg = ''
        for n, p in self.named_parameters():
            if (p.requires_grad) and ("bias" not in n) and p.grad is not None:
                _msg += '{}={}\n'.format(n, p.grad.abs().mean())
        if len(_msg) > 0:
            print_color(_msg[:-1], color=[191, 0, 255])


class Discriminator1DLipschitz(nn.Module):
    """
         Basic Discriminator1D with renormalization function.
    """

    def __init__(self, theta_dim):
        super().__init__()
        print('### Discriminator1DLipschitz')
        self.flatten = nn.Flatten()
        self.layers = [
            nn.Linear(theta_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            # nn.Sigmoid(),
            # nn.Tanh(),
        ]
        self.linear_relu_stack = nn.Sequential(*self.layers)

    def renormalize(self):
        for layer in self.layers:
            if not 'weight' in layer.state_dict().keys():
                continue
            if len(layer.weight.shape) == 2:
                layer.weight = nn.Parameter(layer.weight / torch.linalg.matrix_norm(layer.weight, 2))
            elif len(layer.weight.shape) == 1:
                layer.weight = nn.Parameter(layer.weight / torch.linalg.norm(layer.weight, 2))
            else:
                raise Exception(f'must be dim 1 or 2 and was {layer.weight.shape}')

    def print_grad(self):
        _msg = ''
        for n, p in self.named_parameters():
            if (p.requires_grad) and ("bias" not in n) and p.grad is not None:
                _msg += '{}={}\n'.format(n, p.grad.abs().mean())
        if len(_msg) > 0:
            print_color(_msg[:-1], color=[191, 0, 255])

    def print_weight(self):
        _msg = 'WEIGHTS:\n'
        # for n, p in self.named_parameters():
        for layer in self.layers:
            if not hasattr(layer, 'weight'):
                continue
            p = layer.weight
            n = layer.weight.name
            if len(p.shape) == 2:
                _msg += '{}={}\n'.format(n, torch.linalg.matrix_norm(p, 2).mean())
            elif len(p.shape) == 1:
                _msg += '{}={}\n'.format(n, torch.linalg.norm(p, 2).mean())
        if len(_msg) > 0:
            print_warn(_msg[:-1])

    def forward(self, theta):
        x = self.flatten(theta)
        x = self.linear_relu_stack(x)
        return x


class Discriminator1DLipschitzWasserstein(Discriminator1DLipschitz):
    """
         Basic Discriminator1D with renormalization function and tanh final activation.
    """

    def __init__(self, theta_dim):
        super().__init__(theta_dim)
        print('### Discriminator1DLipschitzWasserstein')
        self.layers = [
            nn.Linear(theta_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            # nn.Sigmoid(),
            nn.Tanh(),
        ]
        self.linear_relu_stack = nn.Sequential(*self.layers)


class Discriminator1DHeavyTails(Discriminator1D):
    """
         Basic Discriminator1D with tanh final activation divided by 2pi.
    """

    def __init__(self, theta_dim):
        super().__init__(theta_dim)
        self.pi = torch.acos(torch.zeros(1)).item() * 2

    def forward(self, theta):
        x = self.flatten(theta)
        x = self.linear_relu_stack(x)
        x = torch.arctan(x / self.temperature) / (2 * self.pi)
        return x


class Discriminator2D(nn.Module):
    """
        2D discriminator ResNet without final activation.
    """

    def __init__(self, theta_dim, x_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.att = nn.MultiheadAttention(theta_dim, theta_dim)
        self.final = nn.Sequential(
            nn.Linear(theta_dim, 1),
            nn.Tanh(),
        )
        self.linear_relu_stack = nn.Sequential(
            nn.Unflatten(-2, (1, 64)),
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            ResBlock(16),
            ResBlock(16),
            nn.AvgPool2d(2, 2),
            ResBlock(16),
            ResBlock(16),
            nn.AvgPool2d(2, 2),
            ResBlock(16),
            ResBlock(16),
            nn.AvgPool2d(2, 2),
            ResBlock(16),
            ResBlock(16),
            nn.AvgPool2d(2, 2),
            nn.Flatten(-3),
            nn.Linear(16 * 4 * 4, theta_dim),
        )

    def forward(self, theta, x):
        x = self.linear_relu_stack(x)
        x = self.flatten(x)
        x, _ = self.att(query=theta, key=x, value=x)
        x = self.final(x)
        return x


class ResBlock(nn.Sequential):
    """ 2D ResNet block without final activation layer. """

    def __init__(self, features: int):
        super().__init__(
            nn.Conv2d(features, features, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(features, features, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + super().forward(x)


class ResBlock1D(nn.Sequential):
    """ 1D ResNet bloc kwithout final activation. """

    def __init__(self, features: int):
        super().__init__(
            nn.Linear(features, features),
            nn.ReLU(),
            nn.Linear(features, features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + super().forward(x)


class NPEWithEmbedding(nn.Module):
    """ 2D NPE network with 2D ResNet embedding network. """

    def __init__(self, dim_in=3, dim_out=64):
        super().__init__()
        from lampe.inference import NPE
        import zuko

        self.npe = NPE(dim_in, 8, build=zuko.flows.NSF, hidden_features=[128] * 3, activation=nn.ELU)
        self.embedding = nn.Sequential(
            nn.Unflatten(-2, (1, dim_out)),
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            ResBlock(16),
            ResBlock(16),
            nn.AvgPool2d(2, 2),
            ResBlock(16),
            ResBlock(16),
            nn.AvgPool2d(2, 2),
            ResBlock(16),
            ResBlock(16),
            nn.AvgPool2d(2, 2),
            ResBlock(16),
            ResBlock(16),
            nn.AvgPool2d(2, 2),
            nn.Flatten(-3),
            nn.Linear(16 * 4 * 4, 8),
        )

    def forward(self, theta: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.npe(theta, self.embedding(x))

    def flow(self, x: torch.Tensor):  # -> Distribution
        return self.npe.flow(self.embedding(x))


class wrappe_distribution(torch.distributions.distribution.Distribution):
    def __init__(self, fnc):
        self.fnc = fnc

    def sample(self, sample_shape: torch.Size = torch.Size()) -> torch.Tensor:
        return self.fnc(num_samples=int(torch.Size(sample_shape).numel()))


""" WorleyNoise namespace """


class WorleyNoise:
    """
        Example simulator to generate data set for 2D NPE training.
    """

    def __init__(self):
        self.domain = torch.cartesian_prod(
            torch.linspace(0, 1, 64),
            torch.linspace(0, 1, 64),
        )
        self.LOWER = torch.tensor([10.0, 0.1, 1.0])
        self.UPPER = torch.tensor([50.0, 0.5, 2.0])

    def __call__(self, theta: torch.Tensor) -> torch.Tensor:
        import numpy as np
        lmbda, sigma, p = self.postprocess(theta)

        mu = torch.rand(2)
        cores = torch.rand(np.random.poisson(lmbda), 2)

        # Distortion
        x = self.domain
        x = x + torch.exp(-(x - mu).square().sum(dim=-1, keepdim=True) / sigma ** 2) * (x - mu)

        # Cells
        x = torch.cdist(x, cores, p=p)
        x = torch.min(x, dim=-1).values
        x = x / x.max()

        return x.reshape(64, 64)

    def postprocess(self, theta: torch.Tensor) -> torch.Tensor:
        return (theta + 1) / 2 * (self.UPPER - self.LOWER) + self.LOWER


""" Speckle namespace """


class SpeckleNoise:
    """
        Example simulator to generate data set for 2D NPE training.
    """

    def __init__(self, renorm=False, sampling=1, imgSize=64):
        self.LOWER = torch.tensor([0.05])
        self.UPPER = torch.tensor([0.7])
        self.sampling = sampling
        self.renorm = renorm
        self.imgSize = imgSize

        NAmax = 1 / 2 / self.sampling
        kp = torch.linspace(-NAmax, NAmax, imgSize)
        self.kx, self.ky = torch.meshgrid(kp, kp, indexing='xy')

    def __call__(self, theta: torch.Tensor) -> torch.Tensor:
        NA = self.postprocess(theta)
        mu_1, sigma_1, mu_2, sigma_2 = 0, 1, 0, 1

        field = torch.normal(torch.zeros(self.imgSize, self.imgSize) + mu_1, torch.ones(self.imgSize, self.imgSize) * sigma_1) + torch.normal(
            torch.zeros(self.imgSize, self.imgSize) + mu_2, torch.ones(self.imgSize, self.imgSize) * sigma_2) * 1j

        pupil = torch.fft.fftshift(torch.fft.fft2(field))

        pupil[(self.kx ** 2 + self.ky ** 2) > NA ** 2] = 0

        image = torch.fft.ifft2(torch.fft.fftshift(pupil))

        image = abs(image) ** 2

        if self.renorm:
            # image *= self.totI(field) / self.totI(image)
            image = (image - torch.min(image)) / (torch.max(image) - torch.min(image))

        return image.reshape(64, 64)

    def postprocess(self, theta: torch.Tensor) -> torch.Tensor:
        return (theta + 1) / 2 * (self.UPPER - self.LOWER) + self.LOWER

    def totI(self, space):
        return (abs(space) ** 2).sum()


""" GAN namespace """


class GAN_Dist(torch.distributions.Distribution):
    def __init__(self, transform: nn.Module, base: torch.distributions.Distribution, x: torch.tensor):
        super().__init__()
        self.transform = transform
        self.base = base
        self.x = x
        raise Exception('not fully implemented')

    def __repr__(self) -> str:
        from textwrap import indent
        lines = [
            f'(transform): {self.transform}',
            f'(base): {self.base}',
        ]
        lines = indent('\n'.join(lines), '  ')

        return self.__class__.__name__ + '(\n' + lines + '\n)'

    @property
    def batch_shape(self) -> torch.Size:
        return self.base.batch_shape

    @property
    def event_shape(self) -> torch.Size:
        raise Exception('not implemented')
        return self.transform.inverse_shape(self.base.event_shape)

    def expand(self, batch_shape: torch.Size, new: torch.distributions.Distribution = None):
        new = self._get_checked_instance(GAN_Dist, new)
        new.transform = self.transform
        new.base = self.base.expand(batch_shape)

        torch.distributions.Distribution.__init__(new, validate_args=False)

        return new

    def log_prob(self, theta: torch.Tensor) -> torch.Tensor:
        from torch.autograd.functional import jacobian
        z = self.base.rsample()
        from zuko.utils import broadcast
        z, self.x = broadcast(z, self.x, ignore=1)
        jac = torch.stack([jacobian(self.transform, p).view(z.shape[-1], z.shape[-1] + self.x.shape[-1]) for p in torch.tensor_split(torch.cat([z, self.x], 1), len(z), 0)])
        jac = torch.linalg.pinv(jac)
        ladj = abs(torch.sqrt(torch.det(torch.transpose(jac, -2, -1) @ jac)))

        return self.base.log_prob(theta) + ladj

    def rsample(self, shape: torch.Size = ()) -> torch.Tensor:
        if self.base.has_rsample:
            z = self.base.rsample(shape)
        else:
            z = self.base.sample(shape)

        # target_shape = list(theta.shape)
        # target_shape[-1] = self.x.shape[-1]

        from zuko.utils import broadcast
        z, self.x = broadcast(z, self.x, ignore=1)

        # print_warn('shapes', shape, z.shape, self.x.shape)
        theta = self.transform(torch.cat([z, self.x], 1))
        return theta

    def rsample_and_log_prob(self, shape: torch.Size = ()) -> Tuple[torch.Tensor, torch.Tensor]:
        raise Exception('not implemented')


class GAN_Flow(nn.Module):

    def __init__(self, features: int, context: int = 0):
        super().__init__()
        raise Exception('not fully implemented')

        import zuko
        self.base = zuko.flows.Unconditional(
            zuko.distributions.DiagNormal,
            torch.zeros(features),
            torch.ones(features),
            buffer=True,
        )

        self.main = nn.Sequential(
            nn.Linear(context + features, 128),
            nn.ReLU(True),
            nn.Linear(128, 256),
            nn.ReLU(True),
            nn.Linear(256, 512),
            nn.ReLU(True),
            nn.Linear(512, features),
        )

        self.flow = lambda z: GAN_Dist(self.main, self.base(z) if z is None else self.base(z).expand(z.shape[:-1]), z)

    def forward(self, c: torch.Tensor = None) -> torch.distributions.Distribution:
        raise Exception('not implemented')
