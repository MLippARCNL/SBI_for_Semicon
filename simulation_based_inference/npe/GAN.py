import torch
import torch.nn as nn
from torch.nn.modules.module import T
from torch.optim import Optimizer
from torch.nn.utils.parametrizations import spectral_norm
from lampe.utils import GDStep
from utility import print_warn, print_success, print_color
from typing import *


class DCGAN(nn.Module):

    def __init__(self, latent_dim: int, feature_size: int = 64, number_color_channels: int = 3):
        super().__init__()
        print('### GAN_generator')
        self.flatten = nn.Flatten()
        self.latent_dim = latent_dim
        self.feature_size = feature_size
        self.layers = [
            # input is Z, going into a convolution
            nn.ConvTranspose2d(self.latent_dim, self.feature_size * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(self.feature_size * 8),
            nn.ReLU(True),
            # state size. ``(feature_size*8) x 4 x 4``
            nn.ConvTranspose2d(self.feature_size * 8, self.feature_size * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(self.feature_size * 4),
            nn.ReLU(True),
            # state size. ``(feature_size*4) x 8 x 8``
            nn.ConvTranspose2d(self.feature_size * 4, self.feature_size * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(self.feature_size * 2),
            nn.ReLU(True),
            # state size. ``(feature_size*2) x 16 x 16``
            nn.ConvTranspose2d(self.feature_size * 2, self.feature_size, 4, 2, 1, bias=False),
            nn.BatchNorm2d(self.feature_size),
            nn.ReLU(True),
            # state size. ``(feature_size) x 32 x 32``
            nn.ConvTranspose2d(self.feature_size, number_color_channels, 4, 2, 1, bias=False),
            nn.Tanh()
            # state size. ``(number_color_channels) x 64 x 64``
        ]
        self.linear_relu_stack = nn.Sequential(*self.layers)

    def forward(self, z):
        x = self.flatten(z)
        x = self.linear_relu_stack(x)
        return x

    def print_grad(self):
        _msg = ''
        for n, p in self.named_parameters():
            if (p.requires_grad) and ("bias" not in n) and p.grad is not None:
                _msg += '{}={}\n'.format(n, p.grad.abs().mean())
        if len(_msg) > 0:
            print_color(_msg[:-1], color=[191, 0, 255])
