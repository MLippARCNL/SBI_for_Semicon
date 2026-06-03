import torch
from torch import nn


class SimpleDensityEstimator(nn.Module):

    def __init__(self, theta: torch.Tensor, x: torch.Tensor, *args, hidden=64, latent=10, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.x_dim = x[0].numel()
        self.theta_dim = theta[0].numel()

        self.hidden = hidden  # 256
        self.latent = latent  # 64

        self.mean = torch.nn.Sequential(
            nn.Linear(self.x_dim, self.hidden, bias=False),
            nn.Tanh(),
            nn.Linear(self.hidden, self.hidden // 2),
            nn.SELU(),
            nn.Linear(self.hidden // 2, self.latent),
            nn.SELU(),
            nn.Linear(self.latent, self.theta_dim),
            nn.Tanh(),
        )

        self.scale = torch.nn.Sequential(
            nn.Linear(self.x_dim, self.hidden, bias=False),
            nn.Tanh(),
            nn.Linear(self.hidden, self.hidden // 2),
            nn.SELU(),
            nn.Linear(self.hidden // 2, self.latent),
            nn.SELU(),
            nn.Linear(self.latent, self.theta_dim ** 2),
            nn.ReLU(),
        )

    def log_prob(self, theta: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        mean_x = self.mean(context.flatten(1))
        # return torch.distributions.normal.Normal(loc=mean_x, scale=torch.ones_like(mean_x)).log_prob(theta.flatten(1)).squeeze()
        scale_x = self.scale(context.flatten(1)).reshape((-1, self.theta_dim, self.theta_dim)) + torch.eye(self.theta_dim)
        for i in range(self.theta_dim):
            for j in range(i + 1, self.theta_dim):
                scale_x[:, i, j] = 0.0
        # _prob = torch.distributions.normal.Normal(loc=mean_x, scale=scale_x).log_prob(theta.flatten(1)).squeeze()
        # return _prob if len(_prob.shape) == 1 else _prob.prod(dim=-1)
        from utility import print_info
        probs = [
            torch.distributions.multivariate_normal.MultivariateNormal(loc=_m, scale_tril=_s).log_prob(_t) for _t, _m, _s in zip(theta.flatten(1), mean_x, scale_x)
        ]

        return torch.stack(probs)

    def sample(self, num_samples, context: torch.Tensor) -> torch.Tensor:
        if not hasattr(num_samples, '__iter__'):
            num_samples = (num_samples,)
        # mean_x = self.mean(context.flatten(1))
        # # samples = torch.distributions.normal.Normal(loc=mean_x, scale=torch.ones_like(mean_x)).sample(torch.Size(num_samples))  # (num_samples, batch_size, theta_dim)
        # scale_x = self.scale(context.flatten(1)) + 1
        # samples = torch.distributions.normal.Normal(loc=mean_x, scale=scale_x).sample(torch.Size(num_samples))  # (num_samples, batch_size, theta_dim)

        mean_x = self.mean(context.flatten(1))
        # return torch.distributions.normal.Normal(loc=mean_x, scale=torch.ones_like(mean_x)).log_prob(theta.flatten(1)).squeeze()
        scale_x = self.scale(context.flatten(1)).reshape((-1, self.theta_dim, self.theta_dim)) + torch.eye(self.theta_dim)
        for i in range(self.theta_dim):
            for j in range(i + 1, self.theta_dim):
                scale_x[:, i, j] = 0.0
        # _prob = torch.distributions.normal.Normal(loc=mean_x, scale=scale_x).log_prob(theta.flatten(1)).squeeze()
        # return _prob if len(_prob.shape) == 1 else _prob.prod(dim=-1)
        from utility import print_info
        samples = ([
            torch.distributions.multivariate_normal.MultivariateNormal(loc=_m, scale_tril=_s).sample(torch.Size(num_samples)) for _m, _s in zip(mean_x, scale_x)
        ])
        samples = torch.stack(samples)
        return samples.permute(1, 0, 2)  # (batch_size, num_samples, theta_dim)

    def forward(self, x):
        raise NotImplementedError("Done call this?! Think about what your are doing ....")
