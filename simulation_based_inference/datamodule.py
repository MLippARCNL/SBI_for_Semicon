from __future__ import annotations

from typing import Literal

import sbibm
import torch
from lampe.data import JointLoader, JointDataset
from sbi.inference import simulate_for_sbi
from torch.utils.data import DataLoader, TensorDataset, ConcatDataset

from datamodule import SBIDataModuleInterface, IterativeSBIDataModuleInterface

__all__ = ['SBIDataModuleDynamic', 'SBIDataModuleStatic', 'SBIDataModuleIterative']


class SBIDataModuleDynamic(SBIDataModuleInterface):
    def __init__(self, task_name: str, batch_size=512, **kwargs):
        super().__init__(**kwargs)
        self._task = sbibm.get_task(task_name)
        self.batch_size = batch_size
        self._prior = None

    @property
    def prior(self):
        if self._prior is None:
            self._prior = torch.distributions.uniform.Uniform(low=self._task.prior_dist.base_dist.low.to(self.device), high=self._task.prior_dist.base_dist.high.to(self.device))
        return self._prior

    @property
    def simulator(self):
        return lambda args: self._task.get_simulator()(args.to('cpu'))[0].to(self.device)

    @property
    def dim_data(self):
        return self._task.dim_data

    @property
    def dim_parameters(self):
        return self._task.dim_parameters

    @property
    def task_name(self):
        return self._task.name

    @task_name.setter
    def task_name(self, name: str):
        # invalidate all data
        self._task = sbibm.get_task(name)

    @property
    def reference_samples(self):
        return self._task.get_reference_posterior_samples(num_observation=1)

    @property
    def device(self):
        return self.trainer.lightning_module.device

    def setup(self, stage: str):
        if stage == "predict":
            self.observation = self._task.get_observation(num_observation=1)

    def train_dataloader(self):
        return JointLoader(self.prior, self.simulator, batch_size=self.batch_size)

    def val_dataloader(self):
        return JointLoader(self.prior, self.simulator, batch_size=self.batch_size)

    def test_dataloader(self):
        return JointLoader(self.prior, self.simulator, batch_size=1)

    def predict_dataloader(self):
        return DataLoader(TensorDataset(self.observation.squeeze()), batch_size=1)


class SBIDataModuleStatic(SBIDataModuleInterface):
    def __init__(self, task_name: Literal[
        'bernoulli_glm', 'gaussian_linear', 'gaussian_linear_uniform', 'gaussian_mixture', 'lotka_volterra', 'sir', 'slcp', 'two_moons', 'slcp_distractors', 'bernoulli_glm_raw'],
                 budget: int, batch_size=512, **kwargs):
        super().__init__(**kwargs)
        self._task = sbibm.get_task(task_name)
        self._budget = budget
        self.batch_size = batch_size
        self._prior = None
        self._train_dataloader = None
        self._val_dataloader = None
        self._test_dataloader = None

        if task_name == 'bernoulli_glm_raw':
            self._prior = self._task.prior_dist

    @property
    def prior(self):
        if self._prior is None:
            self._prior = torch.distributions.uniform.Uniform(low=self._task.prior_dist.base_dist.low.to(self.device), high=self._task.prior_dist.base_dist.high.to(self.device))
        return self._prior

    @property
    def simulator(self):
        return lambda args: self._task.get_simulator()(args.to('cpu')).to(self.device)

    @property
    def dim_data(self):
        return torch.Size((self._task.dim_data,))

    @property
    def dim_parameters(self):
        return torch.Size((self._task.dim_parameters,))

    @property
    def task_name(self):
        return self._task.name

    @task_name.setter
    def task_name(self, name: str):
        # invalidate all data
        self._task = sbibm.get_task(name)

    @property
    def reference_samples(self) -> torch.Tensor:
        return self._task.get_reference_posterior_samples(num_observation=1)

    @property
    def observation(self):
        return self._task.get_observation(num_observation=1)

    def get_x_star(self):
        return self.observation

    @property
    def device(self):
        return self.trainer.lightning_module.device

    def setup(self, stage: str):
        if stage == "fit":
            _theta, _x = simulate_for_sbi(self.simulator, self.prior, num_simulations=self._budget, show_progress_bar=False)
            self._train_dataloader = JointDataset(_theta, _x, batch_size=self.batch_size)
            _theta, _x = simulate_for_sbi(self.simulator, self.prior, num_simulations=self._budget, show_progress_bar=False)
            self._val_dataloader = JointDataset(_theta, _x, batch_size=self.batch_size)
        elif stage == "validate":
            _theta, _x = simulate_for_sbi(self.simulator, self.prior, num_simulations=self._budget, show_progress_bar=False)
            self._val_dataloader = JointDataset(_theta, _x, batch_size=self.batch_size)
        elif stage == "test":
            _theta, _x = simulate_for_sbi(self.simulator, self.prior, num_simulations=self._budget, show_progress_bar=False)
            self._test_dataloader = JointDataset(_theta, _x, batch_size=self.batch_size)

    def train_dataloader(self):
        return DataLoader(self._train_dataloader, batch_size=self.batch_size, num_workers=0) if self._train_dataloader is not None else None

    def val_dataloader(self):
        return DataLoader(self._val_dataloader, batch_size=self.batch_size, num_workers=0) if self._val_dataloader is not None else None

    def test_dataloader(self):
        return DataLoader(self._test_dataloader, batch_size=1, num_workers=0) if self._test_dataloader is not None else None

    def predict_dataloader(self):
        return DataLoader(TensorDataset(self.observation), batch_size=1, num_workers=0)


class SBIDataModuleIterative(SBIDataModuleStatic, IterativeSBIDataModuleInterface):
    def update_train_data(self, theta):
        x = torch.cat([self.simulator(_t) for _t in theta])
        self._train_dataloader = ConcatDataset([self._train_dataloader, JointDataset(theta, x, batch_size=self.batch_size)])

    def get_x_star(self):
        return self._task.get_observation(num_observation=1).to(self.device)
