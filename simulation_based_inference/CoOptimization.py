from __future__ import annotations

from sbi.utils import posterior_nn

from datamodule import SBIDataModuleInterface
from .module import NpeModule
from .datamodule import SBIDataModuleStatic
from typing import Callable, Literal
import inspect
from itertools import islice
import sbibm
import torch
import plotly
import plotly.express as px
import plotly.graph_objects as go
from lampe.data import JointLoader, JointDataset
from sbi.inference import simulate_for_sbi
from torch.utils.data import DataLoader, TensorDataset, ConcatDataset
from sbi.inference.posteriors import DirectPosterior
import copy


class CoOptimizationModule(NpeModule):
    def __init__(self,
                 density_estimator_model: str | Callable = "nsf",  # "nsf", "maf"
                 num_transforms: int = 3,
                 hidden_features: int = 64,
                 learning_rate: float = 5e-4,
                 embedding: Literal['unet', 'scalar'] = 'scalar',
                 unet_embedding_latent: int = 10,
                 unet_embedding_channel: int = 1,
                 learning_rate_Adam: float = 0.001,
                 learning_rate_SGD: float = 0.1,
                 validation_size: int = 1,
                 gamma: float = 0.0,
                 f: int = 0,
                 show_train_summary=True,
                 resume_training=False,
                 clip_max_norm=None,
                 force_first_round_loss=True,
                 discard_prior_samples=True,
                 ):
        kwargs = {k: v for k, v in locals().items() if (k in inspect.getfullargspec(super(CoOptimizationModule, self).__init__)[0] and k not in ['self'])}

        super().__init__(**kwargs)

    def setup(self, stage: str) -> None:
        """
            This hook is called on every process when using DDP.
            stage (str) – either 'fit', 'validate', 'test', or 'predict'
        """
        if hasattr(self.datamodule, 'hparams'):
            import warnings
            for key, value in self.datamodule.hparams.items():
                if key in self.hparams and self.hparams[key] != self.datamodule.hparams[key]:
                    warnings.warn(f'Cannot load hparams because there are conflicts or "{key}":{self.hparams[key]} != {self.datamodule.hparams[key]}')
            # self.save_hyperparameters(self.datamodule.hparams)
        if stage == 'validate' and not self.trainer.validate_loop.inference_mode:
            warnings.warn("MAP estimation only works with 'inference_mode=False' which is not set for validation.", UserWarning)
        if stage == 'test' and not self.trainer.test_loop.inference_mode:
            warnings.warn("MAP estimation only works with 'inference_mode=False' which is not set for testing.", UserWarning)
        if stage == 'predict' and not self.trainer.predict_loop.inference_mode:
            warnings.warn("MAP estimation only works with 'inference_mode=False' which is not set for prediction.", UserWarning)
        if self._neural_net is None:
            if not issubclass(type(self.datamodule), SBIDataModuleInterface):
                warnings.warn("NpeModule only works only with datamodules of the type SBIDataModuleInterface. Wrong datamodule detected!")

            self.save_hyperparameters(dict(x_shape=self.datamodule.dim_data, theta_shape=self.datamodule.dim_parameters))
            print(self.hparams)

            _density_estimator = posterior_nn(
                model=self.hparams.density_estimator_model,
                hidden_features=self.hparams.hidden_features,
                num_transforms=self.hparams.num_transforms,
                embedding_net=self.build_embedding(torch.Size([9])).to(self.device),
            )

            # Use only training data for building the neural net (z-scoring transforms)
            _datamodule = self.trainer.train_dataloader or self.trainer.val_dataloaders or self.trainer.predict_dataloaders or self.trainer.test_dataloaders
            if _datamodule is None:
                _datamodule = self.datamodule.train_dataloader() or self.datamodule.val_dataloader() or self.datamodule.test_dataloader()

            _len = self.trainer.limit_train_batches
            if isinstance(_len, float):
                _len = int(len(_datamodule) * _len)
            theta = torch.cat([_b[0] for _b in islice(_datamodule, 0, _len)])
            x = torch.cat([_b[1] for _b in islice(_datamodule, 0, _len)])

            if len(self.datamodule.prior.sample()) != len(theta[0]):
                import warnings
                warnings.warn(f"prior shape mismatch: {len(self.datamodule.prior.sample())} != {len(theta[0])} but let me cook ...")
                raise RuntimeError(f"This should be fixed in the datamodule!")
                # kwargs = {name: getattr(self.datamodule.prior, name) for name in self.datamodule.prior.arg_constraints.keys()}
                # self._prior = self.datamodule.prior.__class__(**kwargs)

            self._neural_net = _density_estimator(theta.to(self.device), x.to(self.device))

    @property
    def posterior(self) -> DirectPosterior:
        if self._posterior is None or self._posterior._device != self.device:
            assert self._neural_net is not None
            self._posterior = DirectPosterior(
                posterior_estimator=self._neural_net,
                prior=self.datamodule.prior,
                device=str(self.device),
                x_shape=torch.Size([1, 9]),
            )
        return copy.deepcopy(self._posterior)

    def logCorner(self, with_map=False, psi=None, name=None):
        try:
            torch.set_grad_enabled(True)

            toPLT = lambda c: px.colors.unconvert_from_RGB_255(px.colors.unlabel_rgb(c))

            valid_theta = next(self.datamodule.train_dataloader().__iter__())[0][0:1]  # 0 means theta, 0:1 means batch of size 1
            valid_x = next(self.datamodule.train_dataloader().__iter__())[1][0:1]  # 1 means x, 0:1 means batch of size 1
            if hasattr(self.datamodule, 'reference_samples') and self.datamodule.predict_dataloader() is not None:
                valid_x = next(self.datamodule.predict_dataloader().__iter__())[0]
                valid_theta = self.datamodule.reference_samples
            if psi is not None:
                valid_x[:, 0] = psi
            posterior_samples = self.posterior.set_default_x(valid_x).sample((1_000,), show_progress_bars=False).to('cpu')
            import lampe.plots
            import numpy as np
            low = np.array([-10])
            high = np.array([-10])
            if self.datamodule is not None and self.datamodule.prior is not None and hasattr(self.datamodule.prior, 'low'):
                low = self.datamodule.prior.low.to('cpu').numpy()
                high = self.datamodule.prior.high.to('cpu').numpy()
            fig = lampe.plots.corner(
                posterior_samples.numpy(),
                domain=(low, high),
                smooth=2,
                labels=[r"$\theta_0$", r"$\theta_1$", r"$\theta_2$", r"$\theta_3$", r"$\theta_4$"],
                legend=r'model',
                figsize=(4.8, 4.8),
            )
            if len(valid_theta) > 1:
                fig = lampe.plots.corner(
                    valid_theta.to('cpu').numpy(),
                    smooth=2,
                    legend=r'true',
                    figure=fig,
                    color=toPLT(plotly.colors.DEFAULT_PLOTLY_COLORS[1]),
                )
            else:
                lampe.plots.mark_point(fig, valid_theta.to('cpu').numpy()[0], legend="true", marker='*', color=toPLT(plotly.colors.DEFAULT_PLOTLY_COLORS[1]))
            ## takes 4 ever
            if with_map:
                try:
                    _map = self.posterior.set_default_x(valid_x).map(show_progress_bars=False).to('cpu')
                    lampe.plots.mark_point(fig, _map.numpy(), legend="MAP", marker='s', color=toPLT(plotly.colors.DEFAULT_PLOTLY_COLORS[0]))
                except torch.cuda.OutOfMemoryError as excep:
                    import warnings
                    warnings.warn("MAP was not calculated because of low memory.\n" + str(excep))

            fig.suptitle(self.run_name)

            tensorboard = self.logger.experiment
            tensorboard.add_figure('corner' + (name or ''), figure=fig, global_step=self._corner_step)
            self._corner_step += 1
        except BaseException:
            import traceback
            from utility import print_warn
            print_warn(traceback.format_exc())


class CoOptimizationDatamodule(SBIDataModuleStatic):

    def __init__(self, reference: bool = False, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reference = reference
        self.psi = None

    @property
    def prior(self):
        if self._prior is None:
            self._prior = torch.distributions.uniform.Uniform(low=self._task.prior_dist.base_dist.low.to(self.device)[1:],
                                                              high=self._task.prior_dist.base_dist.high.to(self.device)[1:])
        return self._prior

    @property
    def simulator(self):
        def sim(args: torch.Tensor) -> torch.Tensor:
            if args.dim() < 2:
                args = args.reshape((1, -1))
            if args.size(1) != self._task.dim_parameters:
                _tmp = torch.distributions.uniform.Uniform(low=self._task.prior_dist.base_dist.low.to(self.device)[0],
                                                           high=self._task.prior_dist.base_dist.high.to(self.device)[0]).sample(torch.Size([1, args.size(0)]))
                _theta_null = torch.cat((_tmp, args.to(self.device)), dim=1)
            else:
                assert (args[:, 0] == args[0, 0]).all()
                _theta_null = args

            if self.reference:
                return self._task.get_simulator()(_theta_null.to('cpu')).to(self.device)

            return torch.cat((self._task.get_simulator()(_theta_null.to('cpu')).to(self.device), _theta_null[:, :1]), dim=1)

        return sim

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
            _theta = self.prior.sample(torch.Size([self._budget, ]))
            self.psi = torch.distributions.uniform.Uniform(low=self._task.prior_dist.base_dist.low.to(self.device)[0],
                                                           high=self._task.prior_dist.base_dist.high.to(self.device)[0]).sample(torch.Size([1]))
            print(f"{self.psi=}")
            _theta = torch.cat((torch.ones((len(_theta), 1)) * self.psi, _theta), dim=1)
            assert (_theta[:,0]==self.psi).all(), f"not psi!!! same:{(_theta[:,0]==_theta[0,0]).all()} {self.psi=} {_theta[0,0]=} {_theta[1,0]=}"
            _x = self.simulator(_theta)
            # _x = torch.cat((_x, _theta[:, :1]), dim=1)
            _theta = _theta[:, 1:]
            self._test_dataloader = JointDataset(_theta, _x, batch_size=self.batch_size)

    @property
    def reference_samples(self) -> torch.Tensor:
        return self._task.get_reference_posterior_samples(num_observation=1)[:, 1:]

    @property
    def observation(self):
        _observation = self._task.get_observation(num_observation=1)
        _theta_zero = self._task.get_reference_posterior_samples(num_observation=1).mean(dim=0)[0]
        if self.reference:
            return _observation
        return torch.cat((_observation, torch.ones((_observation.size(0), 1)) * _theta_zero), dim=1)
