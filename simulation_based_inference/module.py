from __future__ import annotations

import copy
import inspect
import pdb
import warnings
from collections import OrderedDict
from itertools import islice
from typing import Any, Callable, Literal, List

import lightning as L
import matplotlib.pyplot as plt
import numpy as np
import plotly
import plotly.express as px
import plotly.graph_objects as go
import torch
import torch.optim as optim
from lightning.pytorch import loggers as pl_loggers
from lightning.pytorch.utilities.types import STEP_OUTPUT
from sbi.inference.posteriors import DirectPosterior
from sbi.utils import posterior_nn
from torch import nn, Tensor

from .npe.discriminator import Discriminator1DLipschitzWasserstein
from .plotting import my_corner_plot, mark_point
from datamodule import SBIDataModuleInterface, IterativeSBIDataModuleInterface
from lightning.pytorch.cli import OptimizerCallable, LRSchedulerCallable

__all__ = ['NpeModule', 'NpeTVModule', 'IterativeNpeModule', 'IterativePriorNpeModule']


class NpeModule(L.LightningModule):
    def __init__(self,
                 density_estimator_model: str | Callable = "nsf",
                 num_transforms: int = 3,
                 hidden_features: int = 64,
                 embedding: Literal['unet', 'scalar', 'none', 'mlp'] = 'scalar',
                 embedding_latent: int = 10,
                 embedding_channel: int = 1,
                 embedding_n_layers: int = 4,
                 optimizer: OptimizerCallable = optim.Adam,
                 scheduler: LRSchedulerCallable = None,
                 ):
        super().__init__()

        import inspect
        from functools import partial
        self.save_hyperparameters = partial(self.save_hyperparameters, frame=inspect.currentframe(), logger=True)

        self.ignore_parameter(["density_estimator", "dataModule", "_class_path"])

        self.save_hyperparameters(ignore=self._ignore_parameter)
        self._neural_net = None
        self._posterior = None
        self.optimizer = optimizer
        self.scheduler = scheduler

        if self.hparams.embedding == 'scalar':
            self.build_embedding = self.build_scalar_embedding
        elif self.hparams.embedding == 'unet':
            self.build_embedding = self.build_unet_embedding
        elif self.hparams.embedding == 'mlp':
            self.build_embedding = self.build_MLP_embedding
        elif self.hparams.embedding == 'none':
            self.build_embedding = nn.Identity()
        else:
            raise NotImplementedError(f'{self.hparams.embedding} is unkown embedding')

        self._neural_net = None
        self._corner_step = 0

    def ignore_parameter(self, value):
        if not hasattr(self, '_ignore_parameter'):
            self._ignore_parameter = []
        self._ignore_parameter += value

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
                embedding_net=self.build_embedding(self.hparams.x_shape).to(self.device),
            )

            # Use only training data for building the neural net (z-scoring transforms)
            _datamodule = self.trainer.train_dataloader or self.trainer.val_dataloaders or self.trainer.test_dataloaders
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
                raise RuntimeError(f"This should be fixed in the datamodule! {len(self.datamodule.prior.sample())} != {len(theta[0])}")
                # kwargs = {name: getattr(self.datamodule.prior, name) for name in self.datamodule.prior.arg_constraints.keys()}
                # self._prior = self.datamodule.prior.__class__(**kwargs)

            self._neural_net = _density_estimator(theta.to(self.device), x.to(self.device))

    @property
    def datamodule(self) -> SBIDataModuleInterface:
        return self.trainer.datamodule

    @property
    def posterior(self) -> DirectPosterior:
        if self._posterior is None or self._posterior._device != self.device:
            assert self._neural_net is not None
            self._posterior = DirectPosterior(
                posterior_estimator=self._neural_net,
                prior=self.datamodule.prior,
                device=str(self.device),
                x_shape=torch.Size([1]) + self.hparams.x_shape,
            )
        return copy.deepcopy(self._posterior)

    @property
    def run_name(self) -> str:
        return self.logger.version

    def forward(self, x_star: [], num_sample: int = 1):
        """
            Expects x_star to be a batch of x with batch size 1
        :param x_star:
        :param num_sample:
        :return:
        """
        if not isinstance(x_star, torch.Tensor):
            x_star = torch.stack(x_star).to('cpu')
        return self.posterior.set_default_x(x_star).sample(sample_shape=(num_sample,), show_progress_bars=False).to(self.device)

    def training_step(self, batch, batch_idx):
        self._posterior = None

        theta, x = batch

        self.train_log_probs_sum = 0

        train_losses = self._loss(theta, x)
        self.train_log_probs_sum -= train_losses.sum().item()

        train_log_prob_average = self.train_log_probs_sum / (len(theta))

        self.log("training_log_probs", train_log_prob_average, prog_bar=True, on_epoch=True)

        return torch.mean(train_losses)

    def validation_step(self, batch, batch_idx) -> STEP_OUTPUT:
        theta_batch, x_batch = batch

        val_losses = self._loss(
            theta_batch,
            x_batch
        )
        val_log_prob_sum = -val_losses.sum().item()
        self.log("hp_metric", val_log_prob_sum, prog_bar=True, on_epoch=True)
        validation_log_prob_average = val_log_prob_sum / (len(theta_batch))
        self.log("validation_log_probs", validation_log_prob_average, prog_bar=True, on_epoch=True)

    def on_validation_end(self) -> None:
        self.logCorner(with_map=not self.trainer.validate_loop.inference_mode)

    def _corner_plot(self, posterior_samples: Tensor, x_star: Tensor = None, reference_samples: Tensor = None, smoothing: float = 2):
        _map = None
        fig = my_corner_plot(posterior_samples, legend='model', smooth=smoothing, color=plotly.colors.DEFAULT_PLOTLY_COLORS[0])  # , domain=(LOWER, UPPER)

        if reference_samples is not None:
            if len(reference_samples) > 1:
                my_corner_plot(reference_samples.to('cpu'), legend='true', figure=fig, smooth=smoothing, color=plotly.colors.DEFAULT_PLOTLY_COLORS[1])
            else:
                mark_point(figure=fig, point=reference_samples.to('cpu')[0], legend="true", color=plotly.colors.DEFAULT_PLOTLY_COLORS[1])

        if x_star is not None and not self.trainer.predict_loop.inference_mode:
            try:
                _map = self.posterior.set_default_x(x_star).map(show_progress_bars=False).to('cpu')
                mark_point(figure=fig, point=_map, legend="MAP")
            except torch.cuda.OutOfMemoryError as excep:
                import warnings
                warnings.warn("MAP was not calculated because of low memory.\n" + str(excep))

        fig.update_xaxes(minor=dict(ticklen=0, tickcolor="black"), tickfont=dict(color="rgba(0,0,0,0)", size=1), title_standoff=5)
        fig.update_yaxes(minor=dict(ticklen=0, tickcolor="black"), tickfont=dict(color="rgba(0,0,0,0)", size=1), title_standoff=1)

        fig.update_layout(
            title_text=self.run_name,
            # boxmode='group',
            # boxgap=0.0,
            # boxgroupgap=0.0,
            # margin=dict(l=0, r=0, b=0, t=0, pad=0),
            # legend=dict(
            #     yanchor="top",
            #     y=0.99,
            #     xanchor="right",
            #     x=0.99
            # )
        )
        fig.show(config={
            'toImageButtonOptions': {
                'format': 'png',  # one of png, svg, jpeg, webp
                'filename': self.run_name,
                'height': 400,
                'width': 400,
                'scale': 3  # Multiply title/legend/axis/canvas sizes by this factor
            }
        })

        return _map, fig

    def predict_step(self, x_star) -> Any:
        torch.set_grad_enabled(True)
        if not torch.is_tensor(x_star):
            x_star = torch.cat(x_star)
        _map = None
        if not self.trainer.predict_loop.inference_mode:
            try:
                _map = self.posterior.set_default_x(x_star).map(show_progress_bars=False).to('cpu')
            except torch.cuda.OutOfMemoryError as excep:
                import warnings
                warnings.warn("MAP was not calculated because of low memory.\n" + str(excep))
        else:
            posterior_samples = (self(x_star, num_sample=1_000)).to('cpu')
            _map = posterior_samples

        return _map

    def test_step(self, batch, batch_idx: int) -> STEP_OUTPUT:
        torch.set_grad_enabled(True)
        batch_size = len(batch[0])
        for _i, (theta, x) in enumerate(zip(*batch)):
            posterior_samples = (self(x.unsqueeze(0), num_sample=10_000)).to('cpu')
            _map, fig = self._corner_plot(posterior_samples, x_star=x.unsqueeze(0), reference_samples=theta.unsqueeze(0))
            self.log_plotly("test_corner", fig, _i + batch_size * batch_idx)

    def configure_optimizers(self):
        optimizer = self.optimizer(list(self._neural_net.parameters()))

        if self.scheduler is None:
            return optimizer

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": self.scheduler(optimizer),
                "monitor": "hp_metric",
                "frequency": 1,
                "interval": "epoch",
            },
        }

    def _loss(self, theta: Tensor, x: Tensor) -> Tensor:

        log_prob = self._neural_net.log_prob(theta, x)

        return -log_prob

    def logCorner(self, with_map=False):
        try:
            torch.set_grad_enabled(True)

            toPLT = lambda c: px.colors.unconvert_from_RGB_255(px.colors.unlabel_rgb(c))

            valid_theta = next(self.datamodule.train_dataloader().__iter__())[0][0:1]  # 0 means theta, 0:1 means batch of size 1
            valid_x = next(self.datamodule.train_dataloader().__iter__())[1][0:1]  # 1 means x, 0:1 means batch of size 1
            if hasattr(self.datamodule, 'reference_samples') and self.datamodule.predict_dataloader() is not None:
                valid_x = next(self.datamodule.predict_dataloader().__iter__())[0]
                valid_theta = self.datamodule.reference_samples

            posterior_samples = self.posterior.set_default_x(valid_x).sample((1_000,), show_progress_bars=False).to('cpu')
            import lampe.plots
            low = np.array([-10])
            high = np.array([-10])
            if self.datamodule is not None and self.datamodule.prior is not None and hasattr(self.datamodule.prior, 'low'):
                low = self.datamodule.prior.low.to('cpu').numpy()
                high = self.datamodule.prior.high.to('cpu').numpy()
            fig = lampe.plots.corner(
                posterior_samples.numpy(),
                domain=(low, high),
                smooth=2,
                labels=[rf"$\theta_{_i}$" for _i in range(posterior_samples.shape[-1])],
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
            tensorboard.add_figure('corner', figure=fig, global_step=self._corner_step)
            self._corner_step += 1
        except BaseException:
            import traceback
            from utility import print_warn
            print_warn(traceback.format_exc())

    def build_scalar_embedding(self, dim_data):
        hidden = 64
        latent = 10
        if hasattr(dim_data, '__len__'):
            if len(dim_data) > 1:
                raise RuntimeError(f"dim_data = {dim_data} is higher dimensional than expected (1-dim)")
            else:
                dim_data = dim_data.numel()
        return torch.nn.Sequential(
            torch.nn.Linear(dim_data, hidden),
            torch.nn.SELU(),
            torch.nn.Linear(hidden, hidden),
            torch.nn.SELU(),
            torch.nn.Linear(hidden, hidden),
            torch.nn.SELU(),
            torch.nn.Linear(hidden, latent))

    def build_MLP_embedding(self, dim_data):
        if len(dim_data) != 3:
            warnings.warn(f"UnetNpeModule only works with x data of the shape (channel, width, height) but shape {dim_data} was given.", UserWarning)

        C, H, W = dim_data
        dim_in = C * H * W

        layers: List[nn.Module] = [nn.Flatten(-3)]
        for _ in range(self.hparams.embedding_n_layers - 1):
            layers.append(nn.Linear(dim_in, self.hparams.embedding_latent))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            dim_in = self.hparams.embedding_latent
        layers.append(nn.Linear(dim_in, self.hparams.embedding_latent))
        return nn.Sequential(*layers)

    def build_unet_embedding(self, dim_data):
        latent = self.hparams.embedding_latent
        channel = self.hparams.embedding_channel

        if len(dim_data) != 3:
            warnings.warn(f"UnetNpeModule only works with x data of the shape (channel, width, height) but shape {dim_data} was given.", UserWarning)

        layers: List[nn.Module] = []

        for _i in range(self.hparams.embedding_n_layers):
            layers.append(self._block(channel, latent * 2 ** _i, name=f"unet_block{_i + 1}"))
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            channel = latent * 2 ** _i
        layers.append(self._block(channel, latent, name="bottleneck"))
        layers.append(nn.Flatten())
        layers.append(self.build_scalar_embedding(latent * dim_data[-1] * dim_data[-2] // 2 ** (2 * self.hparams.embedding_n_layers)))

        return nn.Sequential(*layers)

    @staticmethod
    def _block(in_channels, features, name):
        return nn.Sequential(
            OrderedDict(
                [
                    (
                        name + "conv1",
                        nn.Conv2d(
                            in_channels=in_channels,
                            out_channels=features,
                            kernel_size=3,
                            padding=1,
                            bias=False,
                        ),
                    ),
                    (name + "norm1", nn.BatchNorm2d(num_features=features)),
                    (name + "relu1", nn.ReLU(inplace=True)),
                    (
                        name + "conv2",
                        nn.Conv2d(
                            in_channels=features,
                            out_channels=features,
                            kernel_size=3,
                            padding=1,
                            bias=False,
                        ),
                    ),
                    (name + "norm2", nn.BatchNorm2d(num_features=features)),
                    (name + "relu2", nn.ReLU(inplace=True)),
                ]
            )
        )

    def log_plotly(self, name: str, fig: go.Figure, step=None):
        import io
        from matplotlib.image import imread

        tensorboard: pl_loggers.TensorBoardLogger = self.trainer.logger
        tensorboard.experiment.add_images(name, global_step=step, img_tensor=imread(io.BytesIO(fig.to_image(format='png')))[:, :, :3], dataformats='HWC')

    def log_matplotlib(self, name: str, fig=None, step=None):
        import matplotlib.pyplot as plt

        if fig is None:
            fig = plt.gcf()

        tensorboard: pl_loggers.TensorBoardLogger = self.trainer.logger
        tensorboard.experiment.add_figure(name, fig, global_step=step)

    def summary(self, batch_size=-1):
        model = self._neural_net
        input_size = tuple(self.hparams.x_shape)

        def register_hook(module):

            def hook(module, input, output):
                class_name = str(module.__class__).split(".")[-1].split("'")[0]
                module_idx = len(summary)

                m_key = "%s-%i" % (class_name, module_idx + 1)
                summary[m_key] = OrderedDict()
                summary[m_key]["input_shape"] = list(input[0].size())
                summary[m_key]["input_shape"][0] = batch_size
                if isinstance(output, (list, tuple)):
                    summary[m_key]["output_shape"] = [
                        [-1] + list(o.size())[1:] for o in output
                    ]
                else:
                    summary[m_key]["output_shape"] = list(output.size())
                    summary[m_key]["output_shape"][0] = batch_size

                params = 0
                if hasattr(module, "weight") and hasattr(module.weight, "size"):
                    params += torch.prod(torch.LongTensor(list(module.weight.size())))
                    summary[m_key]["trainable"] = module.weight.requires_grad
                if hasattr(module, "bias") and hasattr(module.bias, "size"):
                    params += torch.prod(torch.LongTensor(list(module.bias.size())))
                summary[m_key]["nb_params"] = params

            if (
                    not isinstance(module, nn.Sequential)
                    and not isinstance(module, nn.ModuleList)
                    and not (module == model)
            ):
                hooks.append(module.register_forward_hook(hook))

        # create properties
        summary = OrderedDict()
        hooks = []

        # register hook
        model.apply(register_hook)

        self.forward(torch.rand(self.hparams.x_shape))

        # remove these hooks
        for h in hooks:
            h.remove()

        print("----------------------------------------------------------------")
        line_new = "{:>20}  {:>25} {:>15}".format("Layer (type)", "Output Shape", "Param #")
        print(line_new)
        print("================================================================")
        total_params = 0
        total_output = 0
        trainable_params = 0
        for layer in summary:
            # input_shape, output_shape, trainable, nb_params
            line_new = "{:>20}  {:>25} {:>15}".format(
                layer,
                str(summary[layer]["output_shape"]),
                "{0:,}".format(summary[layer]["nb_params"]),
            )
            total_params += summary[layer]["nb_params"]
            total_output += np.prod(summary[layer]["output_shape"])
            if "trainable" in summary[layer]:
                if summary[layer]["trainable"] == True:
                    trainable_params += summary[layer]["nb_params"]
            print(line_new)

        # assume 4 bytes/number (float on cuda).
        total_input_size = abs(np.prod(input_size) * batch_size * 4. / (1024 ** 2.))
        total_output_size = abs(2. * total_output * 4. / (1024 ** 2.))  # x2 for gradients
        total_params_size = abs(total_params.numpy() * 4. / (1024 ** 2.))
        total_size = total_params_size + total_output_size + total_input_size

        print("================================================================")
        print("Total params: {0:,}".format(total_params))
        print("Trainable params: {0:,}".format(trainable_params))
        print("Non-trainable params: {0:,}".format(total_params - trainable_params))
        print("----------------------------------------------------------------")
        print("Input size (MB): %0.2f" % total_input_size)
        print("Forward/backward pass size (MB): %0.2f" % total_output_size)
        print("Params size (MB): %0.2f" % total_params_size)
        print("Estimated Total Size (MB): %0.2f" % total_size)
        print("----------------------------------------------------------------")
        # return summary

    def visualize_posterior_flow(self):
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle, FancyBboxPatch
        from collections import OrderedDict
        import nflows

        # Define colors for layer types
        layer_colors = {
            'Linear': 'lightblue',
            'Conv2d': 'lightgreen',
            'BatchNorm2d': 'lightyellow',
            'ReLU': 'orange',
            'MaxPool2d': 'lightcoral',
            'SELU': 'orange',
        }

        # Breadth-first search through modules
        from utility import DotDict
        def get_layers(module, name='', depth=0) -> List[DotDict]:
            layers: List[DotDict] = []
            if len(list(module.children())) == 0:
                layers.append(DotDict(name=name, module=module, depth=depth))
            else:
                layers.append(DotDict(name=name, module=module, depth=depth))
                for child_name, child in module.named_children():
                    full_name = f"{name}.{child_name}" if name else child_name
                    layers.extend(get_layers(child, full_name, depth + 1))
            return layers

        all_layers: List[DotDict] = get_layers(self._neural_net)

        print("\n--------------\n".join([str(x.name) for x in all_layers]))

        import pdb
        pdb.set_trace()

        _min_depth = 1
        _max_depth = 2

        fig, ax = plt.subplots(figsize=(20, 10))

        _last_x = -1
        _width = 0.2

        # Draw containers, only first of each type, with count if >1
        drawn_containers = set()
        for layer in all_layers:
            if _min_depth <= layer.depth <= _max_depth:
                pos = positions[first_name]
                depth = pos['depth']
                x_pos = pos['x']
                y = -0.5 - depth * 0.5  # stack deeper
                height = 2 - depth * 0.5  # smaller for deeper

                ax.add_patch(FancyBboxPatch((x_pos, y), pos['width'], height, boxstyle="round,pad=0.1", facecolor='lightgray', edgecolor='black', alpha=0.3))

                count = len(names)
                label = f"{typ} x{count}" if count > 1 else typ
                title_y = y + height + 0.05 + depth * 0.5

                ax.text(x_pos + pos['width'] / 2, title_y, label, ha='center', va='bottom', fontsize=10)

                drawn_containers.add(first_name)
                # If multiple, adjust width to span all, but for simplicity, keep as is

        # Draw leaves
        for name, pos in positions.items():
            if pos['is_leaf']:
                module = pos['module']
                layer_type = get_layer_type(module)
                color = layer_colors.get(layer_type, 'white')
                x_pos = pos['x']
                y = 0
                height = 1
                rect = Rectangle((x_pos, y), pos['width'], height, facecolor=color, edgecolor='black')
                ax.add_patch(rect)
                if layer_type != 'ReLU':
                    # Name above
                    ax.text(x_pos + pos['width'] / 2, y + height + 0.05, name.split('.')[-1], ha='center', va='bottom', fontsize=8)
                    # Input size below
                    for s_key, s_val in summary.items():
                        if s_val['module'] is module:
                            input_shape = s_val['input_shape']
                            ax.text(x_pos + pos['width'] / 2, y - 0.05, str(input_shape), ha='center', va='top', fontsize=6)
                            break

        # Arrows between consecutive leaves
        leaves = [name for name, pos in positions.items() if pos['is_leaf']]
        for i in range(len(leaves) - 1):
            current = leaves[i]
            next_l = leaves[i + 1]
            layer_type_next = get_layer_type(positions[next_l]['module'])
            if layer_type_next != 'ReLU':
                x1 = positions[current]['x'] + positions[current]['width']
                x2 = positions[next_l]['x']
                y_arrow = 0.5
                arrow_length = x2 - x1 - space
                if arrow_length > 0:
                    ax.arrow(x1 + space / 2, y_arrow, arrow_length, 0, head_width=0.05, head_length=0.1, fc='black', ec='black')

        # Legend
        legend_elements = [plt.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor='black', label=layer) for layer, color in layer_colors.items() if
                           layer in [get_layer_type(positions[name]['module']) for name, pos in positions.items() if pos['is_leaf']]]
        ax.legend(handles=legend_elements, loc='upper right')

        ax.set_xlim(-1, x + 1)
        ax.set_ylim(-2, 3.5)
        ax.axis('off')
        plt.title('Neural Network Structure')
        plt.show()


class NpeTVModule(NpeModule):
    def __init__(self,
                 density_estimator_model: str | Callable = "nsf",  # "nsf", "maf"
                 num_transforms: int = 3,
                 hidden_features: int = 64,
                 learning_rate: float = 5e-4,
                 embedding: Literal['unet', 'scalar'] = 'scalar',
                 embedding_latent: int = 10,
                 embedding_channel: int = 1,
                 embedding_n_layers: int = 4,
                 learning_rate_Adam: float = 0.001,
                 learning_rate_SGD: float = 0.1,
                 validation_size: int = 1,
                 gamma: float = 0.0,
                 f: int = 0,
                 discriminator: nn.Module = Discriminator1DLipschitzWasserstein,
                 show_train_summary=True,
                 resume_training=False,
                 clip_max_norm=None,
                 force_first_round_loss=True,
                 discard_prior_samples=True,
                 ):
        kwargs = {k: v for k, v in locals().items() if (k in inspect.getfullargspec(super(NpeTVModule, self).__init__)[0] and k not in ['self'])}

        self.ignore_parameter(["discriminator"])

        super().__init__(**kwargs)

        self.discriminator = discriminator
        self.automatic_optimization = False

    def setup(self, stage: str) -> None:
        super().setup(stage)
        self._discriminator = self.discriminator((self.hparams.x_shape + self.hparams.theta_shape))

    def training_step(self, batch, batch_idx):
        # training_step defines the train loop.
        # it is independent of forward
        self._posterior = None
        theta, x = batch

        theta, x = theta.squeeze(), x.squeeze()

        self.train_log_probs_sum = 0

        optimizer, optimizer_d = self.optimizers()

        # if self.hparams.gamma > 0:
        #     self._neural_net.eval()
        #     self._discriminator.train()
        #     for _ in range(self.hparams.f):
        #         optimizer_d.zero_grad()
        #
        #         train_losses = self._loss_discriminator(theta, x)
        #         train_loss = torch.mean(train_losses)
        #         train_loss.backward()
        #
        #         if self.hparams.clip_max_norm is not None:
        #             clip_grad_norm_(self._discriminator.parameters(), max_norm=self.hparams.clip_max_norm)
        #
        #         optimizer_d.step()

        # if hasattr(self._discriminator, 'renormalize'):
        #     self._discriminator.renormalize()
        # else:
        #     print('### no "renormalize()"')

        self._neural_net.train()
        self._discriminator.eval()

        optimizer.zero_grad()

        train_losses = self._loss(theta, x)
        train_loss = torch.mean(train_losses)
        self.train_log_probs_sum -= train_losses.sum().item()
        train_loss.backward()

        # if self.hparams.clip_max_norm is not None:
        #     clip_grad_norm_(self._neural_net.parameters(), max_norm=self.hparams.clip_max_norm)

        optimizer.step()

        train_log_prob_average = self.train_log_probs_sum / (len(theta))

        self.log("training_log_probs", train_log_prob_average, prog_bar=True)
        self.log("batch_size", tuple(theta.shape)[0], prog_bar=True)

    def configure_optimizers(self):
        optimizer = super().configure_optimizers()

        optimizer_d = torch.optim.Adam(
            list(self._discriminator.parameters()), lr=self.hparams.learning_rate_Adam
        )

        return optimizer, optimizer_d

    def _loss(self, theta: Tensor, x: Tensor) -> Tensor:

        # return - self.gamma * self._loss_discriminator(theta, x)

        log_prob = self._neural_net.log_prob(theta, x)

        if self.hparams.gamma > 0:
            # print(-(calibration_kernel(x) * log_prob).mean().item(), - (self.gamma * self._loss_discriminator(theta, x)).mean().item())
            return -log_prob - self.hparams.gamma * self._loss_discriminator(theta, x)
        else:
            return -log_prob

    def _loss_discriminator(self, theta: Tensor, x: Tensor) -> Tensor:

        theta_hat = self._neural_net.sample(1, context=x).squeeze(1)
        assert theta.shape == theta_hat.shape

        l1 = self._discriminator(torch.cat([theta, x], 1))
        l2 = self._discriminator(torch.cat([theta_hat, x], 1))

        return -torch.abs(l1.mean() - l2.mean())


class IterativeNpeModule(NpeModule):
    def __init__(self,
                 density_estimator_model: str | Callable = "nsf",  # "nsf", "maf"
                 num_transforms: int = 3,
                 hidden_features: int = 64,
                 learning_rate: float = 5e-4,
                 embedding: Literal['unet', 'scalar'] = 'scalar',
                 embedding_latent: int = 10,
                 embedding_channel: int = 1,
                 embedding_n_layers: int = 4,
                 iterative_update_size: int = 512,
                 ):
        kwargs = {k: v for k, v in locals().items() if (k in inspect.getfullargspec(super(IterativeNpeModule, self).__init__)[0] and k not in ['self'])}
        super().__init__(**kwargs)

    def setup(self, stage: str) -> None:
        super().setup(stage)
        import warnings
        if not issubclass(type(self.datamodule), IterativeSBIDataModuleInterface):
            warnings.warn("IterativeNpeModule works only with datamodules of the type IterativeSBIDataModuleInterface. Wrong datamodule detected!", UserWarning)
        if stage == 'fit' and not self.trainer.reload_dataloaders_every_n_epochs > 0:
            warnings.warn("Using IterativeNpeModule but never reloading dataLoaders will effectively never iterate! "
                          "Consider passing 'reload_dataloaders_every_n_epochs=1' to the Trainer.", UserWarning)
        if self.datamodule.dim_parameters != self._neural_net._distribution._shape:
            raise RuntimeError(f"Size mismatch between the datamodule and SNPE:"
                               f" model={self._neural_net._distribution._shape} != datamodule={self.datamodule.dim_parameters}")

    def on_train_epoch_end(self) -> None:
        if self.trainer.reload_dataloaders_every_n_epochs > 0 and (self.trainer.current_epoch + 1) % self.trainer.reload_dataloaders_every_n_epochs == 0:
            ## update dataset before it is reloaded
            posterior_samples = self(self.datamodule.get_x_star(), num_sample=self.hparams.iterative_update_size)
            self.datamodule.update_train_data(posterior_samples)
            self.plot_new_data(posterior_samples)

    def plot_new_data(self, new_samples: torch.Tensor) -> plt.Figure:
        import lampe.plots
        low = np.array([-10])
        high = np.array([-10])
        if self.datamodule is not None and self.datamodule.prior is not None and hasattr(self.datamodule.prior, 'low'):
            low = self.datamodule.prior.low.to('cpu').numpy()
            high = self.datamodule.prior.high.to('cpu').numpy()
        fig = lampe.plots.corner(
            new_samples.to('cpu').numpy(),
            domain=(low, high),
            smooth=2,
            labels=[r"$\theta_0$", r"$\theta_1$", r"$\theta_2$", r"$\theta_3$", r"$\theta_4$"],
            legend=r'new samples',
            figsize=(4.8, 4.8),
        )
        if hasattr(self.datamodule, 'reference_samples'):
            if len(self.datamodule.reference_samples) > 1:
                lampe.plots.corner(self.datamodule.reference_samples.to('cpu').numpy(), smooth=2, legend=r'target dist', figure=fig)
            else:
                lampe.plots.mark_point(figure=fig, point=self.datamodule.reference_samples.to('cpu').numpy()[0], legend="target dist")

        fig.suptitle(self.run_name)

        tensorboard = self.logger.experiment
        tensorboard.add_figure('iterative_new_data', figure=fig, global_step=self.current_epoch)

        return fig


class IterativePriorNpeModule(IterativeNpeModule):
    def __init__(self,
                 density_estimator_model: str | Callable = "nsf",  # "nsf", "maf"
                 num_transforms: int = 3,
                 hidden_features: int = 64,
                 learning_rate: float = 5e-4,
                 embedding: Literal['unet', 'scalar'] = 'scalar',
                 embedding_latent: int = 10,
                 embedding_channel: int = 1,
                 embedding_n_layers: int = 4,
                 iterative_update_size: int = 512,
                 ):
        kwargs = {k: v for k, v in locals().items() if (k in inspect.getfullargspec(super(IterativePriorNpeModule, self).__init__)[0] and k not in ['self'])}
        super().__init__(**kwargs)

    def on_train_epoch_end(self) -> None:
        if self.trainer.reload_dataloaders_every_n_epochs > 0 and (self.trainer.current_epoch + 1) % self.trainer.reload_dataloaders_every_n_epochs == 0:
            ## update dataset before it is reloaded
            posterior_samples = self.datamodule.prior.sample((self.hparams.iterative_update_size,))
            self.datamodule.update_train_data(posterior_samples)
            self.plot_new_data(posterior_samples)
