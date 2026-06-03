import inspect
from functools import partial
from typing import List

import lightning as L
import torch
import torch.optim as optim
from lightning.pytorch.cli import OptimizerCallable, LRSchedulerCallable
from torch import Tensor
from torch import nn

from .metric import EVariables


class E_C2STModule(L.LightningModule):
    def __init__(self,
                 input_size: torch.Size,
                 hidden_layer_size: List[int],
                 layer_norm: bool = True,
                 drop_out: bool = True,
                 drop_out_p: float = 0.3,
                 bias: bool = False,
                 optimizer: OptimizerCallable = optim.Adam,
                 scheduler: LRSchedulerCallable = None,
                 lambda_m: float = 0.5,
                 dtype=torch.float32,
                 ):
        """
            This class is used to compare the simulated datasets with experimental datasets to find the best match based on C2ST.
        :param input_size:
        :param hidden_layer_size:
        :param layer_norm:
        :param drop_out:
        :param drop_out_p:
        :param bias:
        :param optimizer:
        :param scheduler:
        :param lambda_m:
        :param dtype:
        """
        super().__init__()

        self.save_hyperparameters = partial(self.save_hyperparameters, frame=inspect.currentframe(), logger=True)

        self.ignore_parameter(['_class_path'])

        self.save_hyperparameters(ignore=self._ignore_parameter)

        self.model = None
        self.optimizer = optimizer
        self.scheduler = scheduler

        self.e_var = EVariables(lambda_m=torch.tensor(lambda_m))

    def setup(self, stage: str) -> None:
        super().setup(stage)

        layers: List[torch.nn.Module] = [nn.Flatten()]
        in_features = self.hparams.input_size.numel()

        # Add hidden layers with optional batch normalization and drop out
        for out_features in self.hparams.hidden_layer_size:
            layers.append(nn.Linear(in_features, out_features, bias=self.hparams.bias, dtype=self.hparams.dtype))
            if self.hparams.layer_norm:
                layers.append(nn.LayerNorm(out_features, dtype=self.hparams.dtype))
            layers.append(nn.ReLU())
            if self.hparams.drop_out:
                layers.append(nn.Dropout(self.hparams.drop_out_p))
            in_features = out_features

        # Add the output layer
        layers.append(nn.Linear(in_features, 2, bias=self.hparams.bias, dtype=self.hparams.dtype))

        self.model = nn.Sequential(*layers)

    def training_step(self, batch, batch_idx):
        # training_step defines the train loop.
        # it is independent of forward
        theta, x = batch
        theta, x = theta.squeeze(), x.squeeze()

        predict = self.model(x)
        loss = self._loss(theta, predict)

        self.log("loss", loss.item() / len(theta), prog_bar=True)

        return loss

    def test_step(self, batch, batch_idx, dataloader_idx=None):
        theta, x = batch
        predict = self.model(x)
        self.e_var.update(predict, theta)
        self.log("e_val", self.e_var, on_epoch=True, on_step=False, prog_bar=True)

    def configure_optimizers(self):
        optimizer = self.optimizer(list(self.model.parameters()))

        if self.scheduler is None:
            return optimizer

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": self.scheduler(optimizer),
                "monitor": "metric_to_track",
                "frequency": "indicates how often the metric is updated",
                # If "monitor" references validation metrics, then "frequency" should be set to a
                # multiple of "trainer.check_val_every_n_epoch".
            },
        }

    def _loss(self, theta: Tensor, theta_hat: Tensor) -> Tensor:
        assert len(theta.shape) == 1, f"{theta.shape=:} | {theta_hat.shape=:}"
        assert len(theta_hat.shape) == 2, f"{theta.shape=:} | {theta_hat.shape=:}"
        assert theta.shape[0] == theta_hat.shape[0], f"{theta.shape=:} | {theta_hat.shape=:}"
        assert theta_hat.shape[1] == 2, f"{theta.shape=:} | {theta_hat.shape=:}"
        return torch.nn.CrossEntropyLoss(reduction='sum')(theta_hat, theta.long())

    def ignore_parameter(self, value):
        if not hasattr(self, '_ignore_parameter'):
            self._ignore_parameter = []
        self._ignore_parameter += value


if __name__ == '__main__':
    exec(open(r"\\sun.amolf.nl\amitonova\group-folder\Users\Maximilian Lipp\Software\src\environment.py").read())
    from datamodule import CategorialDataModule
    from lightning.pytorch import loggers as pl_loggers
    from pathlib import Path

    cwd: Path = Path(r'Z:\group-folder\Users\Maximilian Lipp\Projects\NPE\lightning_logs')
    _p: Path = Path(r'\\sun\amitonova\group-folder\Users\Maximilian Lipp\Data')

    training_paths = [r'2025_03_17\dataset_cropped.h5',
                      r'2025_02_13\dataset_3_cropped.h5',
                      r'2025_02_13\dataset_cropped.h5',
                      r'2025_02_12\dataset_3_cropped.h5',
                      r'2025_02_12\dataset_cropped.h5',
                      r'2026_01_27\dataset_cropped.h5',
                      r'2026_01_29\dataset_cropped.h5',
                      ]

    training_paths2 = [r'setget_filter_WL562nm_P500_rot0\2026_01_25\dhm_dataset_cropped.h5',
                       r'setget_filter_WL562nm_P500_rot0\2026_01_25\dhm_dataset_2_cropped.h5',
                       r'setget_filter_WL562nm_P500_rot0\2026_01_25\dhm_dataset_3_cropped.h5',
                       r'setget_filter_WL562nm_P500_rot0\2026_01_25\dhm_dataset_4_cropped.h5',
                       r'setget_filter_WL562nm_P500_rot0\2026_01_25\dhm_dataset_5_cropped.h5',
                       r'setget_filter_WL562nm_P500_rot0\2026_01_25\dhm_dataset_6_cropped.h5',
                       r'setget_filter_WL562nm_P500_rot0\2026_01_25\dhm_dataset_7_cropped.h5',
                       ]

    model = E_C2STModule(
        input_size=torch.Size([2, 256, 256]),
        hidden_layer_size=[30, 30],
    )

    dataModule = CategorialDataModule(
        training_file=[_p / _t1 for _t1 in training_paths],  # if not testing files are given, it uses the training files
        training_file2=[_p / _t2 for _t2 in training_paths2],  # if not testing files are given, it uses the training files
    )
    checkpoint_callback = L.pytorch.callbacks.ModelCheckpoint(save_top_k=1, save_last=True, monitor='loss', filename='best-{epoch}-{step}', mode='min')
    checkpoint_callback.CHECKPOINT_NAME_LAST = 'last-{epoch}-{step}'

    trainer = L.Trainer(
        max_epochs=100,
        callbacks=[checkpoint_callback, L.pytorch.callbacks.LearningRateMonitor(logging_interval='step')],
        limit_test_batches=5,
        accelerator='gpu',
        log_every_n_steps=1,
        logger=pl_loggers.TensorBoardLogger(cwd / 'eC2ST', version=f"model"),
    )

    trainer.fit(
        model=model,
        datamodule=dataModule
    )

    for _i1, _t1 in enumerate(training_paths):
        for _i2, _t2 in enumerate(training_paths2):
            for _i3 in range(1):
                trainer = L.Trainer(
                    accelerator='gpu',
                    logger=pl_loggers.TensorBoardLogger(cwd / 'eC2ST', version=f"({_i1}, {_i2}, {_i3})"),
                )

                dataModule = CategorialDataModule(
                    batch_size=1024,
                    training_file=[_p / _t1],  # if not testing files are given, it uses the training files
                    training_file2=[_p / _t2],  # if not testing files are given, it uses the training files
                )

                trainer.test(
                    model=model,
                    datamodule=dataModule,
                    ckpt_path=checkpoint_callback.best_model_path,
                    # ckpt_path=r"Z:\group-folder\Users\Maximilian Lipp\Projects\NPE\lightning_logs\eC2ST\lightning_logs\model\checkpoints\last-epoch=99-step=1800.ckpt",
                )
