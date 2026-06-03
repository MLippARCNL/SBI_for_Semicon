from pathlib import Path
from typing import List

import lightning as L
import torch
from h5py import File as H5File
from torch.utils.data import TensorDataset, DataLoader


class CategorialDataModule(L.LightningDataModule):

    def __init__(self,
                 training_file: List[Path],
                 training_file2: List[Path],
                 validation_file: List[Path] = None,
                 validation_file2: List[Path] = None,
                 testing_file: List[Path] = None,
                 testing_file2: List[Path] = None,
                 prediction_file: List[Path] = None,
                 prediction_file2: List[Path] = None,
                 batch_size=512,
                 dtype=torch.float32,
                 **kwargs):
        super().__init__(**kwargs)

        self._training_dataloader = None
        self._validation_dataloader = None
        self._testing_dataloader = None
        self._prediction_dataloader = None

        self._training_file = training_file
        self._validation_file = validation_file or training_file
        self._testing_file = testing_file or self._validation_file
        self._prediction_file = prediction_file or self._testing_file

        self._training_file2 = training_file2
        self._validation_file2 = validation_file2 or training_file2
        self._testing_file2 = testing_file2 or self._validation_file2
        self._prediction_file2 = prediction_file2 or self._testing_file2

        self.save_hyperparameters()

    def setup(self, stage: str):
        _theta = []
        _x = []
        if stage == 'fit' and self._training_dataloader is None:
            for _file_path in self._training_file:
                with H5File(_file_path, 'r') as file:
                    _x.append(torch.from_numpy(file['0/x'][()]))
                    _theta.append(torch.zeros(file['0/x'].shape[0]))
            for _file_path in self._training_file2:
                with H5File(_file_path, 'r') as file:
                    _x.append(torch.from_numpy(file['0/x'][()]))
                    _theta.append(torch.ones(file['0/x'].shape[0]))
            self._training_dataloader = TensorDataset(torch.cat(_theta).to(dtype=self.hparams.dtype), torch.cat(_x).to(dtype=self.hparams.dtype))
        elif stage == 'validate' and self._validation_dataloader is None:
            for _file_path in self._validation_file:
                with H5File(_file_path, 'r') as file:
                    _x.append(torch.from_numpy(file['0/x'][()]))
                    _theta.append(torch.zeros(file['0/x'].shape[0]))
            for _file_path in self._validation_file2:
                with H5File(_file_path, 'r') as file:
                    _x.append(torch.from_numpy(file['0/x'][()]))
                    _theta.append(torch.ones(file['0/x'].shape[0]))
            _min_size = min(map(len, _x))
            _theta = [_t[:_min_size] for _t in _theta]
            _x = [_t[:_min_size] for _t in _x]
            self._validation_dataloader = TensorDataset(torch.cat(_theta).to(dtype=self.hparams.dtype), torch.cat(_x).to(dtype=self.hparams.dtype))
        elif stage == 'test' and self._testing_dataloader is None:
            for _file_path in self._testing_file:
                with H5File(_file_path, 'r') as file:
                    _x.append(torch.from_numpy(file['0/x'][()]))
                    _theta.append(torch.zeros(file['0/x'].shape[0]))
            for _file_path in self._testing_file2:
                with H5File(_file_path, 'r') as file:
                    _x.append(torch.from_numpy(file['0/x'][()]))
                    _theta.append(torch.ones(file['0/x'].shape[0]))
            _min_size = min(map(len, _x))
            _theta = [_t[:_min_size] for _t in _theta]
            _x = [_t[:_min_size] for _t in _x]
            self._testing_dataloader = TensorDataset(torch.cat(_theta).to(dtype=self.hparams.dtype), torch.cat(_x).to(dtype=self.hparams.dtype))
        elif stage == 'predict' and self._prediction_dataloader is None:
            for _file_path in self._prediction_file:
                with H5File(_file_path, 'r') as file:
                    _x.append(torch.from_numpy(file['0/x'][()]))
            for _file_path in self._prediction_file2:
                with H5File(_file_path, 'r') as file:
                    _x.append(torch.from_numpy(file['0/x'][()]))
            self._prediction_dataloader = TensorDataset(torch.cat(_x).to(dtype=self.hparams.dtype))
        else:
            raise RuntimeError(f"{stage} is not supported")

    def train_dataloader(self):
        return DataLoader(self._training_dataloader, batch_size=self.hparams.batch_size, shuffle=True)

    def val_dataloader(self):
        return DataLoader(self._validation_dataloader, batch_size=self.hparams.batch_size, shuffle=True)

    def test_dataloader(self):
        return DataLoader(self._testing_dataloader, batch_size=self.hparams.batch_size, shuffle=True)

    def predict_dataloader(self):
        return DataLoader(self._prediction_dataloader, batch_size=self.hparams.batch_size, shuffle=True)
