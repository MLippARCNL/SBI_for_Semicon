exec(open(r"\\sun.amolf.nl\amitonova\group-folder\Users\Maximilian Lipp\Software\src\environment.py").read())
from functools import partial
from multiprocessing import freeze_support

import matplotlib.pyplot as plt
import numpy as np
import optuna
from optuna.visualization.matplotlib import (
    plot_intermediate_values,
    plot_optimization_history,
    plot_parallel_coordinate,
    plot_param_importances,
    plot_timeline
)
from test_NPE_CLI import main
from typing import *
from simulation_based_inference.module import NpeModule


def objective(trial: optuna.Trial, params: dict, epochs: int, name: str, config: str, args: Optional[List]) -> float:
    params = {
                 'optimizer.lr': trial.suggest_float("lr", 5e-5, 5e-4, log=True),
                 'num_transforms': trial.suggest_categorical('num_transforms', [3, 4, 5]),
                 'hidden_features': trial.suggest_categorical('hidden_features', [16, 32, 64]),
                 # 'embedding_latent': trial.suggest_categorical('embedding_latent', [2, 4, 8, 16]),
                 'embedding_latent': trial.suggest_int('embedding_latent', 64, 512),
                 'embedding_channel': trial.suggest_categorical('embedding_channel', [2]),  # only for UNET embedding
                 'embedding_n_layers': trial.suggest_categorical('embedding_n_layers', [3]),
                 'embedding': trial.suggest_categorical('embedding', ['mlp']),
             } | params
    seed = np.random.randint(1, 10000)
    # data_dir_idx = trial.suggest_categorical("training_file", [0, 1, 2, 3, 4, 5, 6, 7])
    data_dir_idx2 = trial.suggest_categorical("testing_file", [0, 1, 2, 3, 4, 5])

    data_dir_idx = 7

    if data_dir_idx == 0:
        data_dir = r'2025_03_17\dataset'
    elif data_dir_idx == 1:
        data_dir = r'2025_02_13\dataset_3'
    elif data_dir_idx == 2:
        data_dir = r'2025_02_13\dataset'
    elif data_dir_idx == 3:
        data_dir = r'2025_02_12\dataset_3'
    elif data_dir_idx == 4:
        data_dir = r'2025_02_12\dataset'
    elif data_dir_idx == 5:
        data_dir = r'2026_01_27\dataset'
    elif data_dir_idx == 6:
        data_dir = r'2026_01_29\dataset'
    elif data_dir_idx == 7:
        data_dir = r'2026_02_06\dataset'

    if data_dir_idx2 == 0:
        data_dir2 = r'setget_filter_WL562nm_P500_rot0\2026_01_25\dhm_dataset'
    elif data_dir_idx2 == 1:
        data_dir2 = r'setget_filter_WL562nm_P500_rot0\2026_01_25\dhm_dataset_2'
    elif data_dir_idx2 == 2:
        data_dir2 = r'setget_filter_WL562nm_P500_rot0\2026_01_25\dhm_dataset_3'
    elif data_dir_idx2 == 3:
        data_dir2 = r'setget_filter_WL562nm_P500_rot0\2026_01_25\dhm_dataset_4'
    elif data_dir_idx2 == 4:
        data_dir2 = r'setget_filter_WL562nm_P500_rot0\2026_01_25\dhm_dataset_5'
    elif data_dir_idx2 == 5:
        data_dir2 = r'setget_filter_WL562nm_P500_rot0\2026_01_25\dhm_dataset_6'
    elif data_dir_idx2 == 6:
        data_dir2 = r'setget_filter_WL562nm_P500_rot0\2026_01_25\dhm_dataset_7'

    args1 = [
                f'-c={config}',
                f'fit',
                f'--trainer.max_epochs={epochs}',
                f'--seed_everything={seed}',
                f'--trainer.enable_model_summary=False',
                f'--trainer.enable_progress_bar=False',
                f'--trainer.logger.name={name}',
                # f'--data.theta_mask=slice(1,21,None)',
                # f'--data.filter_fnc=__main__.my_filter',
                # f'--data.filter_prior=[-5.0,5.0]',
                f'--data.batch_size={trial.suggest_categorical("batch_size", [16, 32, 64])}',
                fr'--data.training_file=\\sun\amitonova\group-folder\Users\Maximilian Lipp\Data\{data_dir}_cropped.h5',
                fr'--data.validation_file=\\sun\amitonova\group-folder\Users\Maximilian Lipp\Data\{data_dir2}_cropped.h5',
                fr'--data.testing_file=\\sun\amitonova\group-folder\Users\Maximilian Lipp\Data\{data_dir2}_cropped.h5',
                fr'--data.prediction_file=\\sun\amitonova\group-folder\Users\Maximilian Lipp\Data\{data_dir2}_cropped.h5',
                fr'--data.config_file=\\sun\amitonova\group-folder\Users\Maximilian Lipp\Data\{data_dir.replace("dataset", "configuration")}.json',
            ] + (args or [])
    run = args1 + [f'--model.{param}={value}' for param, value in params.items()]
    return main(run)[0]['validation_log_probs']


if __name__ == "__main__":
    freeze_support()

    import logging

    logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)

    EPOCHS = 100
    TRIALS = 25
    NAME = "C10_experiment4"
    # CONFIG = "paper\case1_C16_defo.yaml"
    # CONFIG = "paper\case1_C16.yaml"
    # CONFIG = "paper\case2_C16.yaml"
    # CONFIG = "paper\case1_C16.yaml"
    # CONFIG = "paper\case2_C16.yaml"
    # CONFIG = "paper\case2_C10.yaml"
    CONFIG = "paper\case3_C10.yaml"
    # CONFIG = "paper\case3_C16_zernike.yaml"

    pruner = optuna.pruners.MedianPruner()
    sampler = optuna.samplers.TPESampler()

    ARGS = [
        # '--data.init_transforms+=torchvision.transforms.v2.Compose',
        # '--data.init_transforms.transforms+=transforms.RandomCrop',
        # '--data.init_transforms.transforms.size=256',
        # '--data.init_transforms.transforms.padding=10',
        # '--data.init_transforms.transforms.idx=1',
        # '--data.init_transforms.transforms+=transforms.MatrixNorm',
        # '--data.init_transforms.transforms.idx=1',
        # '--data.init_transforms+=torchvision.transforms.v2.Compose',
        # '--data.init_transforms.transforms+=transforms.MatrixNorm',
        # '--data.init_transforms.transforms.idx=0',
        # '--data.init_transforms+=torchvision.transforms.v2.Compose',
        # '--data.init_transforms.transforms+=transforms.RandomCrop',
        # '--data.init_transforms.transforms.size=256',
        # '--data.init_transforms.transforms.padding=10',
        # '--data.init_transforms.transforms.idx=1',
        # '--data.init_transforms.transforms+=transforms.MatrixNorm',
        # '--data.init_transforms.transforms.idx=1',
        # '--data.init_transforms+=torchvision.transforms.v2.Compose',
        # '--data.init_transforms.transforms+=transforms.RandomCrop',
        # '--data.init_transforms.transforms.size=256',
        # '--data.init_transforms.transforms.padding=10',
        # '--data.init_transforms.transforms.idx=1',
        # '--data.init_transforms.transforms+=transforms.MatrixNorm',
        # '--data.init_transforms.transforms.idx=1',
        '--data.load_to_memory=true',
        r'--trainer.logger.save_dir=Z:\group-folder\Users\Maximilian Lipp\Projects\NPE\lightning_logs\scan',
    ]
    PARAMS = {
        "scheduler": 'torch.optim.lr_scheduler.CosineAnnealingWarmRestarts',
        "scheduler.T_0": EPOCHS
    }

    for MODEL in ['NpeModule_mlp_experiment']:
        print(f"Hyperparameter Tuning for {MODEL}")

        study = optuna.create_study(study_name=f'{NAME}_{MODEL}', direction="maximize", sampler=sampler, pruner=pruner)

        optimizer = partial(
            objective,
            params=PARAMS,
            epochs=EPOCHS,
            name=f'{NAME}_{MODEL}',
            config=CONFIG,
            args=ARGS,
        )

        study.optimize(
            optimizer,
            n_trials=TRIALS,
            n_jobs=1,
            show_progress_bar=True,
            catch=[
                AssertionError,
                ValueError,
                TimeoutError,
            ],

        )

        print("Number of finished trials: {}".format(len(study.trials)))

        print("Best trial:")
        trial = study.best_trial

        print("  Value: {}".format(trial.value))

        print("  Params: ")
        for key, value in trial.params.items():
            print("    {}: {}".format(key, value))

        out = (f"Number of finished trials: {len(study.trials)}\n"
               f"Best trial: {study.best_trial.number}\n"
               f"Best metric: {study.best_trial.value}\n"
               f"Parameters:\n"
               "\n".join([f"{key}: {value}" for key, value in trial.params.items()]))

        from pathlib import Path

        output_path = Path(r"Z:\group-folder\Users\Maximilian Lipp\Projects\NPE\lightning_logs\scan") / f"{NAME}_{MODEL}"
        output_path.mkdir(exist_ok=True, parents=True)

        with open(output_path / "outputs.txt", "w") as f:
            f.write(out)

        plot_intermediate_values(study)
        plt.savefig(output_path / "intermediate_values.png")
        plot_optimization_history(study)
        plt.savefig(output_path / "plot_optimization_history.png")
        plot_param_importances(study)
        plt.savefig(output_path / "plot_param_importances.png")
        plot_parallel_coordinate(study)
        plt.savefig(output_path / "plot_parallel_coordinate.png")
        plot_timeline(study)
        plt.savefig(output_path / "plot_parallel_timeline.png")
