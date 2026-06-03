exec(open(r"\\sun.amolf.nl\amitonova\group-folder\Users\Maximilian Lipp\Software\src\environment.py").read())

from cli import MyLightningCLI
import warnings
from wrapt_timeout_decorator import *
# from simulation_based_inference.datamodule import SBIDataModuleStatic, SBIDataModuleIterative
# from datamodule import H5DataModuleStatic, H5DataModuleStaticIterative, IterativeSBIDataModuleInterface, DHMexpModuleStatic
# from gp.module import IterativeGprNpeModule, IterativeMtvNpeModule
from simulation_based_inference.module import IterativeNpeModule, NpeModule
# import lightning as L
# from lightning.pytorch.callbacks import ModelCheckpoint
# from lightning.pytorch.loggers import TensorBoardLogger
# from ynet.module import AEModule

from jsonargparse.typing import register_type


@timeout(60 * 60 * 1.5, use_signals=False)
def main(args=None):
    cli = MyLightningCLI(
        save_config_kwargs={"overwrite": True},
        args=args,
    )
    from callback import PredictPlotCallback
    if any(map(lambda x: issubclass(type(x), PredictPlotCallback),cli.trainer.callbacks)):
        cli.trainer.predict(model=cli.model, datamodule=cli.datamodule)
    return cli.trainer.validate(model=cli.model, datamodule=cli.datamodule)


if __name__ == '__main__':
    # freeze_support - required when using mutliple works with datasets
    cli = MyLightningCLI(save_config_kwargs={"overwrite": True})

    from callback import PredictPlotCallback
    if any(map(lambda x: issubclass(type(x), PredictPlotCallback),cli.trainer.callbacks)):
        cli.trainer.predict(model=cli.model, datamodule=cli.datamodule)

    from utility import print_warn
    import sys

    for f in warning_log:
        print_warn(warnings._formatwarnmsg(warnings.WarningMessage(f.message, f.category, f.filename, f.lineno, f.file, f.line)), file=sys.stderr)
