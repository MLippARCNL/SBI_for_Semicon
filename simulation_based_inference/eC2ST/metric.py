from typing import Optional, List
from torch import Tensor
import torch
from torchmetrics import Metric
from scipy.optimize import minimize


class EVariables(Metric):
    higher_is_better: Optional[bool] = False
    full_state_update: bool = False

    def __init__(self, lambda_m, **kwargs):
        super().__init__(**kwargs)
        self.add_state("e_val", default=[], dist_reduce_fx='cat')
        self.add_state("lambda_m", default=lambda_m, dist_reduce_fx='min')

    def update(self, preds: Tensor, target: Tensor) -> None:
        self.e_val.append(self.e_c2st(target, preds))

    def compute(self) -> Tensor:
        return torch.prod(torch.stack(self.e_val))

    def e_c2st(self, y, logits) -> Tensor:
        """
        from: https://github.com/tpandeva/e-c2st/blob/main/trainer/trainerC2ST.py#L98

        Evaluate the E-C2ST for given targets and logits.

        Args:
        - y (torch.Tensor): Ground truth labels.
        - logits (torch.Tensor): Model outputs before activation.

        Returns:
        - torch.Tensor: Evaluated E-value.
        """
        # H0: Empirical frequencies
        emp_freq_class0 = 1 - (y[y == 1]).sum() / y.shape[0]
        emp_freq_class1 = (y[y == 1]).sum() / y.shape[0]
        print(f"{emp_freq_class0} == {emp_freq_class1}")

        # H1: Probabilities under empirical model (using train data)
        f = torch.nn.Softmax(dim=1)
        prob = f(logits).detach()
        pred_prob_class0 = prob[:, 0]
        pred_prob_class1 = prob[:, 1]
        p = self.lambda_m
        ratio1 = pred_prob_class1.detach() / emp_freq_class1.detach()
        ratio0 = pred_prob_class0.detach() / emp_freq_class0.detach()
        log_eval = torch.sum(y * torch.log(p + (1 - p) * ratio1.detach()) + (1 - y) * torch.log(p + (1 - p) * ratio0.detach()))
        eval = torch.exp(log_eval.detach())

        def fun(p):
            import numpy as np
            log_eval_loss = -np.sum(y.detach().cpu().numpy() * np.log(p + (1 - p) * ratio1.detach().cpu().numpy()) + (
                    1 - y.detach().cpu().numpy()) * np.log(p + (1 - p) * ratio0.detach().cpu().numpy()))
            return log_eval_loss

        self.lambda_m = torch.tensor(minimize(fun, p.detach().cpu().numpy(), method="L-BFGS-B", bounds=[(0.01, 0.99)]).x[0])

        return eval

