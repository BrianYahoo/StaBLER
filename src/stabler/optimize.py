"""Stationary FC fitting using deterministic gradients and a single decay floor."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, log, pi
from typing import Callable, Optional

import torch
from torch import Tensor

from .circuit import Circuit, PhysicalPoint, Schedule
from .lyapunov import EIReadout


class EdgeTarget:
    def __init__(self, target: Tensor, valid: Optional[Tensor] = None):
        self.i, self.j = torch.triu_indices(
            target.shape[-1], target.shape[-1], 1, device=target.device
        )
        y = target[:, self.i, self.j]
        if valid is not None:
            mask = valid[:, self.i] & valid[:, self.j]
            if not bool((mask.sum(1) >= 3).all()):
                raise ValueError("Insufficient observed connectivity")
            self.w = mask.to(y.dtype) / mask.sum(1, keepdim=True)
            y = torch.where(mask, y, torch.zeros_like(y))
        else:
            self.w = 1.0 / y.shape[1]
        self.mean = self.avg(y)
        self.centered = y - self.mean[:, None]
        self.sd = self.avg(self.centered.square()).sqrt()
        if not bool(((self.sd > 0) & torch.isfinite(self.sd)).all()):
            raise ValueError("A finite nonconstant target is required")

    def avg(self, y):
        return (y * self.w).sum(-1)


COLUMNS = (
    "loss",
    "r",
    "mean",
    "sd",
    "mse",
    "decay",
    "b_min",
    "profile_slack",
    "cross_slack",
    "input_min",
    "inhibition_min",
    "inhibition_slack",
    "gain_min",
    "forward_residual",
    "adjoint_residual",
    "tail",
    "valid",
)


def objective(target: EdgeTarget, fc: Tensor):
    """Pattern, mean and relative spread of the same observed, non-self edges.

    Both scales are estimated from FC. A constant predicted matrix has no
    Pearson coefficient and is reported as a failed calculation.
    """
    x = fc[:, target.i, target.j]
    mu = target.avg(x)
    z = x - mu[:, None]
    sd = target.avg(z.square()).sqrt()
    corr = target.avg(z * target.centered) / (sd * target.sd)
    bias = (mu - target.mean).square()
    mse = target.avg((z - target.centered).square()) + bias
    loss = 1 - corr + bias + ((sd - target.sd) / (sd + target.sd)).square()
    return loss, corr, mu, sd, mse


@dataclass
class Fit:
    point: PhysicalPoint
    fc: Tensor
    epoch: Tensor
    score: Tensor
    trace: Tensor
    coordinates: dict[str, Tensor]


class Engine:
    """Reusable fixed-shape computation with distinct optimizer state per target.

    A preparation pass uses an independent initialization, then discards all
    optimizer state. On CUDA the graph captures one update and its diagnostics.
    run() always starts from the requested seed. Shapes and the observation
    mask are immutable, and a given engine must be used sequentially.
    """

    def __init__(
        self,
        sc: Tensor,
        target: Tensor,
        h: int,
        plan: Schedule,
        *,
        valid: Tensor | None = None,
        capture: bool = True,
        seed: int = 0,
    ):
        if target.ndim == 2:
            target = target[None]
        if valid is not None and valid.ndim == 1:
            valid = valid[None]
        if (
            target.ndim != 3
            or target.shape[-2:] != sc.shape
            or target.device != sc.device
        ):
            raise ValueError("Check dimensions and device of the target and scaffold")
        if target.dtype != sc.dtype or not torch.allclose(
            target, target.mT, equal_nan=True
        ):
            raise ValueError("Expected symmetric double-precision FC")
        if valid is not None and (
            valid.shape != target.shape[:-1] or valid.dtype != torch.bool
        ):
            raise ValueError("Expected a Boolean parcel mask for each target")
        self.model = Circuit(sc, h, plan)
        self.target = EdgeTarget(target, valid)
        self.plan, self.batch = plan, len(target)
        self.readout = EIReadout(len(sc), sc.device)
        self.q = self.model.initialize(seed, self.batch)
        self.rates = plan.learning_rates(len(sc))
        for value in self.q.values():
            value.requires_grad_()
        self.first, self.second, self.best = [
            dict((k, torch.zeros_like(v)) for k, v in self.q.items()) for _ in range(3)
        ]
        self.epoch = torch.zeros(self.batch, dtype=torch.int64, device=sc.device)
        self.score = sc.new_full((self.batch,), float("inf"))
        self.index = torch.zeros(1, dtype=torch.int64, device=sc.device)
        self.coefficients = sc.new_tensor(
            [
                (
                    cos(pi * j / (2 * plan.epochs)) ** 2
                    * (1 - 0.999 ** (j + 1)) ** 0.5
                    / (1 - 0.9 ** (j + 1)),
                    1.0e-10 * (1 - 0.999 ** (j + 1)) ** 0.5,
                )
                for j in range(plan.epochs)
            ]
        )
        self.graph = None
        # The batched CUDA linear solver may synchronize on the host. Keep
        # that path eager, with identical expressions and selection logic.
        if capture and sc.is_cuda and self.batch == 1:
            self._capture()

    def _capture(self):
        stream = torch.cuda.Stream(device=self.model.sc.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._evaluate(update=True)
            self.index.zero_()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.row = self._evaluate(update=True)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = graph

    @torch.no_grad()
    def _reset(self, seed):
        for k, value in self.model.initialize(seed, self.batch).items():
            self.q[k].copy_(value)
            self.first[k].zero_()
            self.second[k].zero_()
            self.best[k].copy_(value)
        self.index.zero_()
        self.epoch.zero_()
        self.score.fill_(float("inf"))

    def _evaluate(self, *, update):
        with torch.set_grad_enabled(update):
            point = self.model.point(self.q)
            fc, ok = self.readout(point.drift, point.state.sigma)
            result = objective(self.target, fc)
            cost = result[0]
            if update:
                grads = torch.autograd.grad(cost.sum(), tuple(self.q.values()))
        with torch.no_grad():
            mask = cost < self.score
            self.epoch.copy_(torch.where(mask, self.index, self.epoch))
            self.score.copy_(torch.minimum(self.score, cost))
            for k, x in self.q.items():
                choose = mask.view(-1, *([1] * (x.ndim - 1)))
                self.best[k].copy_(torch.where(choose, x, self.best[k]))
            residual = self.readout.backward_error if update else torch.zeros_like(cost)
            checks = torch.stack(
                (self.readout.forward_error, residual, self.readout.tail, ok), -1
            )
            row = torch.cat(
                (torch.stack((*result, point.rho), -1), point.signs, checks), -1
            )
            if update:
                factor, eps = self.coefficients.index_select(0, self.index)[0].unbind()
                for (k, x), grad in zip(self.q.items(), grads):
                    m = self.first[k].lerp_(grad, 0.1)
                    v = self.second[k].mul_(0.999).addcmul_(grad, grad, value=0.001)
                    x.sub_((self.rates[k] * factor) * m / (v.sqrt() + eps))
                self.q["decay"].clamp_min_(log(self.plan.floor))
                self.index.add_(1)
            return row

    def run(
        self,
        seed: int,
        *,
        observe: Callable | None = None,
        snapshot: Callable | None = None,
    ) -> Fit:
        """Minimize the training criterion across the initial state and all updates.

        snapshot receives pre-update coordinates before evaluation. observe
        receives the just-evaluated row and best coordinates. Both are read-only
        views and must be copied by callers that retain them.
        """
        self._reset(seed)
        history = []
        for j in range(self.plan.epochs + 1):
            with torch.no_grad():
                if snapshot is not None:
                    snapshot(j, self.q)
            update = j < self.plan.epochs
            if self.graph is not None and update:
                self.graph.replay()
                row = self.row.clone()
            else:
                row = self._evaluate(update=update)
            history.append(row)
            if observe is not None:
                with torch.no_grad():
                    observe(j, row, self.best)
        with torch.no_grad():
            trace = torch.stack(history, dim=1)
            if not bool(
                torch.isfinite(trace).all()
                & (trace[..., -1] == 1).all()
                & (trace[..., -3] < 2.0e-10).all()
            ):
                raise ArithmeticError(
                    "Nonfinite model or failed linear solve. No step has been discarded."
                )
            if not torch.equal(trace[..., 0].argmin(1), self.epoch):
                raise ArithmeticError("Inconsistent selection")
            best = {k: v.clone() for k, v in self.best.items()}
            point = self.model.point(best)
            fc, ok = self.readout(point.drift, point.state.sigma)
            if not bool(ok.all()):
                raise ArithmeticError("Restoring the training minimum failed")
            return Fit(point, fc, self.epoch.clone(), self.score.clone(), trace, best)
