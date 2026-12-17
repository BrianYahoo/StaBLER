"""Block elimination for the neural Lyapunov and vascular cross-covariances.

Axes are [batch, target, source]. The neural drift is [L, -B; C, -D]
with diagonal B, C and D. Only the Schur complement of the inhibitory block
needs dense factorization. The implicit adjoint below still differentiates
the whole drift, independently of how its inverse was computed.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.linalg as sla
import torch
from torch import Tensor


@lru_cache(maxsize=1)
def hemodynamics():
    """Linear Balloon drift, BOLD derivative, and scalar filter pole/residue pairs."""
    rho, tau, alpha = 0.34, 0.98, 0.32
    beta = 1 + (1 - rho) * np.log1p(-rho) / rho
    h = np.array(
        [
            [-0.65, -0.41, 0, 0],
            [1, 0, 0, 0],
            [0, 1 / tau, -1 / (tau * alpha), 0],
            [0, beta / tau, (alpha - 1) / (alpha * tau), -1 / tau],
        ]
    )
    r = 0.02 * np.array([0, 0, 0.527 - 0.53, -(3.72 + 0.527)])
    b = np.eye(4)[0]
    gram = sla.solve_continuous_lyapunov(h.T, -np.outer(r, r))
    lam, v = sla.eig(h)
    w = -(b @ gram @ v) * sla.solve(v, b)
    return h, r, tuple(zip(lam, w))


def components(a: Tensor):
    n = a.size(-1) // 2
    diagonal = lambda block: block.diagonal(dim1=1, dim2=2)
    return (
        a[:, :n, :n],
        -diagonal(a[:, :n, n:]),
        diagonal(a[:, n:, :n]),
        -diagonal(a[:, n:, n:]),
    )


def inverse(a: Tensor, eye: Tensor, shift: float):
    """Return the full (shift I - A)^-1 via one real N by N solve."""
    l, b, c, d = components(a)
    t = (shift + d).reciprocal()
    s = torch.diag_embed(shift + b * c * t) - l
    x, info = torch.linalg.solve_ex(s, eye.expand_as(s), check_errors=False)
    y = x * (-b * t)[:, None, :]
    top = torch.cat((x, y), -1)
    bottom = torch.cat(
        ((c * t)[:, :, None] * x, torch.diag_embed(t) + (c * t)[:, :, None] * y), -1
    )
    return torch.cat((top, bottom), -2), info


def double(a: Tensor, rhs: Tensor, inv, powers, shift: float):
    """Evaluate the geometric series by doubling. Use the original equation to check it."""
    x = (2 * shift * inv) @ rhs @ inv.mT
    for f in powers:
        x = x + f @ x @ f.mT
    x = (x + x.mT) * 0.5
    v = a @ x
    norm = lambda r: torch.linalg.vector_norm(r, dim=(1, 2))
    relative = norm(v + v.mT + rhs) / (2 * norm(v) + norm(rhs)).clamp_min(1.0e-300)
    return x, relative


class _Stationary(torch.autograd.Function):
    """Implicit differentiation avoids traversing a time series or solver iterations."""

    @staticmethod
    def forward(ctx, a, sigma, readout):
        shift = readout.shift
        inv, info = inverse(a, readout.eye, shift)
        p = 2 * shift * inv - readout.neural_eye
        powers = []
        for _ in range(readout.levels):
            powers.append(p)
            p = p @ p
        cov, residual = double(a, torch.diag_embed(sigma.square()), inv, powers, shift)
        readout.forward_error = residual
        readout.tail = p.abs().amax((1, 2))
        readout.info = info
        ctx.save_for_backward(a, sigma, cov, inv, *powers)
        ctx.readout = readout
        return cov

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dcov):
        a, sigma, cov, inv, *powers = ctx.saved_tensors
        seed = (dcov + dcov.mT) * 0.5
        adj, residual = double(
            a.mT, seed, inv.mT, [p.mT for p in powers], ctx.readout.shift
        )
        ctx.readout.backward_error = residual
        return 2 * (adj @ cov), 2 * sigma * adj.diagonal(dim1=-2, dim2=-1), None


class EIReadout:
    """Common vascular response. Each call uses a single neural covariance and adjoint.

    The caller keeps this object local to one objective. Check the recorded
    residuals after differentiation. Increasing levels affects convergence of
    the linear solver only, never admission of proposed parameter values.
    """

    shift = 4.0

    def __init__(self, n, device, levels=16):
        self.n, self.levels = n, levels
        self.eye = torch.eye(n, dtype=torch.float64, device=device)
        self.neural_eye = torch.eye(2 * n, dtype=torch.float64, device=device)
        self.modes = tuple((z, w) for z, w in hemodynamics()[2] if z.imag >= -1.0e-12)

    def __call__(self, a: Tensor, sigma: Tensor):
        n = self.n
        cov = _Stationary.apply(a, sigma, self)
        l, b, c, d = components(a)
        left = cov[:, :n, :n]
        right = cov[:, n:, :n]
        ok = (self.info == 0) & (self.tail < 1.0e-12) & (self.forward_error < 2.0e-10)
        half = 0.0
        for pole, w in self.modes:
            real = abs(pole.imag) < 1.0e-12
            z = pole.real if real else pole
            scale = b / (d - z)
            s = l + torch.diag_embed(z - scale * c)
            x, info = torch.linalg.solve_ex(
                s, left - scale[:, :, None] * right, check_errors=False
            )
            half = half + (w.real * x if real else 2 * (w * x).real)
            ok = ok & (info == 0)
        bold = half + half.mT
        variance = bold.diagonal(dim1=-2, dim2=-1)
        r = variance.rsqrt()
        fc = r[:, :, None] * bold * r[:, None, :]
        return fc, ok & (variance > 0).all(-1) & torch.isfinite(fc).all((1, 2))
