"""A positive mode describes the background currents at a prescribed equilibrium.

The mode's arbitrary scale is removed by centering log amplitudes. No trial
series, validation score or graph-size-specific cutoff enters this module.
All rates are per second. All matrices have receiving regions on rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import log

import torch
from torch import Tensor

from .dynamics import (
    EXC,
    GAMMA,
    INH,
    INHIBITORY_I,
    NMDA,
    S0,
    State,
    excitatory_current,
    inhibitory_root,
    rate,
)


@dataclass(frozen=True)
class Schedule:
    """Adam rates and initial coordinates for a single fit."""

    infer: bool
    jitter: float = 0.0
    initial: dict | None = None
    perturb: dict | None = None
    floor: float = 1.0e-2
    epochs: int = 200
    balance: bool = True
    local_lr: float = 1.0e-2
    noise_lr: float = 1.0e-1
    edge_lr: float = 1.0e-1
    gain: float = 0.5
    rho: float = 0.3
    degree_power: float = 0.5

    def __post_init__(self):
        if self.epochs < 1 or not 0 < self.floor <= self.rho:
            raise ValueError(
                "Use positive update count and a decay floor at or below initialization."
            )
        if min(self.noise_lr, self.edge_lr, self.local_lr, self.gain) <= 0:
            raise ValueError("Rates and initial coupling must be positive.")

    def learning_rates(self, n: int):
        rates = dict.fromkeys(("gain", "wee", "wei", "profile", "decay"), self.local_lr)
        rates["log_sigma"] = self.noise_lr
        if self.infer:
            rates["log_weight"] = self.edge_lr
        return rates


@dataclass
class PhysicalPoint:
    state: State
    parameters: dict[str, Tensor]
    u: Tensor
    rho: Tensor
    signs: Tensor
    drift: Tensor


class Circuit:
    """N-1 log ratios and one relaxation rate replace the N background currents."""

    def __init__(self, sc: Tensor, h: int, plan: Schedule):
        n = len(sc)
        if sc.dtype != torch.float64 or sc.shape != (n, n) or h not in (1, 2) or n % h:
            raise ValueError(
                "Expected a double-precision square scaffold and one or two hemispheres."
            )
        self.sc, self.n, self.h, self.plan = sc, n, h, plan
        self.mass = sc.sum(-1)
        if not bool(
            ((self.mass > 0) & (sc.diag() == 0)).all()
            & (sc >= 0).all()
            & torch.isfinite(sc).all()
        ):
            raise ValueError(
                "Expected a nonnegative scaffold with positive off-diagonal incoming mass."
            )
        self.mu = sc.new_tensor(excitatory_current())
        self.k = GAMMA * (1 - S0) * rate(self.mu, EXC, 1)
        self.leak = 10 + GAMMA * rate(self.mu, EXC)

    def initialize(self, seed: int, batch: int = 1):
        n, h, plan = self.n, self.h, self.plan
        generator = torch.Generator(device=self.sc.device).manual_seed(875000 + seed)
        gain = plan.gain
        noise = plan.degree_power * self.mass.log()
        zeros = self.sc.new_zeros
        q = dict(
            gain=zeros((batch, h)) + log(gain),
            wee=zeros((batch, n)),
            wei=zeros((batch, n)),
            profile=zeros((batch, n)),
            decay=zeros((batch, 1)) + log(plan.rho),
            log_sigma=noise.reshape(1, h, 1, n // h).repeat(batch, 1, 2, 1),
        )
        if plan.infer:
            q["log_weight"] = zeros((batch, n, n))
        # User parameters are positive multipliers or physical values, never log values.
        initial, perturb = plan.initial or {}, plan.perturb or {}
        for key in set(initial) | set(perturb):
            if key not in q:
                raise ValueError(f"Unknown or inactive coordinate: {key}")
        for name, value in q.items():
            if name in initial:
                v = torch.as_tensor(
                    initial[name], dtype=value.dtype, device=value.device
                )
                if not bool((torch.isfinite(v) & (v > 0)).all()):
                    raise ValueError(f"{name} must be positive and finite")
                value.copy_(v.log())
            std = float(perturb.get(name, plan.jitter))
            if not 0 <= std < 1:
                raise ValueError("Relative standard deviations must be in [0, 1)")
            if std:
                change = std * torch.randn(
                    value.shape,
                    generator=generator,
                    device=value.device,
                    dtype=value.dtype,
                )
                if bool((change <= -1).any()):
                    raise ValueError(
                        "Nonpositive initialization draw. Reduce jitter or change seed."
                    )
                value.add_(torch.log1p(change))
        q["decay"].clamp_min_(log(plan.floor))
        return q

    def weights(self, q):
        """Structural zeros stay zero. The row option preserves total afferent mass."""
        h, n = self.h, self.n
        if self.plan.infer:
            logw = q["log_weight"]
            if self.plan.balance:
                ratio = (self.sc * logw.exp()).sum(-1) / self.mass
                logw = logw - ratio.log()[..., None]
            values = self.sc * logw.exp()
        else:
            logw = self.sc.new_zeros((1, n, n)).expand(len(q["gain"]), n, n)
            values = self.sc[None]
        # A unit mean incoming mass separates structural scale from hemisphere gain.
        blocks = values.reshape(-1, h, n // h, n)
        weights = blocks * ((n // h) / blocks.sum((-2, -1)))[:, :, None, None]
        return weights.reshape(-1, n, n), logw

    def point(self, q: dict[str, Tensor]) -> PhysicalPoint:
        h, n = self.h, self.n
        g = q["gain"].exp()
        wee, wei, rho = (q[key].exp() for key in ("wee", "wei", "decay"))
        log_u = q["profile"]
        u = (log_u - log_u.mean(-1, keepdim=True)).exp()
        w, logw = self.weights(q)
        off = NMDA * g.repeat_interleave(n // h, dim=-1)[..., None] * w
        K = off + torch.diag_embed(wee)
        si = inhibitory_root(wei)
        slope = rate(INHIBITORY_I + S0 * wei - si, INH, 1)
        d, c = 100 + slope, slope * wei
        a, t = self.k * wee - self.leak, d - rho
        s = self.k * (off @ u[..., None]).squeeze(-1) / u
        # The two rows of A [u, c*u/t] = -rho [u, c*u/t] fix b, then the E current.
        b = (a + rho + s) * t / c
        wie = b / self.k
        drive = self.mu + si * wie - S0 * K.sum(-1)
        logs = q["log_sigma"]
        relvar = torch.softmax(2 * logs.flatten(2), -1).reshape_as(logs)
        sigma = 1.0e-5 * ((2 * n // h) * relvar).sqrt().transpose(1, 2).reshape(
            -1, 2 * n
        )
        state = State(K, wei, wie, drive, sigma, si)
        params = dict(
            gain=g, wee=wee, wei=wei, drive=drive, log_sigma=logs, log_weight=logw
        )
        # At the chosen operating point the excitatory current is constant for all q.
        drift = torch.cat(
            (
                torch.cat(
                    (self.k * off + torch.diag_embed(a), -torch.diag_embed(b)), -1
                ),
                torch.cat((torch.diag_embed(c), -torch.diag_embed(d)), -1),
            ),
            -2,
        )
        # Under (E, E-sqrt(b/c) I) the drift is Metzler if the cross term is nonnegative.
        # These diagnostics are not optimizer inputs. Check the spectrum directly when
        # this sufficient sign test does not apply.
        with torch.no_grad():
            root = (b * c).sqrt()
            margins = (b, t - root, a + d - 2 * root, drive, si, 1 - si, g)
            signs = torch.stack([v.amin(-1) for v in margins], -1)
        return PhysicalPoint(state, params, u, rho.flatten(), signs, drift)
