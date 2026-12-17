"""Physical E–I model. C[i,j] sends activity from region j to target i."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from scipy.optimize import brentq
from torch import Tensor

S0 = 0.1647572075
TAU_E, TAU_I, GAMMA = 0.1, 0.01, 0.641
BASE_I, INHIBITORY_I, NMDA = 0.382, 0.7 * 0.382, 0.15
EXC = (310.0, 125.0, 0.16)
INH = (615.0, 177.0, 0.087)


def rate(mu, constants, order=0):
    """Transfer or its first current derivative. Series removes the pole at zero."""
    a, b, d = constants
    z = d * (a * mu - b)
    near = z.abs() < 0.06
    t = torch.where(near, 1.0, z)
    neg = t < 0
    # exp(-abs(t)) avoids overflow even for extreme current proposals.
    decay = torch.exp(-t.abs())
    positive_den = -torch.expm1(-t.abs())
    k = torch.where(neg, -decay, 1.0) / positive_den
    k1 = k * (1 - k)
    if order == 0:
        poly = 1 + z / 2 + z.square() / 12 - z**4 / 720 + z**6 / 30240 - z**8 / 1209600
        usual = t * k
    elif order == 1:
        poly = 0.5 + z / 6 - z**3 / 180 + z**5 / 5040 - z**7 / 151200
        usual = k + t * k1
    else:
        raise ValueError("Derivative order must be 0 or 1")
    return (a**order * d ** (order - 1)) * torch.where(near, poly, usual)


@lru_cache(maxsize=1)
def excitatory_current():
    target = S0 / (TAU_E * GAMMA * (1 - S0))

    def error(mu):
        a, b, d = EXC
        x = a * mu - b
        return (1 / d if x == 0 else x / -np.expm1(-d * x)) - target

    return brentq(error, 0.30, 0.45, xtol=5e-16)


def inhibitory_root(wei):
    """Solve a monotone scalar FIC equation per parcel, then attach its implicit derivative."""
    with torch.no_grad():
        si = torch.full_like(wei, 0.13)
        for _ in range(10):
            mu = INHIBITORY_I + wei * S0 - si
            residual = si - TAU_I * rate(mu, INH)
            si = si - residual / (1 + TAU_I * rate(mu, INH, 1))
        slope = TAU_I * rate(INHIBITORY_I + wei * S0 - si, INH, 1)
        derivative = S0 * slope / (1 + slope)
    return si + derivative * (wei - wei.detach())


@dataclass
class State:
    K: Tensor
    wei: Tensor
    wie: Tensor
    drive: Tensor
    sigma: Tensor
    si: Tensor

    @property
    def n(self):
        return self.K.shape[-1]

    @property
    def batch(self):
        return self.K.shape[0]
