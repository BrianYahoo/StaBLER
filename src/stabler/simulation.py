"""Unclipped nonlinear trials with simultaneous monitoring in E/I and transformed coordinates."""

import ctypes as ct
import hashlib
import os
import shutil
import subprocess
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .display import progress
from .dynamics import S0, State


@dataclass(frozen=True)
class Acquisition:
    """The burn-in is an exact time interval independent of the BOLD frame period."""

    trials: int = 20
    frames: int = 1200
    step_ms: int = 1
    burn_ms: int = 120_000
    tr_ms: int = 720

    def __post_init__(self):
        if (
            self.frames < 3
            or self.trials < 1
            or self.step_ms <= 0
            or self.tr_ms <= 0
            or self.burn_ms < 0
        ):
            raise ValueError("Invalid recording duration or trial count")
        if self.burn_ms % self.step_ms or self.tr_ms % self.step_ms:
            raise ValueError(
                "The integration step must divide TR and burn-in separately"
            )

    @property
    def dt(self):
        return self.step_ms / 1000.0

    @property
    def total_steps(self):
        return (self.burn_ms + self.tr_ms * self.frames) // self.step_ms


PROTOCOL = Acquisition()


def prepare(device, cache):
    """Build a size-safe FP64 kernel in the caller's cache, never in the package."""
    src = Path(__file__).with_name("kernel.cu")
    arch = "sm_%d%d" % torch.cuda.get_device_capability(device)
    nvcc = os.environ.get("NVCC") or shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    version = subprocess.check_output([nvcc, "--version"])
    key = hashlib.sha256(src.read_bytes() + arch.encode() + version).hexdigest()[:20]
    directory = Path(cache).resolve()
    directory.mkdir(exist_ok=True, parents=True)
    library = directory / f"stabler-{key}.so"
    if not library.exists():
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            out = Path(tmp) / "ensemble.so"
            subprocess.run(
                [
                    nvcc,
                    "-O3",
                    "-std=c++17",
                    "-arch=" + arch,
                    "-Xcompiler",
                    "-fPIC",
                    "--shared",
                    str(src),
                    "-o",
                    str(out),
                ],
                env=dict(os.environ, TMPDIR=tmp),
                check=True,
            )
            out.replace(library)
    func = ct.CDLL(str(library)).run_ensemble
    func.argtypes = (
        [ct.c_void_p] * 7
        + [ct.c_int] * 6
        + [ct.c_double, ct.c_ulonglong]
        + [ct.c_int] * 2
        + [ct.c_double, ct.c_void_p, ct.c_void_p]
    )
    func.restype = ct.c_int
    return func


@torch.no_grad()
def accelerated(p: State, seed: int, plan):
    """Launch the fused CUDA integrator using a per-user build cache."""
    cache = (
        Path(os.environ.get("STABLER_CACHE_ROOT", Path.home())) / ".cache" / "stabler"
    )
    share_noise = False
    warmup_steps = plan.burn_ms // plan.step_ms
    n = p.n
    if p.K.device.type != "cuda" or n > 1024 or n < 1 or plan.trials < 1:
        raise ValueError("Expected an ensemble on CUDA with 1..1024 nodes")
    stride = plan.tr_ms // plan.step_ms
    parts = 1
    if plan.total_steps >= 2**31 or not (0 <= seed < 2**64):
        raise ValueError("Step or seed out of kernel range")
    omega = torch.zeros_like(p.wei)
    mu = p.drive + p.K.sum(-1) * S0 - p.wie * p.si
    inputs = [v.contiguous() for v in (p.K.mT, p.wei, p.wie, mu, p.si, p.sigma, omega)]
    sizes = [n * n, n, n, n, n, 2 * n, n]
    if any(
        x.device != p.K.device or x.dtype != torch.float64 or x.numel() != p.batch * k
        for x, k in zip(inputs, sizes)
    ):
        raise ValueError("Inconsistent device, size or dtype for ensemble inputs")
    out = p.K.new_empty((p.batch, plan.trials, plan.frames, n))
    diag = p.K.new_empty((p.batch, plan.trials, n, 6))
    with torch.cuda.device(p.K.device):
        fn = prepare(p.K.device, cache)
        torch.cuda.synchronize()
        err = fn(
            *(x.data_ptr() for x in inputs),
            n,
            p.batch,
            plan.trials,
            plan.frames,
            warmup_steps,
            stride,
            plan.dt,
            seed,
            parts,
            share_noise,
            S0,
            out.data_ptr(),
            diag.data_ptr(),
        )
        if err:
            raise RuntimeError(f"CUDA ensemble error {err}")
    if bool((diag[..., 3] > 0).any()):
        warnings.warn("A trajectory left the physical range", RuntimeWarning)
    return out[0]


def _response(mu, constants):
    a, b, d = constants
    z = d * (a * mu - b)
    return (
        torch.where(z.abs() < 1e-4, 1 + z * (0.5 + z / 12), z / (-torch.expm1(-z))) / d
    )


@torch.no_grad()
def portable(p, seed, plan, show):
    """Euler–Maruyama on CPU or CUDA, with simultaneous E/I and vascular updates."""
    from .dynamics import EXC, INH

    n, t, dt = p.n, plan.trials, plan.dt
    rng = torch.Generator(device=p.K.device).manual_seed(seed)
    e, i, x, f, v, q = p.K.new_zeros(6, t, n)
    output = p.K.new_empty(t, plan.frames, n)
    mu = p.drive + p.K.sum(-1) * S0 - p.wie * p.si
    mu_i = 0.7 * 0.382 + p.wei * S0 - p.si
    beta = 1 + 0.66 * np.log(0.66) / 0.34
    warm = plan.burn_ms // plan.step_ms
    stride = plan.tr_ms // plan.step_ms
    noise = dt**0.5 * p.sigma.reshape(2, 1, n)
    outside = torch.zeros((), device=e.device, dtype=torch.bool)
    for base in range(0, plan.total_steps, 64):
        count = min(64, plan.total_steps - base)
        draws = (
            torch.randn(count, 2, t, n, dtype=e.dtype, device=e.device, generator=rng)
            * noise
        )
        for j in range(count):
            step = base + j + 1
            de = -(S0 + e) * 10 + 0.641 * (1 - S0 - e) * _response(
                mu + e @ p.K[0].T - p.wie * i, EXC
            )
            di = -(p.si + i) * 100 + _response(mu_i + p.wei * e - i, INH)
            dx = e - 0.65 * x - 0.41 * f
            dv = (f - v / 0.32) / 0.98
            dq = (beta * f - q + (0.32 - 1) * v / 0.32) / 0.98
            f = f + dt * x
            x = x + dt * dx
            v = v + dt * dv
            q = q + dt * dq
            e = e + dt * de + draws[j, 0]
            i = i + dt * di + draws[j, 1]
            outside |= (
                (S0 + e <= 0)
                | (S0 + e >= 1)
                | (p.si + i <= 0)
                | (p.si + i >= 1)
                | (f <= -1)
                | (v <= -1)
                | (q <= -1)
            ).any()
            if step > warm and (step - warm) % stride == 0:
                output[:, (step - warm) // stride - 1] = 0.02 * (
                    -3.72 * q + 0.527 * (v - q) / (1 + v) - 0.53 * v
                )
        show(min(plan.total_steps, base + count), f"{t} trials")
    if bool(outside):
        warnings.warn("A trajectory left the physical range", RuntimeWarning)
    return output


@torch.no_grad()
def simulate(p, trials, frames, burn, tr, step, seed, enabled, return_bold):
    if (
        any(type(x) is not int for x in (trials, frames, burn, tr, step, seed))
        or not 0 <= seed < 2**63
    ):
        raise ValueError(
            "Use integer counts, milliseconds and a nonnegative seed below 2**63"
        )
    plan = Acquisition(trials, frames, step, burn, tr)
    fused = (
        p.K.is_cuda
        and p.n <= 1024
        and os.name == "posix"
        and (
            shutil.which("nvcc")
            or os.environ.get("NVCC")
            or Path("/usr/local/cuda/bin/nvcc").is_file()
        )
    )
    with progress("Simulate", plan.total_steps, enabled) as show:
        if fused:
            show(0, f"{trials} trials · CUDA")
            bold = accelerated(p, seed, plan)
        else:
            bold = portable(p, seed, plan, show)
        show(plan.total_steps, "BOLD")
    centered = bold - bold.mean(dim=1, keepdim=True)
    unit = centered / torch.linalg.vector_norm(centered, dim=1, keepdim=True)
    fc = (unit.mT @ unit).mean(0)
    if not bool(torch.isfinite(fc).all()):
        raise ArithmeticError("Invalid BOLD series or zero variance")
    mean = fc.cpu().numpy()
    return (mean, bold.cpu().numpy()) if return_bold else mean
