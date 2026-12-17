"""Public entry points for fitting and reusing a single whole-brain circuit."""

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .circuit import Circuit, Schedule
from .display import progress as display
from .lyapunov import EIReadout
from .optimize import COLUMNS, Engine


def example():
    """Return independent NumPy copies of Glasser360 SC and group FC, left then right."""
    with np.load(
        Path(__file__).with_name("glasser360.npz"), allow_pickle=False
    ) as data:
        return data["sc"], data["fc"]


def _numpy(x):
    return x.detach().cpu().numpy().copy()


@dataclass
class Model:
    """A fitted circuit. Coordinates are log parameters on the fitting device."""

    circuit: Circuit
    coordinates: dict
    history: dict
    best_epoch: int
    empirical_fc: np.ndarray

    @property
    def device(self):
        return self.circuit.sc.device

    def point(self):
        """Evaluate the physical parameters at the current coordinates."""
        point = self.circuit.point(self.coordinates)
        if not bool(
            torch.isfinite(point.signs).all() and (point.signs[:, :3] > 0).all()
        ):
            raise ArithmeticError(
                "The sufficient stability conditions failed. Inspect the initialization and learning rates."
            )
        return point

    @property
    def parameters(self):
        """Physical quantities in parcel order, with SC indexed by target and source."""
        p = self.point()
        sc, _ = self.circuit.weights(self.coordinates)
        e, i = p.state.sigma.chunk(2, dim=-1)
        values = dict(
            gain=p.parameters["gain"],
            rho=p.rho,
            mode=p.u,
            wee=p.parameters["wee"],
            wei=p.state.wei,
            wie=p.state.wie,
            drive=p.state.drive,
            sigma_e=e,
            sigma_i=i,
            sc=sc,
        )
        return {key: _numpy(x[0]) for key, x in values.items()}

    def predict(self):
        """Return differentiable analytical FC as a torch tensor."""
        p = self.point()
        fc, ok = EIReadout(self.circuit.n, self.device)(p.drift, p.state.sigma)
        if not bool(ok.all()):
            raise ArithmeticError("Covariance calculation did not converge")
        return fc[0]

    @property
    def analytical_fc(self):
        return _numpy(self.predict())

    def simulate(
        self,
        *,
        trials=20,
        frames=1200,
        warmup_ms=120000,
        tr_ms=720,
        step_ms=1,
        seed=1,
        progress=True,
        return_bold=False,
    ):
        """Mean of within-trial FCs, optionally paired with BOLD [trial, frame, region]."""
        from .simulation import simulate

        return simulate(
            self.point().state,
            trials,
            frames,
            warmup_ms,
            tr_ms,
            step_ms,
            seed,
            progress,
            return_bold,
        )


def fit(
    sc,
    fc,
    *,
    infer_sc=False,
    epochs=200,
    hemispheres=1,
    device=None,
    seed=0,
    initial=None,
    jitter=0.0,
    local_lr=0.01,
    noise_lr=0.1,
    edge_lr=0.1,
    floor=0.01,
    progress=True,
):
    """Fit one SC and one empirical FC. Return the model at minimum training loss.

    SC rows receive signals from columns. Use hemispheres=2 for equal left/right blocks.
    initial accepts positive values for gain, wee, wei, profile, decay, log_sigma
    and log_weight (the latter two also in linear units). jitter is either a relative
    standard deviation or a mapping from individual keys to standard deviations.
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type not in ("cuda", "cpu"):
        raise ValueError("Use cpu or cuda")
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if not isinstance(hemispheres, int) or hemispheres not in (1, 2):
        raise ValueError("hemispheres must be 1 or 2")
    if not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError("Use a nonnegative seed below 2**63")
    if not np.isfinite([floor, local_lr, noise_lr, edge_lr]).all():
        raise ValueError("Nonfinite optimizer setting")

    def matrix(x):
        if not torch.is_tensor(x):
            x = np.array(x, dtype=np.float64, copy=True)
        return torch.as_tensor(x, device=dev, dtype=torch.float64).detach().clone()

    sc, fc = map(matrix, (sc, fc))
    if sc.ndim != 2 or len(sc) < 3 or sc.shape != fc.shape or sc.shape != sc.T.shape:
        raise ValueError(
            "Expected matching square matrices with at least three parcels"
        )
    if not bool(torch.isfinite(fc).all()) or bool((fc.abs() > 1.000001).any()):
        raise ValueError("FC must be finite with entries in [-1, 1]")
    settings = Schedule(
        infer=infer_sc,
        epochs=epochs,
        initial=initial,
        jitter=0 if isinstance(jitter, dict) else float(jitter),
        perturb=jitter if isinstance(jitter, dict) else None,
        local_lr=local_lr,
        noise_lr=noise_lr,
        edge_lr=edge_lr,
        floor=floor,
    )
    with (
        torch.enable_grad(),
        torch.cuda.device(dev) if dev.type == "cuda" else nullcontext(),
    ):
        engine = Engine(sc, fc, hemispheres, settings, seed=seed)
        with display("Infer SC" if infer_sc else "Fix SC", epochs, progress) as show:

            def observe(j, row, best):
                if j % max(1, epochs // 100) == 0 or j == epochs:
                    show(j, f"FC {row[0, 1].item():.4f}")

            result = engine.run(seed, observe=observe if progress else None)
    if not (result.trace[..., 6:9] > 0).all():
        raise ArithmeticError("Stability certificate failed during fitting")
    trace = _numpy(result.trace[0])
    return Model(
        engine.model,
        result.coordinates,
        dict(zip(COLUMNS, trace.T)),
        int(result.epoch.item()),
        _numpy(fc),
    )
