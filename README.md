# StaBLER

Fit a whole-brain excitatory–inhibitory circuit to functional connectivity (FC).
StaBLER calculates BOLD correlations around a resting equilibrium, differentiates the stationary covariance with a Lyapunov adjoint and controls the slowest local recovery mode. Nonlinear simulations provide an independent estimate of FC.

## Install

~~~sh
python -m pip install StaBLER
~~~

Python 3.10 or later and PyTorch are required. For CUDA, install the PyTorch build appropriate for your GPU. The fitting code runs in double precision. For the fast CUDA simulator on Linux, put a compatible CUDA toolkit with nvcc and a C++ compiler on PATH. The first simulation compiles a small kernel in the user cache. Without nvcc the portable PyTorch integrator runs on the selected device. A full acquisition takes considerably longer on CPU.

## Fit and simulate

~~~python
import stabler

sc, fc = stabler.example()
model = stabler.fit(sc, fc, hemispheres=2, infer_sc=True)
analytical = model.analytical_fc
simulated = model.simulate(seed=7)
print(model.best_epoch, model.parameters["rho"])
~~~

With your own matrices, call **stabler.fit(sc, fc)** directly. Both arrays must have the same parcel order. SC is nonnegative with zero diagonal, positive row sums and receiving areas on rows. FC is a finite, symmetric correlation matrix. Only distinct off-diagonal pairs enter the objective. Use hemispheres=2 for equal contiguous left and right blocks with separate global gains. The default uses a single gain.

**Fix SC** keeps relative structural weights fixed. **Infer SC** adjusts supported edges while preserving incoming mass. The model selects the lowest training loss over the initial state and all updates. Inspect model.history["r"] for correlations with empirical FC. model.parameters returns NumPy copies of gain, rho, mode, wee, wei, wie, drive, sigma_e, sigma_i and normalized sc. model.coordinates exposes the underlying log coordinates as torch tensors. model.predict() computes differentiable analytical FC at the current coordinates.

## Control the fit

~~~python
model = stabler.fit(
    sc, fc, device="cpu", epochs=100, hemispheres=2,
    initial={"gain": [0.5, 0.55], "decay": 0.3},
    jitter={"wee": 0.05, "wei": 0.1}, seed=42,
)
short_fc, bold = model.simulate(
    trials=3, frames=60, warmup_ms=5000, return_bold=True
)
~~~

Initialization is deterministic by default. A scalar jitter perturbs all active coordinates with relative Gaussian noise. A dictionary perturbs only the named coordinates. A seed changes the draws only when noise is requested. Initial values are positive and supplied in linear units, including the relative amplitudes log_sigma (hemisphere × population × parcel) and the inferred multipliers log_weight (target × source). The other keys are gain, decay, profile, wee and wei. The default schedule uses 200 cosine-annealed Adam updates, local_lr=0.01, noise_lr=edge_lr=0.1 and a decay floor of 0.01 per second. Set progress=False separately for fitting and simulation to suppress terminal output.

The full simulation integrates 20 trials at 1 ms per step. After 120 s of warm-up it records 1,200 frames at 720 ms intervals. The return value averages Pearson FC matrices computed separately within each trial. Optional BOLD output has axes trial, frame and region. The short example checks the interface only. CPU and CUDA use different random generators. Local stability does not ensure that every stochastic trajectory remains near the resting state.

## Plot the three matrices

~~~sh
python -m pip install 'StaBLER[plot]'
stabler-demo --infer-sc --save comparison.pdf
~~~

Use --device cpu --quick --epochs 3 for a short installation check. On machines with many CPU cores, start with OMP_NUM_THREADS=2 and MKL_NUM_THREADS=2 to reduce thread overhead for small matrices.

## Example and methods

The only bundled data are two derived Glasser360 group matrices, based on the Human Connectome Project cohort in [Demirtaş et al., Neuron (2019)](https://doi.org/10.1016/j.neuron.2019.01.017). The starting scaffold includes a 2% uniform off-diagonal component and has normalized incoming mass. No participant records are distributed. The circuit follows [Deco et al. (2014)](https://doi.org/10.1523/JNEUROSCI.5068-13.2014). The implementation separates equilibrium coordinates, the covariance calculation, the optimizer and simulation. This software is intended for research.
