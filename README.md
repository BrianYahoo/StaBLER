<div align="center">
  <img src="docs/assets/mark.svg" width="112" alt="StaBLER">
  <h1>StaBLER</h1>
  <p><strong>Efficient and Stable Whole-Brain Model Fitting via Block-Lyapunov<br>Adjoint Differentiation with Eigenmode Reparameterization</strong></p>
  <p><a href="https://pypi.org/project/StaBLER/"><img src="https://img.shields.io/pypi/v/StaBLER?color=166962" alt="PyPI"></a> <img src="https://img.shields.io/badge/Python-3.10%2B-315771" alt="Python 3.10 and later"> <img src="https://img.shields.io/badge/PyTorch-CPU%20%7C%20CUDA-766285" alt="PyTorch on CPU or CUDA"></p>
  <p><a href="https://brianyahoo.github.io/StaBLER/">Documentation</a> · <a href="#first-fit">First fit</a> · <a href="#method">Method</a> · <a href="https://brianyahoo.github.io/StaBLER/reference.html">API reference</a></p>
</div>

StaBLER estimates local circuit properties and long-range coupling from resting-state functional connectivity (FC). Supply a structural connectivity matrix (SC) and a target FC. The fitted model predicts FC analytically and can simulate the nonlinear circuit under new noise realizations.

| Empirical FC | Analytical FC | Simulated FC |
| :---: | :---: | :---: |
| ![Empirical group FC](docs/assets/target.png) | ![Stationary prediction](docs/assets/analytical.png) | ![Mean of 20 simulated FCs](docs/assets/simulated.png) |

*Glasser360 · Infer SC.* The three matrices share the same regional order and display range. In this example, simulated FC correlated **0.968** with the observations and **0.992** with the analytical prediction. [Reproduce the comparison](https://brianyahoo.github.io/StaBLER/quickstart.html).

## First fit

~~~sh
python -m pip install StaBLER
~~~

~~~python
import stabler

sc, fc = stabler.example()
model = stabler.fit(sc, fc, hemispheres=2, infer_sc=True)
analytical = model.analytical_fc
simulated = model.simulate(seed=1)
~~~

For your own arrays, start with **stabler.fit(sc, fc)**. Rows in SC receive input from columns. Use a zero diagonal and match the parcel order in both matrices. The bilateral example has two equal blocks, left then right. [Prepare your data](https://brianyahoo.github.io/StaBLER/fitting.html).

| Choice | What changes |
| --- | --- |
| Fix SC (default) | Estimate regional parameters and global gain with relative projections fixed. |
| Infer SC | Also redistribute supported incoming weights at fixed total structural input. |
| Initial conditions | Use deterministic defaults, specify positive starting values or perturb selected coordinates with a seed. |
| Device | Select CPU or CUDA explicitly, or let PyTorch select an available GPU. |

~~~python
model = stabler.fit(
    sc, fc, hemispheres=2, infer_sc=True, device="cpu",
    initial={"gain": [0.5, 0.55]}, jitter={"wee": 0.05}, seed=42,
)
print(model.best_epoch, model.parameters["rho"])
print(model.history["r"][model.best_epoch])
~~~

A full simulation integrates 984,000 steps per trial. For a short installation check with a plot, use the optional plotting dependencies.

~~~sh
python -m pip install 'StaBLER[plot]'
stabler-demo --device cpu --quick --epochs 3 --save comparison.pdf
~~~

The short demo checks the interface. For a scientific comparison, use the full acquisition in the first example. [Simulation guide](https://brianyahoo.github.io/StaBLER/simulation.html).

## Method

**Block-Lyapunov reduction.** Neural fluctuations drive the vascular response. Solving for neural covariance first and applying the vascular filter recovers the BOLD covariance of the linearized system without factoring the full joint system.

**Adjoint implicit differentiation.** One adjoint collects the sensitivities of the fitting objective to all adjustable weights. The derivative follows from the stationary equation. The solver reuses matrix powers without reversing every numerical iteration.

**Eigenmode reparameterization.** The rate and spatial profile of slow recovery determine the feedback and input needed to maintain the resting state. The stability conditions are local. Simulations test how closely the nonlinear circuit follows the prediction.

[Equations and implementation](https://brianyahoo.github.io/StaBLER/method.html) · [Source modules](src/stabler)

## Data and scientific context

The bundled example contains two derived group matrices from the Glasser360 cortical model of [Demirtaş et al. (2019)](https://doi.org/10.1016/j.neuron.2019.01.017), based on 334 Human Connectome Project participants. The normalized starting scaffold includes a 2% uniform off-diagonal component. The circuit follows [Deco et al. (2014)](https://doi.org/10.1523/JNEUROSCI.5068-13.2014). No participant records are bundled.

When reporting results, include the [software version](https://github.com/BrianYahoo/StaBLER/tags), input provenance, SC setting, initialization, device and simulation protocol. For research use.
