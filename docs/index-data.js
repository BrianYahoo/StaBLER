window.guideIndex = [
 [
  "Overview · Whole-brain models from resting-state connectivity",
  "index.html",
  "Fit local circuitry and long-range coupling to functional connectivity. Predict the correlations near equilibrium, then simulate the nonlinear circuit to see how closely they agree."
 ],
 [
  "Installation · Install StaBLER",
  "installation.html",
  "Start with Python 3.10 or later. The same package runs on CPU and CUDA. Only the plotting demo needs Matplotlib."
 ],
 [
  "Create an environment · Installation",
  "installation.html#environment",
  ">Create an environment In a terminal, choose a fresh working directory. A virtual environment keeps the scientific dependencies together. Shell · macOS and Linux Copy python -m venv .venv source .venv/bin/activate python -m pip install --upgrade pip PowerShell · activation Copy .venv\\Scripts\\Activate.ps1"
 ],
 [
  "CPU installation · Installation",
  "installation.html#cpu",
  ">CPU installation Shell Copy python -m pip install StaBLER The base installation provides NumPy, SciPy, PyTorch and Rich. Use device=\"cpu\" to select CPU even on a GPU workstation. On a many-core machine, try setting OMP_NUM_THREADS=2 and MKL_NUM_THREADS=2 before starting Python if small matrices run slowly."
 ],
 [
  "CUDA installation · Installation",
  "installation.html#cuda",
  ">CUDA installation Install the PyTorch build for your CUDA platform in this environment first, then install StaBLER. Verify that Python can see the intended device. Shell Copy python -m pip install StaBLER python -c \"import torch; print(torch.cuda.is_available())\" Fitting uses PyTorch. The fused CUDA simulator additionally needs a compatible CUDA toolkit and C++ compiler on Linux. Check nvcc --version . On first use it compiles a kernel under ~/.cache/stabler . If nvcc is absent, simulation uses the portable PyTorch implementation on the selected device."
 ],
 [
  "Check your installation · Installation",
  "installation.html#check",
  ">Check your installation Python Copy import stabler sc, fc = stabler.example() print(stabler.__version__, sc.shape, fc.shape) Expected for this release 0.1.0 (360, 360) (360, 360) For a short end-to-end check that also generates a plot, install the optional plotting extra. The quick setting uses a shortened acquisition. Shell Copy python -m pip install \"StaBLER[plot]\" stabler-demo --device cpu --quick --epochs 3 --save comparison.pdf"
 ],
 [
  "First fit · Fit the Glasser360 circuit",
  "quickstart.html",
  "This example follows one circuit from its anatomical scaffold to a prediction of functional connectivity (FC) and an independent simulation."
 ],
 [
  "Load the observation and scaffold · First fit",
  "quickstart.html#load",
  ">Load the observation and scaffold The example pairs group FC with a structural connectivity (SC) matrix. Both follow the same order, with 180 left-hemisphere areas followed by 180 right-hemisphere areas. Python Copy import numpy as np import stabler sc, fc = stabler.example()"
 ],
 [
  "Estimate the circuit · First fit",
  "quickstart.html#fit",
  ">Estimate the circuit Set hemispheres=2 for separate gains on the two sides. Enable infer_sc to redistribute the structural weights reaching each area. Omit it to keep their relative strengths fixed. Python Copy model = stabler.fit(sc, fc, hemispheres=2, infer_sc=True) analytical = model.analytical_fc print(model.best_epoch, model.parameters[\"gain\"]) The optimizer evaluates the starting circuit and 200 updates. The model retains the circuit with the lowest training loss. You can inspect the entire trajectory without running a simulation. Python Copy best = model.best_epoch print(model.history[\"loss\"][best], model.history[\"r\"][best])"
 ],
 [
  "Compare with nonlinear dynamics · First fit",
  "quickstart.html#simulate",
  ">Compare with nonlinear dynamics Pass a seed for the independent stochastic trials. A full simulation on CPU can take tens of minutes. For a quick check, see short recordings . Python Copy simulated = model.simulate(seed=1) edges = np.triu_indices(len(fc), k=1) def agreement(a, b): return np.corrcoef(a[edges], b[edges])[0, 1] print(agreement(simulated, fc)) print(agreement(simulated, analytical)) Empirical Analytical Simulated 0 FC 1 Glasser360 · Infer SC · seed 1. All three views use the same region order. Negative entries are clipped for display only. Comparison Pearson r Interpretation Analytical vs empirical 0.976 Agreement at the selected training solution Simulated vs empirical 0.968 Reconstruction after nonlinear simulation Simulated vs analytical 0.992 Agreement between the two predictions These values come from a Glasser360 run on an A100 using version 0.1.0 with the default initialization. The two comparisons involving simulation depend on the random stream. CPU and CUDA use different generators."
 ],
 [
  "Plot the matrices · First fit",
  "quickstart.html#plot",
  ">Plot the matrices Install the plotting extra, then run the following in the same Python session. Python Copy import matplotlib.pyplot as plt fig, axes = plt.subplots(1, 3, figsize=(10, 3), layout=\"constrained\") for ax, title, data in zip(axes, [\"Empirical\", \"Analytical\", \"Simulated\"], [fc, analytical, simulated]): im = ax.imshow(data, vmin=0, vmax=1, cmap=\"viridis\") ax.set_title(title) ax.set_axis_off() fig.colorbar(im, ax=axes, label=\"FC\") fig.savefig(\"comparison.pdf\", dpi=300)"
 ],
 [
  "Example provenance · First fit",
  "quickstart.html#source",
  ">Example provenance The Glasser360 example uses two group matrices derived from Demirtaş et al., Neuron (2019) , based on 334 Human Connectome Project participants. The normalized scaffold includes a 2% uniform off-diagonal component. No participant data are needed to run the example."
 ],
 [
  "Your own data · Fit your own connectivity matrices",
  "fitting.html",
  "The fitting function takes two matrices. Data loading and parcel alignment are separate from training."
 ],
 [
  "Check the matrix convention · Your own data",
  "fitting.html#inputs",
  ">Check the matrix convention Input Expected values SC Nonnegative N × N array. Row i receives from column j. Each row needs positive mass and the diagonal must be zero. FC Finite symmetric N × N array with entries between −1 and 1. The distinct off-diagonal values must vary. Order Use identical parcels in identical order on both axes of both matrices. At least three areas are required. Python Copy import numpy as np import stabler sc = np.load(\"sc.npy\", allow_pickle=False) fc = np.load(\"fc.npy\", allow_pickle=False) model = stabler.fit(sc, fc) If your SC uses source rows, transpose it once. For a bilateral fit with two equal, contiguous hemispheres, pass hemispheres=2 . The default treats all regions as one group."
 ],
 [
  "Fix SC or Infer SC · Your own data",
  "fitting.html#settings",
  ">Fix SC or Infer SC Fix SC estimates local properties and the gain of each group. With Infer SC, the optimizer also redistributes the weights of existing connections. Structural zeros remain zero. Incoming structural mass is conserved under the model normalization. Python Copy fixed = stabler.fit(sc, fc, infer_sc=False) inferred = stabler.fit(sc, fc, infer_sc=True) weights = inferred.parameters[\"sc\"]"
 ],
 [
  "Set the initial state · Your own data",
  "fitting.html#start",
  ">Set the initial state Pass positive values in linear units. The names log_sigma and log_weight refer to the internal coordinates. Their initial values are also supplied in linear units. Python Copy model = stabler.fit( sc, fc, infer_sc=True, initial={\"gain\": 0.55, \"decay\": 0.3}, jitter={\"wee\": 0.05, \"log_weight\": 0.1}, seed=42, ) Here recurrent excitation receives a relative Gaussian perturbation with standard deviation 5%, and supported projections receive 10%. Other coordinates keep their initial values. A scalar jitter applies to every active family. With no jitter, changing the fitting seed leaves the starting circuit unchanged."
 ],
 [
  "Inspect and save the result · Your own data",
  "fitting.html#inspect",
  ">Inspect and save the result Python Copy print(model.parameters[\"rho\"]) print(model.parameters[\"sigma_e\"].shape) np.savez(\"fit.npz\", analytical=model.analytical_fc, history_r=model.history[\"r\"], **model.parameters) This saves physical parameters and predictions for analysis. To reproduce the optimization, also record your input matrices, software version, device, seeds and fitting arguments."
 ],
 [
  "Simulation · Simulate a fitted circuit",
  "simulation.html",
  "Nonlinear simulations estimate the correlations generated by the fitted circuit when its neural populations receive independent stochastic inputs."
 ],
 [
  "Follow the acquisition timeline · Simulation",
  "simulation.html#timing",
  ">Follow the acquisition timeline Stage Default Interpretation Integration 1 ms Simultaneous neural and vascular updates Warm-up 120,000 steps Discard 120 s before the first sampling interval Recording 1,200 frames Sample every 720 ms for 864 s Aggregation 20 trials Average the within-trial Pearson matrices The initial state is the fitted equilibrium. The first retained frame follows a full sampling interval after burn-in. Each trial contributes equally to the final FC."
 ],
 [
  "Return BOLD time series · Simulation",
  "simulation.html#bold",
  ">Return BOLD time series Python Copy import stabler sc, fc = stabler.example() model = stabler.fit(sc, fc, hemispheres=2, infer_sc=True) mean_fc, bold = model.simulate(seed=1, return_bold=True) print(bold.shape) # (20, 1200, 360) The axes are trial, frame and region. To reproduce the returned FC from the time series, compute each matrix separately. Python Copy import numpy as np check = np.mean([np.corrcoef(x.T) for x in bold], axis=0) np.testing.assert_allclose(check, mean_fc, atol=1e-10)"
 ],
 [
  "Short recordings · Simulation",
  "simulation.html#short",
  ">Short recordings Python Copy preview = model.simulate(trials=2, frames=30, warmup_ms=1000) Use this call to check shapes and plotting. Short recordings sample a different amount of activity and are unsuitable for reproducing the full example scores."
 ],
 [
  "Troubleshooting · Simulation",
  "simulation.html#trouble",
  ">Troubleshooting For invalid recording durations, make sure that both tr_ms and warmup_ms are integer multiples of step_ms . Use at least three frames. If a physical-range warning occurs, inspect the fitted state and the integration step before interpreting the output. If a CUDA build fails, check that nvcc and the host compiler match the installed toolkit. The portable route is available on CPU. Disable progress output in scripts by passing progress=False separately to fit and simulate."
 ],
 [
  "Method · From fluctuations to fitted connections",
  "method.html",
  "A stationary prediction makes it possible to update local and long-range parameters from a common description of the fluctuations around rest."
 ],
 [
  "A resting circuit · Method",
  "method.html#circuit",
  ">A resting circuit Each cortical region has an excitatory and an inhibitory population. Excitatory activity travels along the structural scaffold. Local inhibition regulates the response to incoming activity. Around a fixed point, the Jacobian A describes how small departures evolve. The vascular variables transform fluctuations in excitation into a BOLD signal. FC measures how strongly the regional BOLD signals fluctuate together."
 ],
 [
  "Block-Lyapunov reduction · Method",
  "method.html#lyapunov",
  ">Block-Lyapunov reduction For a stable linearized neural system driven by noise with covariance Q, its stationary covariance P solves AP + PAᵀ + Q = 0 Neural activity drives the vascular response in one direction. We solve for the neural covariance first, then evaluate the vascular filter using shifted linear systems. This block elimination preserves the covariance of the linearized system. Normalizing the BOLD covariance by the regional standard deviations yields analytical FC."
 ],
 [
  "Adjoint implicit differentiation · Method",
  "method.html#adjoint",
  ">Adjoint implicit differentiation The loss combines a mismatch in FC correlation with differences in mean and spread. If B denotes its symmetric derivative with respect to the neural covariance, the adjoint Y satisfies AᵀY + YA + B = 0 The covariance contribution to the drift gradient is 2YP. The vascular calculations also contribute direct derivatives. At fixed resolution, estimating additional connections leaves the sizes of the covariance and adjoint equations unchanged. The implementation caches matrix powers for reuse and avoids reversing the iterations of the covariance solver."
 ],
 [
  "Eigenmode reparameterization · Method",
  "method.html#mode",
  ">Eigenmode reparameterization We prescribe a positive spatial profile and a decay rate ρ. Combining the fixed-point and eigenvector equations determines the inhibitory feedback and background drive. Under the model’s sign conditions, the prescribed mode governs the slowest local recovery. The lower bound on ρ is a local constraint. A nonlinear trajectory subject to sustained noise can still travel away from the resting state. This is why the simulation is evaluated independently."
 ],
 [
  "Further reading · Method",
  "method.html#reading",
  ">Further reading Deco et al. (2014) describe feedback inhibition in whole-brain dynamics. Demirtaş et al. (2019) use analytical FC to fit cortical heterogeneity. Kao and Hennequin (2020) derive gradients for matrix equations."
 ],
 [
  "API reference · Python API reference",
  "reference.html",
  "Public functions and model attributes for StaBLER 0.1.0. Only sc and fc are required for fitting."
 ],
 [
  "stabler.example() · API reference",
  "reference.html#example",
  ">stabler.example() Returns two independent NumPy arrays, SC and empirical FC, each of shape (360, 360). Use hemispheres=2 to reproduce the bilateral example."
 ],
 [
  "stabler.fit() · API reference",
  "reference.html#fit",
  ">stabler.fit() Python Copy model = stabler.fit( sc, fc, infer_sc=False, epochs=200, hemispheres=1, device=None, seed=0, initial=None, jitter=0.0, local_lr=0.01, noise_lr=0.1, edge_lr=0.1, floor=0.01, progress=True, ) Argument Meaning sc, fc Matching N × N NumPy arrays or PyTorch tensors. See the input convention . infer_sc Enable directed weight redistribution on supported edges. epochs Number of updates in the cosine schedule. The initial point is also evaluated. hemispheres One group or two equally sized, contiguous groups. device Automatic selection by default. Explicit values include cpu, cuda and cuda:0. seed Integer from zero to 2⁶³ − 1 for initialization draws. initial Dictionary of positive starting values, broadcast to the shapes below. jitter Scalar or dictionary of relative standard deviations in [0, 1). Nonpositive draws raise an error. local_lr Initial step for coupling, local weights, spatial profile and decay. noise_lr, edge_lr Initial steps for noise and inferred projection weights. floor Minimum decay rate in s⁻¹, positive and at most 0.3 in this release. progress Show terminal progress when standard error is an interactive terminal."
 ],
 [
  "Initialization keys · API reference",
  "reference.html#initial",
  ">Initialization keys N denotes the number of regions and H the number of hemispheric groups. Initial values use linear units. Key Shape Default gain H 0.5 per group wee, wei N 1 per region profile N Uniform positive profile decay Scalar 0.3 per second log_sigma H × 2 × (N/H) Relative amplitude proportional to the square root of incoming strength log_weight N × N Unit multipliers, Infer SC only"
 ],
 [
  "stabler.Model · API reference",
  "reference.html#model",
  ">stabler.Model Attribute or method Returns analytical_fc N × N NumPy array at the current coordinates. empirical_fc Copy of the supplied FC. parameters NumPy copies of gain, rho, mode, wee, wei, wie, drive, sigma_e, sigma_i and normalized sc. best_epoch Index of the minimum training loss. Zero denotes the initial state. history Dictionary of NumPy arrays including loss, r, mean, sd, mse and decay. Each includes epoch zero. coordinates Mutable internal log coordinates as tensors. Editing them changes subsequent predictions. device PyTorch device for this model. predict() Analytical FC as a PyTorch tensor. Enable gradients on the coordinates of interest first. point() Physical state, recovered parameters, mode, decay rate, stability margins and neural drift."
 ],
 [
  "Model.simulate() · API reference",
  "reference.html#simulate",
  ">Model.simulate() Python Copy simulated = model.simulate( trials=20, frames=1200, warmup_ms=120000, tr_ms=720, step_ms=1, seed=1, progress=True, return_bold=False, ) Returns an N × N NumPy array. With return_bold=True , returns a pair containing the mean FC and BOLD array. Specify acquisition durations in integer milliseconds. The simulation seed is independent of the fitting seed."
 ],
 [
  "Interpreting errors · API reference",
  "reference.html#errors",
  ">Interpreting errors A ValueError usually indicates inconsistent shapes, unsupported initial coordinates, nonpositive weights or invalid durations. An ArithmeticError indicates that numerical or stability checks failed. Examine the input scaffold, try unperturbed defaults and inspect the learning rates before proceeding."
 ]
];