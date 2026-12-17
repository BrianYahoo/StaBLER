window.guideIndex = [
 [
  "Overview · StaBLER documentation",
  "index.html",
  "StaBLER is a Python library for fitting whole-brain models to resting-state functional connectivity (FC). It estimates regional circuit parameters and, optionally, long-range coupling from a structural matrix and a target FC matrix."
 ],
 [
  "Getting started · Overview",
  "index.html#start",
  ">Getting started # If you are new to StaBLER, start with the installation instructions . The Glasser360 tutorial uses the two matrices supplied with the package. Copy import stabler sc, fc = stabler.example() model = stabler.fit(sc, fc, hemispheres= 2 , infer_sc= True ) analytical = model.analytical_fc simulated = model.simulate(seed= 1 ) The model predicts FC from the stationary covariance of neural activity. Calling simulate estimates FC independently from simulated blood oxygenation level-dependent (BOLD) signals. Empirical Analytical Simulated 0 FC 1 Glasser360 · Infer SC · seed 1. All three views use the same region order. Negative entries are clipped for display only."
 ],
 [
  "User guide · Overview",
  "index.html#guide",
  ">User guide # Topic Description Preparing data Match region order and choose which connections to fit. Simulation Set the sampling interval, return BOLD time series and calculate FC. Mathematical background Relate the resting state to the covariance equations and their derivatives."
 ],
 [
  "API reference · Overview",
  "index.html#api",
  ">API reference # See the API reference for signatures, parameter types, return values and examples. Source code is available on GitHub ."
 ],
 [
  "Installation · Installation",
  "installation.html",
  "StaBLER requires Python 3.10 or later. The base installation includes the dependencies for fitting and simulation. To run the plotting examples, install the plot extra."
 ],
 [
  "Create an environment · Installation",
  "installation.html#environment",
  ">Create an environment # In a terminal, choose a fresh working directory. A virtual environment keeps the scientific dependencies together. Shell · macOS and Linux Copy python -m venv .venv source .venv/bin/activate python -m pip install --upgrade pip PowerShell · activation Copy .venv\\Scripts\\Activate.ps1"
 ],
 [
  "CPU installation · Installation",
  "installation.html#cpu",
  ">CPU installation # Shell Copy python -m pip install StaBLER The base installation provides NumPy, SciPy, PyTorch and Rich. Use device=\"cpu\" to select CPU even on a GPU workstation. On a many-core machine, try setting OMP_NUM_THREADS=2 and MKL_NUM_THREADS=2 before starting Python if small matrices run slowly."
 ],
 [
  "CUDA installation · Installation",
  "installation.html#cuda",
  ">CUDA installation # Install the PyTorch build for your CUDA platform in this environment first, then install StaBLER. Verify that Python can see the intended device. Shell Copy python -m pip install StaBLER python -c \"import torch; print(torch.cuda.is_available())\" Fitting uses PyTorch. The fused CUDA simulator additionally needs a compatible CUDA toolkit and C++ compiler on Linux. Check nvcc --version . On first use it compiles a kernel under ~/.cache/stabler . If nvcc is absent, simulation uses the portable PyTorch implementation on the selected device."
 ],
 [
  "Check your installation · Installation",
  "installation.html#check",
  ">Check your installation # Copy import stabler sc, fc = stabler.example() print(stabler.__version__, sc.shape, fc.shape) Expected for this release 0.1.0 (360, 360) (360, 360) For a short end-to-end check that also generates a plot, install the optional plotting extra. The quick setting uses a shortened acquisition. Shell Copy python -m pip install \"StaBLER[plot]\" stabler-demo --device cpu --quick --epochs 3 --save comparison.pdf"
 ],
 [
  "First fit · Fitting a whole-brain model",
  "quickstart.html",
  "In this tutorial, we fit a cortical model to a group FC matrix and compare the analytical prediction with the result of a nonlinear simulation."
 ],
 [
  "Load the observation and scaffold · First fit",
  "quickstart.html#load",
  ">Load the observation and scaffold # The example pairs group FC with a structural connectivity (SC) matrix. Both follow the same order, with 180 left-hemisphere areas followed by 180 right-hemisphere areas. Copy import numpy as np import stabler sc, fc = stabler.example()"
 ],
 [
  "Estimate the circuit · First fit",
  "quickstart.html#fit",
  ">Estimate the circuit # Set hemispheres=2 for separate gains on the two sides. Enable infer_sc to redistribute the structural weights reaching each area. Omit it to keep their relative strengths fixed. Copy model = stabler.fit(sc, fc, hemispheres= 2 , infer_sc= True ) analytical = model.analytical_fc print(model.best_epoch, model.parameters[ \"gain\" ]) The optimizer evaluates the starting circuit and 200 updates. The model retains the circuit with the lowest training loss. You can inspect the entire trajectory without running a simulation. Copy best = model.best_epoch print(model.history[ \"loss\" ][best], model.history[ \"r\" ][best])"
 ],
 [
  "Compare with nonlinear dynamics · First fit",
  "quickstart.html#simulate",
  ">Compare with nonlinear dynamics # Pass a seed for the independent stochastic trials. A full simulation on CPU can take tens of minutes. For a quick check, see short recordings . Copy simulated = model.simulate(seed= 1 ) edges = np.triu_indices(len(fc), k= 1 ) def agreement(a, b): return np.corrcoef(a[edges], b[edges])[ 0 , 1 ] print(agreement(simulated, fc)) print(agreement(simulated, analytical)) Empirical Analytical Simulated 0 FC 1 Glasser360 · Infer SC · seed 1. All three views use the same region order. Negative entries are clipped for display only. Comparison Pearson r Interpretation Analytical vs empirical 0.976 Agreement at the selected training solution Simulated vs empirical 0.968 Reconstruction after nonlinear simulation Simulated vs analytical 0.992 Agreement between the two predictions These values come from a Glasser360 run on an A100 using version 0.1.0 with the default initialization. The two comparisons involving simulation depend on the random stream. CPU and CUDA use different generators."
 ],
 [
  "Plot the matrices · First fit",
  "quickstart.html#plot",
  ">Plot the matrices # Install the plotting extra, then run the following in the same Python session. Copy import matplotlib.pyplot as plt fig, axes = plt.subplots( 1 , 3 , figsize=( 10 , 3 ), layout= \"constrained\" ) for ax, title, data in zip(axes, [ \"Empirical\" , \"Analytical\" , \"Simulated\" ], [fc, analytical, simulated]): im = ax.imshow(data, vmin= 0 , vmax= 1 , cmap= \"viridis\" ) ax.set_title(title) ax.set_axis_off() fig.colorbar(im, ax=axes, label= \"FC\" ) fig.savefig( \"comparison.pdf\" , dpi= 300 )"
 ],
 [
  "Example provenance · First fit",
  "quickstart.html#source",
  ">Example provenance # The Glasser360 example uses two group matrices derived from Demirtaş et al., Neuron (2019) , based on 334 Human Connectome Project participants. The normalized scaffold includes a 2% uniform off-diagonal component. No participant data are needed to run the example."
 ],
 [
  "Your own data · Fitting your own data",
  "fitting.html",
  "Use stabler.fit with a structural connectivity matrix and a target functional connectivity matrix. Arrange both matrices in the same parcel order before fitting."
 ],
 [
  "Check the matrix convention · Your own data",
  "fitting.html#inputs",
  ">Check the matrix convention # Input Expected values SC Nonnegative N × N array. Row i receives from column j. Each row needs positive mass and the diagonal must be zero. FC Finite symmetric N × N array with entries between −1 and 1. The distinct off-diagonal values must vary. Order Use identical parcels in identical order on both axes of both matrices. At least three areas are required. Copy import numpy as np import stabler sc = np.load( \"sc.npy\" , allow_pickle= False ) fc = np.load( \"fc.npy\" , allow_pickle= False ) model = stabler.fit(sc, fc) If your SC uses source rows, transpose it once. For a bilateral fit with two equal, contiguous hemispheres, pass hemispheres=2 . The default treats all regions as one group."
 ],
 [
  "Fix SC or Infer SC · Your own data",
  "fitting.html#settings",
  ">Fix SC or Infer SC # Fix SC estimates local properties and the gain of each group. With Infer SC, the optimizer also redistributes the weights of existing connections. Structural zeros remain zero. Incoming structural mass is conserved under the model normalization. Copy fixed = stabler.fit(sc, fc, infer_sc= False ) inferred = stabler.fit(sc, fc, infer_sc= True ) weights = inferred.parameters[ \"sc\" ]"
 ],
 [
  "Set the initial state · Your own data",
  "fitting.html#start",
  ">Set the initial state # Pass positive values in linear units. The names log_sigma and log_weight refer to the internal coordinates. Their initial values are also supplied in linear units. Copy model = stabler.fit( sc, fc, infer_sc= True , initial={ \"gain\" : 0.55 , \"decay\" : 0.3 }, jitter={ \"wee\" : 0.05 , \"log_weight\" : 0.1 }, seed= 42 , ) Here recurrent excitation receives a relative Gaussian perturbation with standard deviation 5%, and supported projections receive 10%. Other coordinates keep their initial values. A scalar jitter applies to every active family. With no jitter, changing the fitting seed leaves the starting circuit unchanged."
 ],
 [
  "Inspect and save the result · Your own data",
  "fitting.html#inspect",
  ">Inspect and save the result # Copy print(model.parameters[ \"rho\" ]) print(model.parameters[ \"sigma_e\" ].shape) np.savez( \"fit.npz\" , analytical=model.analytical_fc, history_r=model.history[ \"r\" ], **model.parameters) This saves physical parameters and predictions for analysis. To reproduce the optimization, also record your input matrices, software version, device, seeds and fitting arguments."
 ],
 [
  "Simulation · Simulating BOLD signals",
  "simulation.html",
  "Use Model.simulate to generate stochastic activity from a fitted circuit. By default, the method returns the average of the trial FC matrices."
 ],
 [
  "Follow the acquisition timeline · Simulation",
  "simulation.html#timing",
  ">Follow the acquisition timeline # Stage Default Interpretation Integration 1 ms Simultaneous neural and vascular updates Warm-up 120,000 steps Discard 120 s before the first sampling interval Recording 1,200 frames Sample every 720 ms for 864 s Aggregation 20 trials Average the within-trial Pearson matrices The initial state is the fitted equilibrium. The first retained frame follows a full sampling interval after burn-in. Each trial contributes equally to the final FC."
 ],
 [
  "Return BOLD time series · Simulation",
  "simulation.html#bold",
  ">Return BOLD time series # Copy import stabler sc, fc = stabler.example() model = stabler.fit(sc, fc, hemispheres= 2 , infer_sc= True ) mean_fc, bold = model.simulate(seed= 1 , return_bold= True ) print(bold.shape) # (20, 1200, 360) The axes are trial, frame and region. To reproduce the returned FC from the time series, compute each matrix separately. Copy import numpy as np check = np.mean([np.corrcoef(x.T) for x in bold], axis= 0 ) np.testing.assert_allclose(check, mean_fc, atol= 1e-10 )"
 ],
 [
  "Short recordings · Simulation",
  "simulation.html#short",
  ">Short recordings # Copy preview = model.simulate(trials= 2 , frames= 30 , warmup_ms= 1000 ) Use this call to check shapes and plotting. Short recordings sample a different amount of activity and are unsuitable for reproducing the full example scores."
 ],
 [
  "Troubleshooting · Simulation",
  "simulation.html#trouble",
  ">Troubleshooting # For invalid recording durations, make sure that both tr_ms and warmup_ms are integer multiples of step_ms . Use at least three frames. If a physical-range warning occurs, inspect the fitted state and the integration step before interpreting the output. If a CUDA build fails, check that nvcc and the host compiler match the installed toolkit. The portable route is available on CPU. Disable progress output in scripts by passing progress=False separately to fit and simulate."
 ],
 [
  "Method · Mathematical background",
  "method.html",
  "StaBLER predicts functional connectivity from the covariance of small fluctuations around a resting equilibrium. This section describes the calculation and the assumptions behind it."
 ],
 [
  "A resting circuit · Method",
  "method.html#circuit",
  ">A resting circuit # Each cortical region has an excitatory and an inhibitory population. Excitatory activity travels along the structural scaffold. Local inhibition regulates the response to incoming activity. Around a fixed point, the Jacobian A describes how small departures evolve. The vascular variables transform fluctuations in excitation into a BOLD signal. FC measures how strongly the regional BOLD signals fluctuate together."
 ],
 [
  "Block-Lyapunov reduction · Method",
  "method.html#lyapunov",
  ">Block-Lyapunov reduction # For a stable linearized neural system driven by noise with covariance Q, its stationary covariance P solves AP + PAᵀ + Q = 0 Neural activity drives the vascular response in one direction. We solve for the neural covariance first, then evaluate the vascular filter using shifted linear systems. This block elimination preserves the covariance of the linearized system. Normalizing the BOLD covariance by the regional standard deviations yields analytical FC."
 ],
 [
  "Adjoint implicit differentiation · Method",
  "method.html#adjoint",
  ">Adjoint implicit differentiation # The loss combines a mismatch in FC correlation with differences in mean and spread. If B denotes its symmetric derivative with respect to the neural covariance, the adjoint Y satisfies AᵀY + YA + B = 0 The covariance contribution to the drift gradient is 2YP. The vascular calculations also contribute direct derivatives. At fixed resolution, estimating additional connections leaves the sizes of the covariance and adjoint equations unchanged. The implementation caches matrix powers for reuse and avoids reversing the iterations of the covariance solver."
 ],
 [
  "Eigenmode reparameterization · Method",
  "method.html#mode",
  ">Eigenmode reparameterization # We prescribe a positive spatial profile and a decay rate ρ. Combining the fixed-point and eigenvector equations determines the inhibitory feedback and background drive. Under the model’s sign conditions, the prescribed mode governs the slowest local recovery. The lower bound on ρ is a local constraint. A nonlinear trajectory subject to sustained noise can still travel away from the resting state. This is why the simulation is evaluated independently."
 ],
 [
  "Further reading · Method",
  "method.html#reading",
  ">Further reading # Deco et al. (2014) describe feedback inhibition in whole-brain dynamics. Demirtaş et al. (2019) use analytical FC to fit cortical heterogeneity. Kao and Hennequin (2020) derive gradients for matrix equations."
 ],
 [
  "API reference · API reference",
  "reference.html",
  "The public interface consists of two functions and the Model class. Import the package with import stabler."
 ],
 [
  "Functions · API reference",
  "reference.html#functions",
  ">Functions # Function Description stabler.example() Load the Glasser360 example matrices. stabler.fit(sc, fc, …) Estimate the parameters of a cortical circuit."
 ],
 [
  "Classes and methods · API reference",
  "reference.html#classes",
  ">Classes and methods # Object Description stabler.Model The model returned by fit. Model.predict() Calculate analytical FC as a PyTorch tensor. Model.simulate(…) Simulate BOLD signals and average the trial FCs."
 ],
 [
  "stabler.example · stabler.example",
  "example.html",
  "Return the Glasser360 structural and functional connectivity matrices."
 ],
 [
  "Returns · stabler.example",
  "example.html#returns",
  ">Returns # sc ndarray of shape (360, 360) Normalized structural matrix with receiving areas on rows and sending areas on columns. fc ndarray of shape (360, 360) Empirical group FC in the same regional order."
 ],
 [
  "Notes · stabler.example",
  "example.html#notes",
  ">Notes # The first 180 parcels belong to the left hemisphere. The following 180 belong to the right. Each call loads independent arrays. For details, see example provenance ."
 ],
 [
  "Examples · stabler.example",
  "example.html#examples",
  ">Examples # Copy import stabler sc, fc = stabler.example() print(sc.shape, fc.shape) # (360, 360) (360, 360)"
 ],
 [
  "stabler.fit · stabler.fit",
  "fit.html",
  "Fit a whole-brain circuit to a target functional connectivity matrix."
 ],
 [
  "Parameters · stabler.fit",
  "fit.html#parameters",
  ">Parameters # sc array_like of shape (N, N) Nonnegative structural weights. Set the diagonal to zero. Each row must have positive sum. Entry (i, j) denotes the weight from j to i. fc array_like of shape (N, N) Symmetric target FC, with finite entries between −1 and 1. The upper triangle excluding the diagonal must have nonzero variance. N must be at least 3. infer_sc bool, optional If True, estimate the relative strengths of existing projections. The default is False. epochs int, optional Number of Adam updates. The default is 200. The initial state is evaluated at epoch zero. hemispheres {1, 2}, optional Number of contiguous groups of equal size. A separate gain is fitted for each group. The default is 1. device str or torch.device, optional Use a specified device, for example \"cpu\" or \"cuda:0\" . By default, use CUDA when available and CPU otherwise. seed int, optional Initialization seed in [0, 2⁶³). Changing the seed affects the initial state only when jitter is nonzero. initial dict, optional Positive initial values in linear units. See the initialization keys below. jitter float or dict, optional Relative standard deviation of Gaussian perturbations in [0, 1). A scalar applies to all active coordinates. A dictionary applies only to the specified keys. The default is 0. local_lr float, optional Initial learning rate for gains, local coupling, mode profile and decay rate. Default 0.01. noise_lr float, optional Initial learning rate for noise amplitudes. Default 0.1. edge_lr float, optional Initial learning rate for supported projections when infer_sc is True. Default 0.1. floor float, optional Lower bound for the decay rate in inverse seconds. Must be positive and at most 0.3. Default 0.01. progress bool, optional Display progress on an interactive terminal. Default True."
 ],
 [
  "Returns · stabler.fit",
  "fit.html#returns",
  ">Returns # model Model The circuit at the lowest unrounded training loss, including the initial state among the candidates."
 ],
 [
  "Raises · stabler.fit",
  "fit.html#raises",
  ">Raises # ValueError If inputs are inconsistent, an initial value is invalid or a perturbed value is nonpositive. ArithmeticError If the numerical or local stability checks fail."
 ],
 [
  "Notes · stabler.fit",
  "fit.html#notes",
  ">Notes # The following keys can be used in initial and jitter . H is the number of hemispheric groups. Initial values must broadcast to the indicated shape. Supply weights in linear units even for keys with a log prefix. Key Shape Default gain (H,) 0.5 per group wee, wei (N,) 1 per region profile (N,) Uniform positive profile decay scalar 0.3 per second log_sigma (H, 2, N/H) Relative amplitude proportional to the square root of incoming strength log_weight (N, N) Unit multipliers on supported projections, Infer SC only"
 ],
 [
  "Examples · stabler.fit",
  "fit.html#examples",
  ">Examples # Copy import stabler sc, fc = stabler.example() model = stabler.fit(sc, fc, hemispheres= 2 , infer_sc= True , initial={ \"gain\" : [ 0.5 , 0.55 ]}, jitter={ \"wee\" : 0.05 }, seed= 42 ) print(model.best_epoch)"
 ],
 [
  "stabler.Model · stabler.Model",
  "model.html",
  "A fitted whole-brain circuit. Use stabler.fit to construct a model."
 ],
 [
  "Attributes · stabler.Model",
  "model.html#attributes",
  ">Attributes # analytical_fc ndarray of shape (N, N) Analytical FC calculated at the current coordinates. empirical_fc ndarray of shape (N, N) Copy of the supplied FC. parameters dict NumPy copies of gain, rho, mode, wee, wei, wie, drive, sigma_e, sigma_i and normalized sc. best_epoch int Index of the minimum training loss. Zero denotes the initial state. history dict NumPy arrays with one entry per evaluation, including the initial state. Keys include loss, r, mean, sd, mse and decay. coordinates dict Mutable internal log coordinates as tensors. Changes affect subsequent predictions. device torch.device Device on which the circuit is evaluated."
 ],
 [
  "Methods · stabler.Model",
  "model.html#methods",
  ">Methods # Method Description predict() Return analytical FC as a PyTorch tensor. point() Return the physical state, recovered parameters, mode, decay rate, stability margins and neural drift. simulate() Estimate FC from simulated BOLD signals."
 ],
 [
  "Model.predict() · stabler.Model",
  "model.html#predict",
  ">Model.predict() # Returns an N × N tensor. To calculate derivatives, enable gradients on the coordinates of interest before calling this method."
 ],
 [
  "Examples · stabler.Model",
  "model.html#examples",
  ">Examples # Copy import stabler sc, fc = stabler.example() model = stabler.fit(sc, fc, hemispheres= 2 ) weights = model.coordinates[ \"wee\" ] weights.requires_grad_() model.predict()[ 0 , 1 ].backward() print(weights.grad.shape) # torch.Size([1, 360]) This derivative is with respect to log recurrent excitation. For physical values use model.parameters[\"wee\"] ."
 ],
 [
  "Model.simulate · Model.simulate",
  "simulate.html",
  "Estimate functional connectivity from nonlinear simulations of a fitted circuit."
 ],
 [
  "Parameters · Model.simulate",
  "simulate.html#parameters",
  ">Parameters # trials int, optional Number of independent trajectories, at least 1. Default 20. frames int, optional Number of retained frames per trajectory, at least 3. Default 1200. warmup_ms int, optional Duration discarded before sampling, in milliseconds. Default 120000. tr_ms int, optional Interval between BOLD frames, in milliseconds. Default 720. step_ms int, optional Integration step in milliseconds. A positive divisor of both warmup_ms and tr_ms. Default 1. seed int, optional Random seed for the simulation in [0, 2⁶³). Independent of the initialization seed. Default 1. progress bool, optional Show progress on interactive terminals. Default True. return_bold bool, optional If True, return the BOLD time series in addition to FC. Default False."
 ],
 [
  "Returns · Model.simulate",
  "simulate.html#returns",
  ">Returns # fc ndarray of shape (N, N) Arithmetic mean of the within-trial Pearson correlation matrices. bold ndarray of shape (trials, frames, N) Returned only when return_bold is True. The first sample occurs one sampling interval after the warm-up."
 ],
 [
  "Notes · Model.simulate",
  "simulate.html#notes",
  ">Notes # CPU and CUDA use different random streams. For the recording protocol and verification of trial averaging, see Simulating BOLD signals ."
 ],
 [
  "Examples · Model.simulate",
  "simulate.html#examples",
  ">Examples # Copy import stabler sc, fc = stabler.example() model = stabler.fit(sc, fc, hemispheres= 2 , infer_sc= True ) simulated, bold = model.simulate(seed= 1 , return_bold= True ) print(bold.shape) # (20, 1200, 360)"
 ]
];