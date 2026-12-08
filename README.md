Vignette on using Bayesian neural networks to predict diabetes progression and quantify predictive uncertainty; created as a class project for PSTAT197A in Fall 2026.

## Contributors

- Joyce Shu
- Laiyee Ke
- Sou Hamura
- Lucas Canez
- Felix Ngo

## Vignette Abstract

This vignette explores the use of Bayesian neural networks (BNNs) to predict diabetes progression and quantify predictive uncertainty using the diabetes dataset from scikit-learn. The dataset contains baseline measurements from 442 patients, including 10 numerical features, and a continuous measure of disease progression one year after baseline. We use 353 observations for training and 89 for testing. Its relatively small sample size makes it useful for demonstrating how Bayesian methods account for uncertainty in model predictions.

The notebooks begin with a deterministic neural network and then compare variational inference (VI), Hamiltonian Monte Carlo (HMC), and random-walk Metropolis–Hastings methods for estimating uncertainty in neural network weights. In the VI and HMC comparison, the models achieve test root mean squared errors (RMSE) of 0.727 and 0.707, respectively, on the standardized target. The separate Metropolis–Hastings example demonstrates the importance of accounting for observation noise: 95% predictive interval coverage on the test set increases from 32.6% when considering weight uncertainty alone to 94.4% when observation noise is included.

## Repository contents

<<<<<<< HEAD
- `scripts/drafts/` contains the three Jupyter notebooks. Each loads the example data directly from scikit-learn.
  - [BNN-MCMC-Demo.ipynb](scripts/drafts/BNN-MCMC-Demo.ipynb) compares HMC and variational inference using test error, interval coverage, and predictive checks. It also reports HMC diagnostics, including acceptance rate, effective sample size, and split R-hat.
  - [MHMC-Hamiltonian.ipynb](scripts/drafts/MHMC-Hamiltonian.ipynb) implements random-walk Metropolis–Hastings in NumPy and evaluates intervals with and without Gaussian observation noise.
- `scripts/`
  - [BNN-Demo.ipynb](scripts/BNN-Demo.ipynb) is the final notebook that combines HMC, VI, and MH as a full demonstrative walk through. 
- [requirements.txt](requirements.txt) in the repository root lists the original Python dependency pins.
=======
- [`scripts/BNN-Demo.ipynb`](scripts/BNN-Demo.ipynb) is the primary vignette. It teaches Bayesian neural networks on the scikit-learn diabetes dataset, comparing variational inference, Hamiltonian Monte Carlo (HMC), and random-walk Metropolis–Hastings (MH). The comparison uses test error, interval coverage, prior and posterior predictive checks, PIT-ECDFs, and MCMC diagnostics (acceptance rate, effective sample size, split R-hat).
- [`scripts/master_script.py`](scripts/master_script.py) is the line-annotated script that replicates the results in the vignette end-to-end.
- [`requirements.txt`](requirements.txt) lists the Python dependency pins.
>>>>>>> 79beb2aaba8b0185af6e6affdf78d7da5816709c

## Reference list

- Blundell, C., Cornebise, J., Kavukcuoglu, K., & Wierstra, D. (2015). A variational approach to learning distributions over neural network weights. [Weight Uncertainty in Neural Network](https://proceedings.mlr.press/v37/blundell15.html)
- Neal, R. M. (2011). An introduction to Hamiltonian Monte Carlo. [MCMC Using Hamiltonian Dynamics](https://arxiv.org/abs/1206.1901)
- Hastings, W. K. (1970). The original generalization of the Metropolis sampling algorithm. [Monte Carlo Sampling Methods Using Markov Chains and Their Applications](https://doi.org/10.1093/biomet/57.1.97)
- scikit-learn. Dataset features, target, and loading instructions. [Diabetes dataset documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html)

## Usage

1. Use a Python 3.11 environment with the notebook dependencies, including compatible versions of TensorFlow, TensorFlow Probability, and legacy Keras (`tf-keras`).
2. Open the notebooks in VS Code or Jupyter. Start with `BNN-diabetes-toy.ipynb` and run each notebook from the top in a fresh kernel.

## Contributing

Create a branch and open a pull request describing what changed and which notebooks you reran. If you update model results, include the evaluation metrics and any environment changes needed to reproduce them.
