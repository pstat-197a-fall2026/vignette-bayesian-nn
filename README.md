Vignette on using Bayesian neural networks to predict diabetes progression and quantify predictive uncertainty; created as a class project for PSTAT197A in Fall 2025.

## Contributors

- Joyce Shu
- Laiyee Ke
- Sou Hamura
- Lucas Canez
- Felix Ngo

## Vignette abstract

This vignette uses ten baseline features from 442 patients in scikit-learn’s diabetes dataset to predict a continuous measure of disease progression one year later. The notebooks start with a deterministic neural network and use variational inference, Hamiltonian Monte Carlo (HMC), and random-walk Metropolis–Hastings to estimate uncertainty in network weights. In the saved HMC and variational inference comparison, test root mean squared error was 0.707 and 0.727, respectively, on the standardized target. In the separate Metropolis–Hastings example, 95% interval coverage on the test set rose from 32.6% for intervals based on weight uncertainty alone to 94.4% when the model included observation noise.

## Repository contents

- `scripts/drafts/` contains the three Jupyter notebooks. Each loads the example data directly from scikit-learn.
  - [BNN-diabetes-toy.ipynb](scripts/drafts/BNN-diabetes-toy.ipynb) fits the baseline, checks residuals, and uses variational inference to explore weight uncertainty and a probabilistic output layer.
  - [BNN-MCMC-Demo.ipynb](scripts/drafts/BNN-MCMC-Demo.ipynb) compares HMC and variational inference using test error, interval coverage, and predictive checks. It also reports HMC diagnostics, including acceptance rate, effective sample size, and split R-hat.
  - [MHMC-Hamiltonian.ipynb](scripts/drafts/MHMC-Hamiltonian.ipynb) implements random-walk Metropolis–Hastings in NumPy and evaluates intervals with and without Gaussian observation noise.
- [requirements.txt](requirements.txt) in the repository root lists the original Python dependency pins.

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
