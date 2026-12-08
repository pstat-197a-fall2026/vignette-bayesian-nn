Vignette on using Bayesian neural networks to predict diabetes progression and quantify predictive uncertainty; created as a class project for PSTAT197A in Fall 2026.

## Contributors

- Joyce Shu
- Laiyee Ke
- Sou Hamura
- Lucas Canez
- Felix Ngo

## Vignette Abstract

This vignette uses ten baseline features from 442 patients in scikit-learn’s diabetes dataset to predict a continuous measure of disease progression one year later. The notebooks start with a deterministic neural network and use variational inference, Hamiltonian Monte Carlo (HMC), and random-walk Metropolis–Hastings to estimate uncertainty in network weights. In the saved HMC and variational inference comparison, test root mean squared error was 0.707 and 0.727, respectively, on the standardized target. In the separate Metropolis–Hastings example, 95% interval coverage on the test set rose from 32.6% for intervals based on weight uncertainty alone to 94.4% when the model included observation noise.

## Example Dataset: Diabetes Progression

### Dataset Overview

This project uses the **Diabetes dataset** included in Python's `scikit-learn` library. The dataset contains baseline measurements from 442 diabetes patients and a quantitative measure of disease progression one year after baseline. We use it as a regression example to demonstrate Bayesian neural networks and compare methods for estimating posterior distributions and predictive uncertainty.

### Dataset Characteristics

| Characteristic | Description |
|---|---|
| Source | `sklearn.datasets.load_diabetes()` |
| Observations | 442 patients |
| Predictors | 10 numerical features |
| Response | Continuous measure of disease progression one year after baseline |
| Missing values | None |
| Training observations | 353 |
| Testing observations | 89 |

The 10 predictor variables are:

- `age`: Age
- `sex`: Sex
- `bmi`: Body mass index
- `bp`: Average blood pressure
- `s1`–`s6`: Six blood serum measurements

The response variable, `target`, represents a quantitative measure of disease progression one year after the baseline measurements. Because the outcome is continuous, this is a **regression task**, not a classification task.

The predictor variables in the scikit-learn version of the dataset have already been mean-centered and scaled. They are not expressed in their original measurement units.

### Why This Dataset?

The dataset is useful for illustrating Bayesian neural networks for several reasons:

- **Small sample size:** With 442 observations, it provides a manageable example for demonstrating Monte Carlo methods and examining predictive uncertainty.
- **Straightforward preprocessing:** The dataset contains no missing values, and its predictors are already standardized.
- **Continuous outcome:** Disease progression provides a regression target that allows us to compare predicted values with observed outcomes.
- **Uncertainty estimation:** We can examine not only how accurately each model predicts disease progression, but also how uncertain those predictions are.

### Use in This Project

The data are divided into 353 training observations and 89 testing observations. Models are fitted using the training data, and their predictive performance and uncertainty are evaluated on the held-out test set. Performance is assessed using test RMSE and predictive interval coverage, alongside posterior and predictive diagnostic checks.

### Data Access

A copy of the dataset is provided in `data/diabetes.csv`. The original dataset can also be loaded directly through `sklearn.datasets.load_diabetes()`.

**Original source:** [Scikit-learn Diabetes Dataset Documentation](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset)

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
