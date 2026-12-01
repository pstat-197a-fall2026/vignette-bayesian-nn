Vignette on using Bayesian neural networks to predict diabetes progression and quantify predictive uncertainty, created as a class project for PSTAT197A in Fall 2025.

## Contributors

- Joyce Shu
- Laiyee Ke
- Sou Hamura
- Lucas Canez
- Felix Ngo

## Vignette abstract

This vignette uses scikit-learn’s diabetes dataset to predict a continuous measure of disease progression one year after baseline from ten baseline features. The draft notebooks fit a deterministic neural network as a baseline, use variational inference to estimate uncertainty in network weights, and illustrate how a probabilistic output layer can also model observation noise. The regression notebook reports test root mean squared error and interval coverage, while the Hamiltonian Monte Carlo (HMC) notebook samples network weights and reports sampler diagnostics such as acceptance rate and effective sample size.

## Repository contents

- [`scripts/drafts/BNN-diabetes-toy.ipynb`](scripts/drafts/BNN-diabetes-toy.ipynb) contains the baseline regression model, residual plots, and variational Bayesian models with point and probabilistic outputs.
- [`scripts/drafts/BNN-MCMC-Demo.ipynb`](scripts/drafts/BNN-MCMC-Demo.ipynb) introduces variational inference, then defines a Gaussian likelihood and weight prior for HMC and examines the resulting samples.
- [`requirements.txt`](requirements.txt) lists the project’s pinned Python dependencies. Both notebooks load the example data through `sklearn.datasets.load_diabetes`.

## Reference list

- Blundell, C., Cornebise, J., Kavukcuoglu, K., & Wierstra, D. (2015). [Weight Uncertainty in Neural Network](https://proceedings.mlr.press/v37/blundell15.html). Proceedings of the 32nd International Conference on Machine Learning.
- TensorFlow Probability. [HamiltonianMonteCarlo API documentation](https://www.tensorflow.org/probability/api_docs/python/tfp/mcmc/HamiltonianMonteCarlo).
- scikit-learn. [Diabetes dataset documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html).

## Usage

1. Create and activate a Python virtual environment. The saved HMC notebook records Python 3.11.9.
2. From the repository root, install the listed dependencies and the additional packages imported by the notebooks. Choose a `tf-keras` release compatible with your TensorFlow installation.

   ```sh
   python -m pip install -r requirements.txt
   python -m pip install notebook matplotlib scipy tf-keras
   python -m notebook
   ```

3. Open `BNN-diabetes-toy.ipynb` first for the baseline and variational models, then open `BNN-MCMC-Demo.ipynb` for posterior sampling. Run each notebook from the top in a fresh kernel so its legacy Keras setting takes effect before TensorFlow is imported.
4. Treat both notebooks as drafts. The diabetes notebook has saved errors in variational model cells and references undefined variables in its final comparison. The HMC notebook’s final prediction cell is unfinished, so its worked example ends with posterior samples and sampler diagnostics.

## Contributing

Create a branch, make your changes, and open a pull request describing what changed and which notebook cells you reran. If you update model results, include the evaluation metric and any dependency changes needed to reproduce them.
