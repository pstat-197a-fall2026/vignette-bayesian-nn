# Bayesian neural networks for predicting diabetes progression

PSTAT 197A capstone vignette working write-up

Contributors listed in the repository: Joyce Shu, Laiyee Ke, Sou Hamura, Lucas Canez, and Felix Ngo.

This write-up covers the notebooks at commit [`767724e`](https://github.com/pstat-197a-fall2026/vignette-bayesian-nn/commit/767724e96fe53141e770be9206da2094c50abfed). The implementation and results sections can be used as a report draft. The presentation section gives the team several ways to turn the same material into slides.

## Contents

- [Project goal and current scope](#project-goal-and-current-scope)
- [Dataset and end-to-end workflow](#dataset-and-end-to-end-workflow)
- [Neural networks and Bayesian inference](#neural-networks-and-bayesian-inference)
- [Notebook 1 — the diabetes toy experiment](#notebook-1--the-diabetes-toy-experiment)
- [Notebook 2 — variational inference and HMC](#notebook-2--variational-inference-and-hmc)
- [Notebook 3 — the Metropolis–Hastings draft](#notebook-3--the-metropolishastings-draft)
- [Evaluation and results](#evaluation-and-results)
- [Debugging and reproducibility](#debugging-and-reproducibility)
- [Limitations and next steps](#limitations-and-next-steps)
- [Presentation material](#presentation-material)
- [Quick glossary](#quick-glossary)

## Project goal and current scope

Two models can predict the same progression score while expressing very different levels of uncertainty. For example, two predictions of 150 could come with ranges of 140–160 and 90–210. The average prediction tells us where each model expects the score to land. The range tells us how much variation each model allows.

The original proposal was to give capstone students a hands-on vignette on Bayesian neural networks for **healthcare classification** using TensorFlow and Keras. The team wanted to show how to choose and justify priors, obtain draws representing a posterior, use those draws to make predictions, and evaluate prediction quality and uncertainty. The proposal called for a small dataset and a shallow network to keep repeated sampling manageable.

The current notebooks implement **regression on a continuous diabetes progression score**. Scikit-learn supplies a quantitative measure of disease progression one year after baseline. A diagnosis classifier would need class labels and a classification likelihood. The regression notebooks demonstrate the core Bayesian workflow and give the team concrete outputs to present. Binary classification remains a possible extension. [Repository README](README.md) · [Scikit-learn diabetes dataset](https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.load_diabetes.html)

### What each file contributes

| File | What it does | What it contributes to the vignette |
| --- | --- | --- |
| [`BNN-diabetes-toy.ipynb`](scripts/drafts/BNN-diabetes-toy.ipynb) | Fits a standard neural network, Bayesian networks with uncertainty over hidden-layer weights, and a Bayesian network with a probabilistic outcome. | Establishes a baseline and illustrates the difference between uncertainty about the model’s mean prediction and variability in an observed outcome. |
| [`BNN-MCMC-Demo.ipynb`](scripts/drafts/BNN-MCMC-Demo.ipynb) | Implements variational inference (VI) and Hamiltonian Monte Carlo (HMC), checks the HMC chains, and compares predictive summaries. | Shows how to go from a prior and likelihood to posterior draws, and from those draws to point predictions and prediction intervals. |
| [`MHMC-Hamiltonian.ipynb`](scripts/drafts/MHMC-Hamiltonian.ipynb) | Implements a small NumPy network’s forward pass and outlines a random-walk Metropolis–Hastings sampler. | Offers a simpler proposal mechanism to explain alongside HMC. The sampling loop and numerical comparison are pending. |
| [`README.md`](README.md), [`requirements.txt`](requirements.txt), and [`.gitignore`](.gitignore) | Describe the project, list dependencies, and exclude the team’s local environment. | Give the starting point for setup. The verified environment is recorded below because the dependency list currently leaves out packages the notebooks import. |

The notebooks are independent to run. Each loads the diabetes data itself. The MCMC demo reuses ideas from the toy experiment and fits its own models in its own kernel. It can be run directly.

## Dataset and end-to-end workflow

- **Rows and columns.** There are 442 patient rows, ten feature columns, and one target column after loading into pandas. The features are age, sex, body mass index, average blood pressure, and six blood serum measures. The exploratory notebook prints the shape `(442, 11)` and shows zero missing values in those columns. [Scikit-learn diabetes dataset](https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.load_diabetes.html) · [Dataset inspection](scripts/drafts/MHMC-Hamiltonian.ipynb)
- **Training and test split.** The toy notebook and MCMC demo use `train_test_split(test_size=0.2, random_state=11242026)`, giving 353 training rows and 89 test rows. The seed makes the split repeatable. The test features are used to produce predictions, and the observed test targets are used to score them. Both notebooks also pass those test rows as Keras validation data during training. [Toy notebook](scripts/drafts/BNN-diabetes-toy.ipynb) · [MCMC demo](scripts/drafts/BNN-MCMC-Demo.ipynb)
- **Scaling.** The toy notebook uses the loader’s default feature scaling. The MCMC demo loads the unscaled features and standardizes each column explicitly. Both standardize the target using its mean and standard deviation. When the toy notebook prints examples on the original score scale, it reverses the transformation with `prediction * y_std + y_m`. RMSE in the main result tables is on the **standardized target scale**. The current order of preprocessing and splitting is discussed under limitations. [Toy notebook](scripts/drafts/BNN-diabetes-toy.ipynb) · [MCMC demo](scripts/drafts/BNN-MCMC-Demo.ipynb)
- **Model inputs.** Pandas holds the data table. The Keras code turns batches of 32 rows into tensors using `tf.data.Dataset`. The HMC section combines features into a matrix and uses `float64` for the sampling calculations. [Toy notebook](scripts/drafts/BNN-diabetes-toy.ipynb) · [MCMC demo](scripts/drafts/BNN-MCMC-Demo.ipynb)

```text
Patient features and observed progression scores
                  |
             Train/test split in the drafts
                  |
       Training features and scores fit the models
                  |
       +----------+-----------------------------+
       |                                        |
Standard network                         Bayesian network
one fitted set of weights                many plausible sets of weights
       |                                        |
Predict a score on test features         Predict repeatedly on the same test features
       |                                        |
       |                                 Average predictions for a point estimate
       |                                 Simulate outcomes for a prediction interval
       +-------------------+--------------------+
                           |
       Compare with observed test scores using RMSE and, where applicable,
                       coverage and interval width
```

## Neural networks and Bayesian inference

### What the neural network learns

A **feature** is an input measurement, such as BMI. A **target** is what we want to predict, here the progression score. A neural network takes a weighted combination of the input features, adds a **bias**, and sends the result through an **activation** such as sigmoid or ReLU. A **hidden layer** contains units that perform these calculations before the output layer combines their results. Running those calculations for a row is a **forward pass**.

A loss measures how well a prediction agrees with the observed score. An optimizer adjusts trainable parameters to reduce the loss. For the standard regression network, the result is one fitted set of weights and biases. Given that set, the network returns one score for a patient. [Keras example on probabilistic Bayesian neural networks](https://keras.io/examples/keras_recipes/bayesian_neural_networks/)

### Where the Bayesian part enters

Let $\theta$ stand for the weights and biases treated as unknown. Let $X$ be the training inputs and $y$ their observed outcomes.

| Term | Question it answers | Example from the project |
| --- | --- | --- |
| **Prior** | Which parameter values are plausible before the training outcomes are used? | Independent standard Normal distributions for the weights and biases treated as random. |
| **Likelihood** | If these were the parameters, how plausible would the observed scores be? | The HMC model assumes a Normal outcome centered at the network’s predicted mean, with fixed noise variance. |
| **Posterior** | Which parameters are plausible after taking the data into account? | The updated distribution that HMC explores and that VI approximates for its own model. |

Bayes’ rule gives the relative weight assigned to possible parameter settings:

$$
p(\theta\mid X,y) \propto p(y\mid X,\theta)\,p(\theta).
$$

A standard Normal prior has mean zero and standard deviation one. Zero centers the distribution without favoring a positive or negative sign. The standard deviation controls how much probability it puts on large weights. The toy notebook discusses judging a weight prior by the predictions it implies. A **prior predictive check** would draw weights before fitting, run them on representative feature values, and see whether their implied scores are on a plausible scale. The current implementation uses a fixed standard Normal prior. A systematic comparison of prior scales is a follow-up. [Prior discussion and implementation](scripts/drafts/BNN-diabetes-toy.ipynb) · [TensorFlow Probability `DenseVariational`](https://www.tensorflow.org/probability/api_docs/python/tfp/layers/DenseVariational)

### From plausible weights to a prediction interval

For one test patient, draw a set of plausible weights and run the network to get an expected score. Repeat for many weight draws. The average expected score is the **point prediction**. The spread of those expected scores describes **epistemic uncertainty**, or uncertainty about what the model has learned. More informative training data can help reduce it.

Even with one network fixed, an observed outcome can vary around that network’s expected score. This is **aleatoric uncertainty**, or outcome variability under the model. To simulate an actual outcome, each posterior draw supplies a mean and an outcome distribution around that mean. Repeat this simulation, then use percentiles of the simulated outcomes to get a prediction interval. [Keras uncertainty example](https://keras.io/examples/keras_recipes/bayesian_neural_networks/) · [Posterior predictive implementation](scripts/drafts/BNN-MCMC-Demo.ipynb)

For a regression model with conditional mean $\mu_\theta(x_*)$ and conditional variance $\sigma_\theta^2(x_*)$, the total predictive variance reflects both sources:

$$
\operatorname{Var}(Y_*\mid x_*,D)
= \operatorname{Var}_{\theta\mid D}\!\left[\mu_\theta(x_*)\right]
+ \mathbb{E}_{\theta\mid D}\!\left[\sigma_\theta^2(x_*)\right].
$$

Here $D$ is the training data and $x_*$ is the new patient’s feature vector. The first term describes disagreement between plausible networks. The second is the average outcome variance within a network. Quantiles of the simulated outcomes can express the shape of the resulting distribution even if it is a mixture of many different Normals.

## Notebook 1 — the diabetes toy experiment

This file builds up from a standard regression model to a Bayesian model with a probabilistic output. The architectures use two hidden layers of eight units, sigmoid activations, and input batch normalization. The Keras training helper uses RMSprop with learning rate `0.001`. Here an **epoch** means a pass through the selected training rows. [`BNN-diabetes-toy.ipynb`](scripts/drafts/BNN-diabetes-toy.ipynb)

| Experiment | Setup | What the output illustrates |
| --- | --- | --- |
| **Standard baseline** | `create_baseline_model()` uses ordinary dense hidden layers and one linear output. It trains for 100 epochs with mean squared error. | A reference point for prediction error. The notebook shows examples on both the standardized and original scales. |
| **Bayesian hidden layers, point output** | `create_bnn_model()` uses `DenseVariational` for hidden layers and an ordinary one-unit output. It trains the small and full variants for 500 epochs each with mean squared error and the layer’s KL penalty. | A single weight draw produces a point prediction. One hundred repeated calls produce a distribution of predicted means for each patient. |
| **Bayesian hidden layers, probabilistic output** | `create_probablistic_bnn_model()` feeds two values into `tfp.layers.IndependentNormal(1)`, yielding a conditional mean and positive scale. It trains for 1,000 epochs using negative log-likelihood and the layer’s KL penalty. | Each forward pass supplies an outcome distribution. Hidden-weight draws change that distribution while its scale models outcome variability within the draw. |

**The residual check.** After fitting the baseline, the notebook plots residuals, the differences between the observed and predicted scores. A histogram shows the shape of those errors. A Normal Q–Q plot compares their quantiles with the quantiles expected under a Normal distribution. This gives a visual check on a working likelihood assumption. It examines model errors, which is different from asking what distribution the raw target values follow. [Residual and model cells](scripts/drafts/BNN-diabetes-toy.ipynb)

**The training-size experiment.** The smaller model uses 106 rows, calculated as `int(442 * 0.24)`, which is about 30% of the 353 training rows. The full version uses all 353 training rows. This shows how to set up an experiment about data quantity, predictive error, and uncertainty. A single run can show a pattern on that split. Repeated fits would be needed to draw a general conclusion about how the interval widths change with training size. [Small and full training cells](scripts/drafts/BNN-diabetes-toy.ipynb)

**How the uncertainty is summarized.** For the weight-only network, `predictive_summary()` takes empirical quantiles of repeated mean predictions. Comparing these bands with actual scores is instructive because the bands represent only uncertainty in the mean. In the probabilistic experiment, the notebook reports a shortcut of average mean plus or minus `1.96` times the average conditional standard deviation. The average conditional standard deviation alone leaves out variation in the means across draws. The MCMC demo illustrates simulation of the outcome mixture directly. [Prediction summaries](scripts/drafts/BNN-diabetes-toy.ipynb) · [Probabilistic output layer](https://www.tensorflow.org/probability/api_docs/python/tfp/layers/IndependentNormal)

**Optional class example.** The toy notebook reviews Bayes’ rule with basketball shots. If a player makes 49 of 100 shots and the prior on the make probability is uniform, the posterior is $\operatorname{Beta}(50,52)$. This simple example has a posterior that can be written down directly. In the neural network, dozens of interacting parameters make sampling or approximation useful. [Bayesian review in the toy notebook](scripts/drafts/BNN-diabetes-toy.ipynb)

## Notebook 2 — variational inference and HMC

The MCMC demo compares two ways of obtaining plausible weight values and uses both to predict progression for the same test set. It uses one hidden layer of four units. Each method fits or samples from its own model. The result is a comparison of two predictive workflows with different outcome-noise assumptions. [`BNN-MCMC-Demo.ipynb`](scripts/drafts/BNN-MCMC-Demo.ipynb)

### Variational inference

**Variational inference**, or VI, replaces a difficult posterior with a fitted distribution $q_\phi(\theta)$. The notebook chooses a multivariate Normal for the hidden-layer weights and biases. `MultivariateNormalTriL` learns a mean vector and a triangular factor that represents their covariance. Covariance lets two weights vary together. This choice is flexible within the Normal family, whose shape bounds what the approximation can express.

Here is how the VI section works:

1. Set an independent standard Normal prior for the stochastic layer.
2. Draw plausible hidden-layer weights from the current approximation during training.
3. Evaluate how much probability density the resulting model assigns to the observed targets. The output layer learns a conditional Normal mean and scale.
4. Add a **KL divergence** penalty for the distance from the prior. The layer receives a weight of `1 / train_size` for this penalty. The fit balances explaining the data with departing from the prior.
5. After training, call the model 1,000 times on the test set and collect the conditional means and standard deviations.

The **evidence lower bound**, or ELBO, expresses the trade-off as expected log likelihood minus the KL divergence between the approximation and the prior. Maximizing the ELBO corresponds to minimizing its negative. VI learns the shape of the approximation through optimization. The implementation takes weight draws from that fitted approximation to produce predictions. [Project VI implementation](scripts/drafts/BNN-MCMC-Demo.ipynb) · [TensorFlow Probability variational layer](https://www.tensorflow.org/probability/api_docs/python/tfp/layers/DenseVariational) · [Blei, Kucukelbir, and McAuliffe, *Variational Inference: A Review for Statisticians*](https://arxiv.org/abs/1601.00670)

### Hamiltonian Monte Carlo

**Monte Carlo** means approximating a quantity using random draws, such as approximating a patient’s expected score by averaging predictions over many weight draws. **Markov chain Monte Carlo** generates a sequence in which the next state depends on the current state. In this project, the state is a vector containing a complete set of network weights and biases.

**Hamiltonian Monte Carlo** is an MCMC method that uses gradients of the log posterior to guide a proposed move. It draws a random momentum and uses a sequence of numerical **leapfrog steps** to generate a proposal. An accept-or-reject step corrects for numerical error. A rejected proposal keeps the previous state. TensorFlow Probability handles the gradient and transition calculations. [TensorFlow Probability HMC documentation](https://www.tensorflow.org/probability/api_docs/python/tfp/mcmc/HamiltonianMonteCarlo) · [Neal, *MCMC Using Hamiltonian Dynamics*](https://arxiv.org/abs/1206.1901)

#### What the code samples

The architecture is **10 inputs → 4 sigmoid hidden units → 1 linear output**. The first layer has $10\times4$ weights and four biases. The output layer has four weights and one bias. That gives **49 parameters** per draw. The Keras network supplies initial values. The TensorFlow function `bnn_forward_pass()` unpacks each proposed vector and computes predictions with those exact parameters.

The model uses independent standard Normal priors on the 49 parameters. For patient $i$, the likelihood is a Normal outcome centered at the network’s prediction $f_\theta(x_i)$, with fixed observation variance $\tau^2=0.6$ on the standardized scale:

$$
y_i \mid x_i,\theta \sim \mathcal{N}\!\left(f_\theta(x_i),\tau^2\right).
$$

The target for HMC is proportional to the product of the prior and likelihood. `joint_log_prob()` adds their logarithms. The normalizing constant of the posterior is common to all weight proposals, so the ratios and gradients needed for sampling can be computed from this unnormalized log density. [Forward pass, prior, and likelihood cells](scripts/drafts/BNN-MCMC-Demo.ipynb)

#### Sampling settings

| Setting | Value in the code | Role |
| --- | ---: | --- |
| Chains | 4 | Multiple runs initialized from different starting weights. |
| Warm-up per chain | 500 | Allows initial settling and step-size tuning before keeping draws. |
| Adaptation steps | 400 | Tunes step size during the first 80% of warm-up. |
| Initial step size | 0.01 | Starting size for the numerical dynamics steps. |
| Leapfrog steps per proposal | 10 | Number of gradient-guided steps used to form a candidate. |
| Retained draws per chain | 10,000 | Gives 40,000 stored draws before accounting for their dependence. |
| Sample array | `(10000, 4, 49)` | Draws × chains × parameters. |

One explanatory Markdown cell still says one chain. The executable code and verified sample shape show four. The first prediction cell computes one test patient’s expected score for each draw so the notebook can plot its trace. The next cell evaluates all 89 test patients for every draw. Its array is shaped `(10000, 4, 89)`. [Sampling and prediction cells](scripts/drafts/BNN-MCMC-Demo.ipynb)

#### What the diagnostics mean

| Diagnostic | What the notebook examines | How to read it |
| --- | --- | --- |
| **Trace plots** | The log joint density and the first test patient’s predicted mean over successive draws. | Look for chains repeatedly moving through similar ranges. A trace describes the behavior of the quantity plotted. |
| **Acceptance rate** | Fraction of proposals accepted across the stored transitions. | Helps assess whether the sampler is tuned reasonably. Tiny accepted steps can still yield slow exploration. |
| **Effective sample size (ESS)** | Estimates for the predicted means of the test patients, summarized by the minimum and median. | Approximates how many independent draws would yield similar Monte Carlo precision for the quantity. Correlated draws can provide much less information than the raw draw count suggests. |
| **Split R-hat** | The log joint density and test predictions. The prediction column reports an average across patients. | Values near one suggest agreement between the chains for the quantity checked. A global average can hide a poorly behaving individual quantity. |

The saved output shows a **75.545% acceptance rate**, a minimum prediction ESS of about **2,953**, median ESS of about **6,101**, and reported R-hat values of **1.001** for the log joint density and average prediction R-hat. These are diagnostics for that saved run and those quantities. A later full run with the fixed source also completed, with the expected sample dimensions and finite predictive summaries. [Notebook diagnostics](scripts/drafts/BNN-MCMC-Demo.ipynb) · [TensorFlow Probability ESS](https://www.tensorflow.org/probability/api_docs/python/tfp/mcmc/effective_sample_size) · [TensorFlow Probability R-hat](https://www.tensorflow.org/probability/api_docs/python/tfp/mcmc/potential_scale_reduction)

## Notebook 3 — the Metropolis–Hastings draft

`MHMC-Hamiltonian.ipynb` loads the diabetes dataset and checks its shape, data types, and missing values. It defines `unpack_params()` to turn one parameter vector into layer weights and biases. Its `forward_pass()` uses NumPy and a single ReLU hidden layer. ReLU leaves positive activations as they are and maps negative values to zero. That code establishes what one proposed set of weights would predict. [`MHMC-Hamiltonian.ipynb`](scripts/drafts/MHMC-Hamiltonian.ipynb)

The final notes describe **random-walk Metropolis–Hastings**:

1. Start with a current set of weights.
2. Add Gaussian noise to propose new weights.
3. Compute the difference in log posterior density between proposed and current weights.
4. Accept a higher-density proposal. For a lower-density proposal with log difference $\Delta$, accept with probability $e^\Delta$. Equivalently, draw $u$ uniformly between zero and one and test $\log u<\Delta$. The draft notes currently compare $u$ directly with the log difference. The probability and log forms use different scales.
5. Keep the current weights when a move is rejected. After warm-up, keep a sequence of states for predictive calculations.

Random-walk Metropolis–Hastings proposes moves from local noise. HMC spends additional computation on gradients to construct more informed moves. This gives the team a teaching comparison between the cost per move and how effectively a sampler explores plausible weights. The notebook currently contains the network and the plan. A fair numerical comparison would use the same model, prior, data split, and outcome likelihood for both samplers, then compare trace plots, ESS per unit of time, and prediction summaries. The existing draft uses a different hidden activation from the HMC demo, which would need to be aligned if the goal were to isolate the sampler. [Draft sampler notes](scripts/drafts/MHMC-Hamiltonian.ipynb) · [TensorFlow Probability random-walk Metropolis](https://www.tensorflow.org/probability/api_docs/python/tfp/mcmc/RandomWalkMetropolis)

## Evaluation and results

### Turning the draws into scores

For each test patient, the MCMC demo flattens the four chains into a collection of predictive means. For HMC, it adds Normal outcome noise using the fixed variance from the likelihood. For VI, the learned output distribution supplies a conditional mean and scale for each draw. `predictive_summary()` computes a mean prediction and summarizes the spread of the simulated outcomes. The notebook assesses the following quantities. [Predictive summary and comparison cells](scripts/drafts/BNN-MCMC-Demo.ipynb)

| Measure | What it answers | Interpretation |
| --- | --- | --- |
| **RMSE** | How far were the mean predictions from the observed scores? | Square the individual errors, average them, then take the square root. Larger misses contribute more. These notebooks usually report the result in standardized target units. |
| **Coverage** | For what fraction of the 89 test patients did the observed score fall within the predicted interval? | Compare coverage with the nominal interval level and with the widths. Empirical coverage varies with the test sample. |
| **Average interval width** | How wide were the lower-to-upper bounds on average? | A narrower interval provides greater precision at a comparable coverage level. The MCMC results table calls this column `range`. |
| **Mean weight-induced prediction SD** | How much did the predicted means vary across weight draws? | This is a measure of epistemic spread, averaged across test patients. It excludes conditional outcome noise. The MCMC table calls it `mean_weights_sd`. |

For example, a patient with an actual score of 160, a prediction of 150, and an interval of 125–175 contributes a squared error of 100 and counts as covered. This makes it possible to explain why point prediction error and interval coverage can tell different stories.

### Toy experiment results from a full verification run

The fixed notebook was run through every code cell with the original epoch settings. These figures record one full local run. The reported SD for the weight-only model and the probabilistic model summarize different sources of uncertainty.

| Model | Standardized RMSE | Reported average SD | Observed-score coverage of the reported band |
| --- | ---: | ---: | ---: |
| Standard baseline | 0.775 | — | — |
| Weight-uncertainty model, 106 training rows | 0.840 | 0.277 | 0.33 |
| Weight-uncertainty model, full training set | 0.782 | 0.249 | 0.39 |
| Bayesian model with a probabilistic output | 0.762 | 0.782 | 0.97 |

In this run, the full-data models had similar point prediction RMSE. The smaller weight-only model had higher RMSE and more weight-induced spread than the full-data weight-only model. The small-model figures come from the earlier comparison cell. The full-model figures come from the final cell, which draws weights again and so can differ slightly from that earlier comparison. The weight-only bands covered fewer observed scores because they represent the spread of plausible means. The probabilistic output adds a model for residual outcome variation, and its reported band covered more observed scores. These figures illustrate what each band represents. An assessment of calibration would need a clean evaluation design and a properly computed posterior predictive distribution. [Toy notebook and summary code](scripts/drafts/BNN-diabetes-toy.ipynb)

### HMC and VI comparison from the notebook’s saved output

| Measure | HMC | VI |
| --- | ---: | ---: |
| Standardized RMSE | 0.732 | 0.732 |
| Mean weight-induced prediction SD | 0.197 | 0.193 |
| Coverage | 0.966 | 0.966 |
| Average interval width, standardized units | 3.103 | 3.359 |

The displayed RMSE and coverage were equal at the precision shown in this saved run. A later full VS Code run of the fixed notebooks also reached the final table, with RMSE of 0.731 for HMC and 0.736 for VI. Training and sampling contain random steps, so reruns can give different numbers. The saved table is good material for explaining how to read the metrics. The VI variance conversion and different model assumptions described below need attention before making a claim about which method gives better intervals. [Saved results and comparison code](scripts/drafts/BNN-MCMC-Demo.ipynb)

## Debugging and reproducibility

### The two committed fixes

| Notebook | Error | Cause | Fix |
| --- | --- | --- | --- |
| `BNN-diabetes-toy` | `NameError: name 'rmse_epi' is not defined` in the last cell | The calculation assigning `rmse_epi`, `sd_epi`, and `cov_epi` was commented out. The next line still tried to print them. | Enabled `rmse_epi, sd_epi, cov_epi = predictive_summary(bnn_model_full, test_df)` and kept the print statement. |
| `BNN-MCMC-Demo` | `TypeError: 'int' object is not subscriptable` in the prediction cells | `num_results` was an integer, but the code used `num_results[0]`. A later diagnostics cell overwrote the same name with a shape, making behavior depend on execution order. | Read draw and chain counts from `samples.shape[:2]` in both prediction cells. Removed the assignment in the diagnostics cell so `num_results` stays the configured draw count. |

Both errors were reproduced from the pre-fix code using shorter training and sampling runs to reach the failing cells. Both patched notebooks then passed every code cell with the original settings, including all 10,000 retained HMC draws per chain. The verification also checked the prediction array dimensions and that predictions for the first test patient agreed between the two prediction cells. The patched notebooks subsequently ran through in VS Code. The fixes were committed and pushed to `main`. [Two-notebook bug-fix commit](https://github.com/pstat-197a-fall2026/vignette-bayesian-nn/commit/767724e96fe53141e770be9206da2094c50abfed)

Old outputs can be saved inside an `.ipynb` file, and an open editor tab can hold an older version of the code. For a fresh demonstration, open the current file from the repository, select the project kernel, and use **Run All**. The corrected lines are easy to spot. The final toy cell assigns `rmse_epi` before printing, and each MCMC prediction cell starts by reading `samples.shape[:2]`.

### Environment used for verification

The full runs used **Python 3.11.18** in the local `.BNNcapstone` environment on Apple Silicon. The notebooks set `TF_USE_LEGACY_KERAS=1` before importing TensorFlow because the TensorFlow Probability layers used here rely on legacy Keras. The checked-in requirements list TensorFlow 2.21.0 and omit explicit entries for `tf-keras`, Matplotlib, SciPy, and `ipykernel`. The following recipe records the verified package versions. Run it in the project’s terminal for a fresh local environment if `uv` is installed, then select `.BNNcapstone/bin/python` in VS Code’s notebook kernel picker. [Repository requirements](requirements.txt) · [TensorFlow Probability 0.25 release notes](https://github.com/tensorflow/probability/releases/tag/v0.25.0) · [uv environment documentation](https://docs.astral.sh/uv/pip/environments/)

```bash
uv venv --python 3.11 --seed .BNNcapstone
source .BNNcapstone/bin/activate
python -m pip install \
  numpy==2.0.2 pandas==2.3.3 scikit-learn==1.7.2 scipy==1.16.3 \
  tensorflow==2.18.1 tensorflow-probability==0.25.0 tf-keras==2.18.0 \
  matplotlib==3.11.2 ipykernel==7.4.0
python -m pip check
```

## Limitations and next steps

| Issue | Why it matters | Follow-up |
| --- | --- | --- |
| **The proposal specifies classification and the current data target is continuous.** | An audience could hear “diabetes prediction” and assume the model predicts a diagnosis. | Describe the current deliverable as a regression vignette, or extend the workflow to a dataset with a real binary target. |
| **Scaling uses information from the full dataset.** | The target mean and SD are calculated before splitting in both full notebooks. The MCMC notebook also explicitly standardizes the inputs before splitting. This gives the preprocessing access to test information. | Split raw data first, estimate transforms from the training rows, and apply those transforms to every partition. |
| **The test set doubles as Keras validation.** | Test performance is visible during training. Decisions made after viewing it can bias the final evaluation. | Use a separate validation set for model choices and reserve test outcomes for the final assessment. Report repeated splits or seeds to indicate sensitivity to the run. |
| **The VI predictive summary passes SDs into a variance argument.** | The MCMC demo’s helper takes a square root to convert variance to standard deviation. Passing an SD through that square root changes the simulated spread. | Pass squared VI SDs, or change the helper to take SDs and convert the HMC variance once. Recompute coverage and interval widths before making a comparative claim. |
| **The interval conventions could be consistent.** | The MCMC demo uses the 2.75th and 97.5th percentiles, which span 94.75% by construction. The toy probabilistic shortcut averages conditional SDs, and several notebook outputs were saved from older code. | Use the 2.5th and 97.5th percentiles of full predictive draws for a central 95% interval. Clearly label bands of predictive means and bands for observed outcomes. Regenerate the plots and tables from a fresh run. |
| **HMC and VI use different models in the current comparison.** | HMC samples all network weights with fixed noise. VI samples hidden weights and learns an outcome scale. A difference in the table could result from the model assumptions as well as the inference method. | Align the architectures, priors, and likelihoods for an inference-only comparison. Hold them fixed when adding the random-walk sampler, and include compute time and ESS per second. |
| **Prior choice is discussed, and prior sensitivity is still open.** | A standard Normal weight prior may imply very different distributions over predictions depending on feature scale and architecture. | Run prior predictive checks for several plausible scales and explain a choice in terms of the outcome it implies. |

The package, numerical, and experimental issues above are distinct from the two confirmed runtime bugs. The verified fixes allow the current regression experiments to complete. Improving the statistical comparison would change what conclusions the team can draw from the resulting metrics. [Toy notebook](scripts/drafts/BNN-diabetes-toy.ipynb) · [MCMC demo](scripts/drafts/BNN-MCMC-Demo.ipynb) · [Metropolis–Hastings draft](scripts/drafts/MHMC-Hamiltonian.ipynb)

### If the team pursues the original classification idea

A small binary dataset such as scikit-learn’s Wisconsin breast cancer dataset offers benign and malignant labels. The classifier would produce a logit for each row, apply a sigmoid to get a probability, and use a **Bernoulli likelihood** for the observed binary outcome. For each test row, posterior weight draws give a distribution of predicted class probabilities. The mean probability is one summary. Its posterior quantiles describe uncertainty about that probability. A binary outcome itself takes only the two class values. [Scikit-learn breast cancer dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html)

For classification, a **Brier score** measures the mean squared difference between probability predictions and binary labels. Its square root is RMSE on those probabilities, so it retains a connection to the proposal. Log loss and a calibration plot can give additional information about the probability estimates, and thresholded accuracy answers a different question about class labels. [Scikit-learn Brier score documentation](https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.brier_score_loss.html)

## Presentation material

### Pick a main story

| Focus | Use these sections or visuals | A clear takeaway |
| --- | --- | --- |
| **Beginner-friendly uncertainty story** | Same point prediction with two different intervals, baseline versus Bayesian diagrams, and one test-patient example. | Prediction error and predictive uncertainty describe different parts of model performance. |
| **Bayesian workflow story** | Standard Normal weight prior, likelihood, posterior, and repeated predictions. Add the two sources of uncertainty and an RMSE/coverage example. | Bayesian inference turns several plausible sets of weights into an outcome distribution we can summarize. |
| **Inference and sampling story** | VI versus HMC, the `(10000, 4, 49)` sample shape, the trace plot, ESS, and R-hat. Add random-walk MH as the planned comparison. | Different methods can supply predictive draws, and the sampler’s diagnostics matter when interpreting them. |

### Slide outline to mix and match

| Slide | Main point | Suggested material |
| --- | --- | --- |
| 1. Why uncertainty matters | Two predictions can share a center and convey different amounts of uncertainty. | Two intervals around the same illustrative score. |
| 2. What is being predicted | The current target is a progression score. | A patient feature row, `442 × 10` inputs, and the `353 / 89` split. |
| 3. Standard and Bayesian networks | One fitted set of weights versus repeated predictions across plausible sets. | A small input–hidden–output diagram with a single prediction and multiple predictions drawn side by side. |
| 4. Prior, likelihood, posterior | The prior and likelihood determine which weights the posterior favors. | One Bayes’ rule equation and a sentence about why the scale of the weight prior matters. |
| 5. Two kinds of uncertainty | Plausible networks disagree about the mean, and outcomes vary around it. | A few centers and small distributions around them, labeled epistemic and aleatoric. |
| 6. The toy experiment | The three models progressively add ways to describe uncertainty. | The standard baseline, weight-only Bayesian model, and probabilistic output model. |
| 7. VI and HMC | VI fits a distribution. HMC generates a chain that explores its posterior. | A table showing how each obtains weights and what each assumes about outcome noise. |
| 8. Is the chain behaving? | Chain diagnostics support the use of the draws for prediction. | The MCMC notebook’s trace plots with a short explanation of ESS and R-hat. |
| 9. What the results say | RMSE, coverage, and width answer different questions. | The saved results table labeled as a draft example, paired with the variance conversion caveat. |
| 10. What the team could build next | The random-walk sampler and classification are natural extensions. | A random-walk versus HMC comparison plan or the mapping from a continuous score to a binary probability. |

For a short talk, a sequence of slides 1, 2, 3, 5, 7, and 9 gives the audience the problem, the main method, and the observed output. Put the full model settings, debugging, and setup commands in backup slides if the audience is likely to ask about reproducibility.

### A short explanation to say aloud

> We started with a standard neural network that predicts a numeric diabetes progression score from patient measurements. Then we used Bayesian neural networks to represent uncertainty about the weights. Drawing different plausible weights gives several predictions for the same patient. We averaged them to get a score and used simulated outcomes to estimate a prediction interval. The toy notebook introduces that idea. The MCMC demo shows two ways to obtain the weights and checks whether the HMC chains explored the posterior. The third notebook sets up a simpler sampler for a future comparison.

### Questions the team can prepare for

- **Why use a small network?** The HMC model samples a complete weight vector and repeatedly evaluates gradients. Four hidden units keep that vector at 49 values and make it easy to explain what one draw contains.
- **Why use Bayesian methods if RMSE is similar?** RMSE evaluates the average prediction. The Bayesian workflow also estimates a distribution of plausible scores and supports patient-specific intervals.
- **Why compare both coverage and width?** An interval could cover more outcomes by growing very wide. Reporting both shows what precision the interval delivered at the observed coverage level.
- **Is the project predicting who has diabetes?** The current target measures how far disease progresses one year after baseline. A separate binary target would support the proposed classification example.
- **Did the project complete three inference methods?** The implemented comparison is HMC versus VI. The random-walk Metropolis–Hastings notebook implements the forward pass and outlines the sampler.
- **What do we know from the reported comparison?** On the saved example, the point predictions had similar RMSE. The results demonstrate the workflow, while the interval calculation and experimental controls need refinement before ranking methods.

## Quick glossary

| Term | Plain-language meaning |
| --- | --- |
| Feature and target | A feature is information provided to the model. The target is what it learns to predict. |
| Weight and bias | Adjustable numbers that control how a network combines inputs. |
| Forward pass | The calculation that turns inputs and one set of weights into a prediction. |
| Regression and classification | Regression predicts a numeric value. Classification predicts a label or probabilities over labels. |
| Prior, likelihood, posterior | Plausibility of weights before using outcomes, plausibility of the observed outcomes for given weights, and the updated distribution over weights. |
| Draw and chain | A draw here is one set of weight and bias values. A chain is a sequence of such states generated by a sampler. |
| Posterior predictive distribution | Distribution of a future outcome after averaging over uncertainty about the model’s parameters. |
| Epistemic and aleatoric uncertainty | Uncertainty about what the model has learned and variability allowed in outcomes for a fixed model. |
| VI and HMC | VI fits a convenient approximation to a posterior. HMC is a gradient-guided way to generate MCMC draws. |
| RMSE, coverage, and width | Point prediction error, the fraction of test outcomes covered by intervals, and how broad those intervals are. |
