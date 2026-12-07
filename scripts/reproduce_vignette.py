
import argparse
import base64
from pathlib import Path
import subprocess
import sys


NOTEBOOKS = {
    "BNN-diabetes-toy": (
        # Load the data and legacy Keras.
        r"""import os

# Need to load in Keras 2 in order to use DenseVariational class which is required for BNN in Keras example
os.environ["TF_USE_LEGACY_KERAS"] = "1"


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_diabetes
import tensorflow as tf
import tf_keras
from tensorflow import keras
from tensorflow.keras import layers
import tensorflow_probability as tfp
from scipy.stats import Normal



# Features are normalized by default
diabetes_sklearn = load_diabetes()
diabetes_df = pd.DataFrame(data = diabetes_sklearn.data,
                           columns = diabetes_sklearn.feature_names)

diabetes_df['target'] = diabetes_sklearn.target
print(diabetes_df.head(5))
print('Shape:', diabetes_df.shape)
""",
        # Standardize the target.
        r"""y_m = diabetes_df['target'].mean()
y_std = diabetes_df['target'].std()

# Normalize the target around its mean
print('Before: ', diabetes_df['target'])
diabetes_df['target'] = (diabetes_df['target'] - y_m) / y_std

print('After: ', diabetes_df['target'])""",
        # Split and batch the data.
        r"""train_df, test_df = train_test_split(diabetes_df, test_size = 0.2, random_state = 11242026) # create train and test set, shuffled
hidden_units = [8, 8]
learning_rate = 0.001

def tf_translate_pandas(df, batch_size=32):
    df = df.copy()
    # create a dictionary of 1D arrays, each array are columns of the dataframe
    labels = df.pop('target') # the  target column
    features = {name : df[name].values.astype("float32") for name in df.columns}
    ds = tf.data.Dataset.from_tensor_slices((features, labels.values.astype("float32"))) # TensorFlow dataset

    return ds.batch(batch_size) # return in batches (useful for high volume datasets)

train_df = tf_translate_pandas(train_df)
test_df = tf_translate_pandas(test_df)


def run_experiment(model, loss, train_dataset, test_dataset):

    model.compile(
        optimizer=keras.optimizers.RMSprop(learning_rate=learning_rate),
        loss=loss,
        metrics=[keras.metrics.RootMeanSquaredError()],
    )

    print("Start training the model...")
    model.fit(train_dataset, epochs=num_epochs, validation_data=test_dataset)
    print("Model training finished.")
    _, rmse = model.evaluate(train_dataset, verbose=0)
    print(f"Train RMSE: {round(rmse, 3)}")

    print("Evaluating model performance...")
    _, rmse = model.evaluate(test_dataset, verbose=0)
    print(f"Test RMSE: {round(rmse, 3)}")

feats = diabetes_sklearn.feature_names

def create_model_inputs():
    inputs = {}
    for feature_name in feats:
        inputs[feature_name] = layers.Input(
            name=feature_name, shape=(1, ), dtype = tf.float32
        )
    return inputs
""",
        # Outline the baseline experiment.
        r"""# TODO  create experimental Bayes NN for diabetes dataset
'''
    @ Normalize and test diabetes dataset
    @ Create baseline model to compare against Bayesian NN 
'''
train_df""",
        # Fit the baseline.
        r"""inputs = create_model_inputs()
print(feats)
print(inputs)

## Experiment baseline (regular Neural Network)

def create_baseline_model():
    inputs = create_model_inputs()
    input_values = [value for _, value in sorted(inputs.items())]
    features = keras.layers.concatenate(input_values)
    features = layers.BatchNormalization()(features)

    # Create hidden layers with deterministic weights using the Dense layer.
    for units in hidden_units:
        features = layers.Dense(units, activation="sigmoid")(features)
    # The output is deterministic: a single point estimate.
    outputs = layers.Dense(units=1)(features)
    print(type(inputs))
    model = keras.Model(inputs=inputs, outputs=outputs)
    return model

num_epochs = 100
mse_loss = keras.losses.MeanSquaredError()
baseline_model = create_baseline_model()
run_experiment(baseline_model, mse_loss, train_df, test_df)

""",
        # Compare sample predictions.
        r"""sample = 10
# split the batch dataset into single elements then shuffle then rebatch it and produce the first 10 
examples, targets = list(test_df.unbatch().shuffle(1000).batch(sample))[
    0
]

predicted = baseline_model(examples).numpy()
for idx in range(sample):
    print(f"Predicted: {round(float(predicted[idx][0]), 1)} - Actual: {targets[idx]}")

scaled_predictions = baseline_model(examples, training=False).numpy() * y_std + y_m
scaled_targets = targets * y_std + y_m

print("\n")

for idx in range(sample):
    print(f"Predicted: {round(float(scaled_predictions[idx][0]), 1)} - Actual: {round(float(scaled_targets[idx]), 1)}")

print("Test baseline RMSE:", 0.78)
""",
        # Plot baseline residuals.
        r"""import matplotlib.pyplot as plt
## After our first baseline model we look at the residuals to decide likelihood 
### Another way to it
from scipy.stats import probplot

# split the batch dataset into single elements then shuffle then rebatch it and produce the first 10 
x_test, y_test = list(test_df.unbatch().shuffle(1000).batch(diabetes_df.shape[0]))[
    0
]

preds = baseline_model(x_test).numpy().flatten()
resid = y_test - preds

fig, ax = plt.subplots(1,2)
ax[0].hist(resid, bins = 30)
ax[0].set_title("Residuals")
probplot(resid, plot = ax[1])

plt.tight_layout()
plt.show()

# looks Normal""",
        # Outline the Bayesian experiment.
        r"""# Experiment 2: Bayesian NN
# Captures epistemic uncertainity - due to limited training data
# learns weight distributions instead of weight *values* 
# sample from weight distribution to produce outputs based on an input, which will tell us the weight uncertainty

# TODO  create experimental Bayes NN for diabetes dataset
'''
    @ Define Prior and Posterior Distribution
    @ Figure out priors for the diabetes dataset
    @ Implement Monte Carlo simulations for computing posterior
    @ Implement Monte Carlo simulations for sampling predictions from posterior 
'''""",
        # Define priors and variational layers.
        r"""# Define prior distribution as Normal of mean = 0 and stdev = 1
# Let's assume prior before looking at the data, that diabetes outcomes follows a normal distribution due to its small size

# kernel size = inputs x units
# bias size = units
def prior(kernel_size, bias_size, dtype=None):
    n = kernel_size + bias_size # total number of weights and biases
    prior_model = keras.Sequential(
        [
            tfp.layers.DistributionLambda(
                # Uses the lambda function to assign each weight an independent N(0,1)
                # no training parameters, it is fixed
                lambda t : tfp.distributions.MultivariateNormalDiag(
                    # loc = mu, scale_diag = sigma
                    loc = tf.zeros(n), scale_diag = tf.ones(n) 
                    )
                )
            ]
    )
    return prior_model

def posterior(kernel_size, bias_size, dtype=None):
    n = kernel_size + bias_size
    # Normal over the layer's weights with trainable mean and full covariance
    # full covariance between weights allows for better transparency of our uncertainty
    posterior_model = keras.Sequential(
        [
            # VariableLayer creates a trainable tensor model
            # holds the parameters of the posterior, what we are training for
            tfp.layers.VariableLayer( 
                # the trainable parameters are n + n(n+1)/2 since it's the 
                # vector of weights for the mean (n) + the covariance matrix which is a lower triangular matrix with n(n+1)/2 entries
                # MultivariateNormalTriL: A d-variate MVNTriL Keras layer from d + d * (d + 1) // 2 params.
                tfp.layers.MultivariateNormalTriL.params_size(n), dtype = dtype 
            ),
            tfp.layers.MultivariateNormalTriL(n),
        ]
    )
    return posterior_model

# diagonal model:

def posteriorDiag(kernel_size, bias_size, dtype=None):
    n = kernel_size + bias_size
    posterior_model = keras.Sequential(
        [
            # trainable parameters will be the vector of weights for the mean + vector of weights for the standard dev
            tfp.layers.VariableLayer(2 * n) ,
            tfp.layers.DistributionLambda(
                lambda t : tfp.distributions.MultivariateNormalDiag(
                    loc =  t[..., :n],
                    scale_diag = 1e-5 + tf.nn.softplus(t[..., n:] - 3.0),
                    # softplus is an activation function, similar to relu and its derivative is the sigmoid function
                    # soft plus = log(1 + exp(x)), which is smooth version of relu and is always positive and a nonzero gradient everywhere
                    # add 1e-5 as a floor and multiply t[..., :n] (the means) by 0.05 to shrink raw values and avoid being unstable since otherwise its outputs will 
                    # be far from t
                )
            ),
        ]
    )
    return posterior_model

def create_bnn_model(train_size):
    inputs = create_model_inputs()
    features = keras.layers.concatenate(list(inputs.values()))
    features = layers.BatchNormalization()(features) # normalize the features, doesn't matter if the features have already been normalized or scaled

    # Create hidden layers with weight uncertainty using the DenseVariation layer
    for units in hidden_units:
        features = tfp.layers.DenseVariational(
            units = units,
            make_prior_fn = prior,
            make_posterior_fn = posterior,
            kl_weight = 1 / train_size,
            activation = 'sigmoid',
        )(features)

    # The outputs here are deterministic
    outputs = layers.Dense(units = 1)(features)
    model = keras.Model(inputs = inputs, outputs = outputs)
    return model    
""",
        # Inspect the model inputs.
        r"""create_model_inputs()""",
        # Fit the small-data model.
        r"""# we experiment with creating a bnn model using a small training sample size
num_epochs = 500
batch_size = 32
train_sample_size = int(len(diabetes_df) * 0.24 ) # let's take 30% of our training dataset
small_train = train_df.unbatch().take(train_sample_size).batch(batch_size)

bnn_model_small = create_bnn_model(train_sample_size)
run_experiment(bnn_model_small, mse_loss, small_train, test_df)
""",
        # Summarize predictions across weight draws.
        r"""def compute_predictions(model, iterations = 100):
    predicted = []
    for _ in range(iterations):
        predicted.append(model(examples, training=False).numpy())
    predicted = np.concatenate(predicted, axis = 1)

    prediction_mean = np.mean(predicted, axis =1).tolist()
    prediction_min = np.min(predicted, axis=1).tolist()
    prediction_max = np.max(predicted, axis=1).tolist()
    prediction_range = (np.max(predicted, axis=1) - np.min(predicted, axis =1)).tolist()

    for idx in range(sample):
        print(
            f"Predictions mean: {round(prediction_mean[idx], 2)}, "
            f"min: {round(prediction_min[idx], 2)}, "
            f"max: {round(prediction_max[idx], 2)}, "
            f"range: {round(prediction_range[idx], 2)} - "
            f"Actual: {targets[idx]}"
        )

def predictive_summary(model, dataset, iterations = 100):
    x, y = list(dataset.unbatch().batch(1000))[0] # feature weights and targets extracted from full set
    preds = np.stack([model(x, training=False).numpy().ravel() for _ in range(iterations)]) # make predictions from 100 draws
    y = y.numpy().ravel() # flatten our target
    mean_pred, sd_pred = preds.mean(axis=0), preds.std(axis=0)
    rmse = np.sqrt(np.mean((mean_pred - y)**2)) # calculate the rmse manually
    low, high = np.percentile(preds, [2.5,97.5], axis=0) # get the 90% interval of predictions
    coverage = np.mean((low <= y) & (high >= y)) # compare the 90% interval to the test targets
    return rmse, sd_pred.mean(), coverage

compute_predictions(bnn_model_small)""",
        # Fit the full-data model.
        r"""# Full set
num_epochs = 500
bnn_model_full = create_bnn_model(len(diabetes_df) * 0.8)
run_experiment(bnn_model_full, mse_loss, train_df, test_df)""",
        # Inspect full-data predictions.
        r"""compute_predictions(bnn_model_full)""",
        # Compare training set sizes.
        r"""rmse_small, sd_small, cov_small = predictive_summary(bnn_model_small, test_df)
rmse, sd, cov = predictive_summary(bnn_model_full, test_df)
print(f"RMSE of mean: {rmse:.3f}, average prediction of std: {sd:.3f}, and percentage of test targets that fall within 95% prediction interval: {cov:.2f}")

print(f"RMSE of mean: {rmse_small:.3f}, average prediction of std: {sd_small:.3f}, and percentage of test targets that fall within 95% prediction interval: {cov_small:.2f}")""",
        # Define the probabilistic output.
        r"""def create_probablistic_bnn_model(train_size):
    inputs = create_model_inputs()
    features = keras.layers.concatenate(list(inputs.values()))
    features = layers.BatchNormalization()(features)

    # Create hidden layers with weight uncertainty using the DenseVariational layer.
    for units in hidden_units:
        features = tfp.layers.DenseVariational(
            units=units,
            make_prior_fn=prior,
            make_posterior_fn=posterior,
            kl_weight=1 / train_size,
            activation="sigmoid",
        )(features)

    # Create a probabilistic output (Normal distribution), and use the `Dense` layer
    # to produce the parameters of the distribution.
    # We set units=2 to learn both the mean and the variance of the Normal distribution.
    distribution_params = layers.Dense(units=2)(features)
    outputs = tfp.layers.IndependentNormal(1)(distribution_params)

    model = keras.Model(inputs=inputs, outputs=outputs)
    return model

def negative_loglikelihood(targets, estimated_distribution):
    return -estimated_distribution.log_prob(targets)
""",
        # Fit the probabilistic model.
        r"""
num_epochs = 1000
prob_bnn_model = create_probablistic_bnn_model(len(diabetes_df) * 0.8)
run_experiment(prob_bnn_model, negative_loglikelihood, train_df, test_df)

""",
        # Estimate prediction intervals.
        r"""x, y = list(test_df.unbatch().batch(1000))[0]
iterations = 100
means, sds = [], []
for _ in range(iterations):
    prediction_distributions = prob_bnn_model(x, training = False)
    means.append(prediction_distributions.mean().numpy().ravel()) # build vector of weights for means
    sds.append(prediction_distributions.stddev().numpy().ravel())

means = np.stack(means) # stack the weights into rows = # of iterations
sds = np.stack(sds) 


prediction_mean = means.mean(axis=0) # the posterior predictive means, the posterior mean for each iteration
prediction_stdv = sds.mean(axis=0)
rmse = np.sqrt(np.mean((prediction_mean - y)**2))

# The 95% CI is computed as mean ± (1.96 * stdv)
upper = (prediction_mean + (1.96 * prediction_stdv))
lower = (prediction_mean - (1.96 * prediction_stdv))
cov = np.mean(((y >= lower) & (y <= upper)))

for idx in range(sample):
    print(
        f"Prediction mean: {round(prediction_mean[idx], 2):.3f}, "
        f"stddev: {round(prediction_stdv[idx], 2):.3f}, "
        f"95% CI: [{round(upper[idx], 2):.3f} - {round(lower[idx], 2):.3f}]"
        f" - Actual: {y[idx]:.3f}"
    )

print(f"RMSE of mean: {rmse:.3f}, average prediction of std: {np.mean(prediction_stdv):.3f}, 95% coverage: {cov:.2f}")""",
        # Compare all three models.
        r"""print(f"(probabilistic) RMSE of mean: {rmse:.3f}, average prediction of std: {np.mean(prediction_stdv):.3f}, 95% coverage: {cov:.2f}")
rmse_epi, sd_epi, cov_epi = predictive_summary(bnn_model_full, test_df)
print(f"(epistemic) RMSE of  mean: {rmse_epi:.3f}, average prediction of std: {sd_epi:.3f}, and percentage of test targets that fall within 95% prediction interval: {cov_epi:.2f}")

predicted = baseline_model(x).numpy().ravel()
rmse_baseline = np.sqrt(np.mean((predicted - y)**2))

print(f"(baseline) RMSE of mean: {rmse_baseline:.3f}")
#scaled_predictions = baseline_model(x, training=False).numpy() * y_std + y_m
#scaled_targets = targets * y_std + y_m""",
    ),
    "BNN-MCMC-Demo": (
        # Load and standardize the data.
        r"""import os

# Need to load in Keras 2 in order to use DenseVariational class which is required for BNN in Keras example
os.environ["TF_USE_LEGACY_KERAS"] = "1"


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_diabetes
import tensorflow as tf
import tf_keras
from tensorflow import keras
from tensorflow.keras import layers
import tensorflow_probability as tfp
import sys
!{sys.executable} -m pip install "matplotlib<3.11"
import matplotlib.pyplot as plt

SEED = 11262026
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)
tf.config.experimental.enable_op_determinism()



# Features are normalized by default
diabetes_sklearn = load_diabetes(scaled=False)
diabetes_df = pd.DataFrame(data = diabetes_sklearn.data,
                           columns = diabetes_sklearn.feature_names)

diabetes_df['target'] = diabetes_sklearn.target
y_m = diabetes_df['target'].mean()
y_std = diabetes_df['target'].std()

feat_names = diabetes_sklearn.feature_names

# Normalize the features around its mean explicitly
diabetes_df[feat_names] = (diabetes_df[feat_names] - diabetes_df[feat_names].mean()) / diabetes_df[feat_names].std()
# Normalize the target around its mean
diabetes_df['target'] = (diabetes_df['target'] - y_m) / y_std

# diabetes_df[diabetes_sklearn.feature_names] = (diabetes_df[diabetes_sklearn.feature_names] - diabetes_df[diabetes_sklearn.feature_names].mean()) / diabetes_df[diabetes_sklearn.feature_names].std() """,
        # Create the split and training helpers.
        r"""train_df, test_df = train_test_split(diabetes_df, test_size = 0.2, random_state = SEED) # create train and test set, shuffled
hidden_units = [4]
learning_rate = 0.001

def tf_translate_pandas(df, batch_size=32):
    df = df.copy()
    # create a dictionary of 1D arrays, each array are columns of the dataframe
    labels = df.pop('target') # the  target column
    features = {name : df[name].values.astype("float32") for name in df.columns}
    ds = tf.data.Dataset.from_tensor_slices((features, labels.values.astype("float32"))) # TensorFlow dataset

    return ds.batch(batch_size) # return in batches (useful for high volume datasets)

train_df = tf_translate_pandas(train_df)
test_df = tf_translate_pandas(test_df)


def run_experiment(model, loss, train_dataset, test_dataset):

    model.compile(
        optimizer=keras.optimizers.RMSprop(learning_rate=learning_rate),
        loss=loss,
        metrics=[keras.metrics.RootMeanSquaredError()],
    )

    print("Start training the model...")
    model.fit(train_dataset, epochs=num_epochs, validation_data=test_dataset)
    print("Model training finished.")
    _, rmse = model.evaluate(train_dataset, verbose=0)
    print(f"Train RMSE: {round(rmse, 3)}")

    print("Evaluating model performance...")
    _, rmse = model.evaluate(test_dataset, verbose=0)
    print(f"Test RMSE: {round(rmse, 3)}")

feats = diabetes_sklearn.feature_names

def create_model_inputs():
    inputs = {}
    for feature_name in feats:
        inputs[feature_name] = layers.Input(
            name=feature_name, shape=(1, ), dtype = tf.float32
        )
    return inputs


""",
        # Fit the variational model.
        r"""# Define our prior (Normal)

def prior(kernel_size, bias_size, dtype=None):
    n = kernel_size + bias_size # total number of weights and biases
    prior_model = keras.Sequential(
        [
            tfp.layers.DistributionLambda(
                # Uses the lambda function to assign each weight an independent N(0,1)
                # no training parameters, it is fixed
                lambda t : tfp.distributions.MultivariateNormalDiag(
                    # loc = mu, scale_diag = sigma
                    loc = tf.zeros(n), scale_diag = tf.ones(n) 
                    )
                )
            ]
    )
    return prior_model

# Define our approx_posterior
# It is a Gaussian with weights for covariance and mean, both trainable

def approx_posterior(kernel_size, bias_size, dtype=None):
    n = kernel_size + bias_size # our number of weights
    # kernel_size and bias_size is automatically calculated by DenseVariational
    posterior_model = keras.Sequential(
        [
            tfp.layers.VariableLayer(
                tfp.layers.MultivariateNormalTriL.params_size(n),
                dtype=dtype
            ),
            tfp.layers.MultivariateNormalTriL(n)
        ]
    )
    return posterior_model

def create_bnn_model(train_size):
    inputs = create_model_inputs()
    features = keras.layers.concatenate(list(inputs.values()))
    features = layers.BatchNormalization()(features) # normalize the features, doesn't matter if the features have already been normalized or scaled

    # Create hidden layers with weight uncertainty using the DenseVariation layer
    for units in hidden_units:
        features = tfp.layers.DenseVariational(
            units = units,
            make_prior_fn = prior,
            make_posterior_fn = approx_posterior,
            kl_weight = 1 / train_size,
            activation = 'sigmoid',
        )(features)

    # The outputs here are deterministic
    outputs = layers.Dense(units = 1)(features)
    model = keras.Model(inputs = inputs, outputs = outputs)
    return model    

def create_probablistic_bnn_model(train_size):
    inputs = create_model_inputs()
    features = keras.layers.concatenate(list(inputs.values()))

    # Create hidden layers with weight uncertainty using the DenseVariational layer.
    for units in hidden_units:
        features = tfp.layers.DenseVariational(
            units=units,
            make_prior_fn=prior,
            make_posterior_fn=approx_posterior,
            kl_weight=1 / train_size,
            activation="sigmoid",
        )(features)

    # Create a probabilistic output (Normal distribution), and use the `Dense` layer
    # to produce the parameters of the distribution.
    # We set units=2 to learn both the mean and the variance of the Normal distribution.
    distribution_params = layers.Dense(units=2)(features)
    outputs = tfp.layers.IndependentNormal(1)(distribution_params)

    model = keras.Model(inputs=inputs, outputs=outputs)
    return model

def negative_loglikelihood(targets, estimated_distribution):
    return -estimated_distribution.log_prob(targets)


mse_loss = keras.losses.MeanSquaredError()
num_epochs = 1000
prob_bnn_model = create_probablistic_bnn_model(len(diabetes_df) * 0.8)
run_experiment(prob_bnn_model, negative_loglikelihood, train_df, test_df)""",
        # Define the network for HMC.
        r"""dtype = tf.float64

# Convert tf dataset to array
def dataset_to_arrays(ds):
    x, y = next(iter(ds.unbatch().batch(100000)))
    X = tf.concat([tf.reshape(tf.cast(x[name], dtype), [-1,1]) for name in sorted(x)], axis = 1)
    return X, tf.reshape(tf.cast(y, dtype), [-1])             

x_train, y_train = dataset_to_arrays(train_df)
x_test, y_test = dataset_to_arrays(test_df)

d = x_train.shape[1]
layer_sizes = [d] + list(hidden_units) + [1] # [number of input nodes, hidden nodes, one output node]

def initialize_bnn_model(dtype = 'float64'):
    inputs = create_model_inputs()
    features = keras.layers.concatenate(list(inputs.values()))

    for units in hidden_units:
        features = layers.Dense(
            units = units,
            activation = 'sigmoid',
            dtype = dtype,
            kernel_initializer= keras.initializers.GlorotNormal(), # weights are assigned from N(0, sigma^2) where sigma = sqrt(6/(num inputs towards neurons + num outputs towards neurons))
            bias_initializer= keras.initializers.Zeros(), # just zero
        )(features)

    outputs = layers.Dense(
        units = 1,
        dtype = dtype,
        kernel_initializer= keras.initializers.GlorotNormal(),
        bias_initializer= keras.initializers.Zeros(),
    )(features)

    model = keras.Model(
        inputs = inputs,
        outputs = outputs
    )

    return model

def get_init_position(model):
    # get initial weights
    init_weights = model.get_weights()

    return tf.concat(
        [tf.reshape(weight, [-1]) for weight in init_weights], axis = 0 # flatten list into a tf 1D array
    )

def assign_weights(model, theta):
    # theta is our initial state
    position = 0 # start position at zero

    # iterate through each trainable variable
    for variable in model.trainable_variables: 
        shape = variable.shape()
        size =  tf.size(variable)

        # pick the corresponding initial state value from theta and make sure shape is consistent
        new_value = tf.reshape(
            theta[position:position + size], shape
        ) 

        variable.assign(new_value) # update the variable

        position += size

def bnn_forward_pass(x, theta):
    position , h = 0, x

    n_layers = len(layer_sizes) - 1

    for i in range(n_layers):
        n_in, n_out = layer_sizes[i], layer_sizes[i+1]

        # weights
        W = tf.reshape(theta[position:position + n_in * n_out], [n_in, n_out])
        position += n_in * n_out

        # biases
        b = theta[position:position + n_out]
        position += n_out

        # hidden layers
        h = tf.matmul(h, W) + b # matmul is matrix multiplication

        if i < n_layers - 1:
            h = tf.sigmoid(h) # only apply sigmoid function on hidden layers

    return tf.squeeze(h, axis = 1) # remove any dimensions of size 1

model = initialize_bnn_model()

# Initialize model weights
model.summary()
init_pos = tf.cast(get_init_position(model), dtype) # this is our theta^(0) the starting position
    """,
        # Compute the log likelihood.
        r"""# Define our log likelihood
def get_loglik(x, y, theta, tausq, diagnostic=False):
    # theta is our proposed weights
    # tausq is our proposed observed noise / variance
    preds = bnn_forward_pass(x, theta)
    log_likelihood = tf.reduce_sum(- 0.5 * tf.math.log( 2 * np.pi * tausq) - 0.5 * tf.square(y - preds) / tausq )
    if diagnostic:
        rmse = tf.sqrt(tf.reduce_mean(tf.square((preds - y))))
        return log_likelihood, preds, rmse
    
    return log_likelihood, preds
""",
        # Set the weight prior.
        r"""# log prior

prior = tfp.distributions.Normal(
    loc = tf.constant(0.0, dtype=dtype), scale = tf.constant(1.0, dtype = dtype)
)

# As a function, this will give us the log of our prior
def log_prior(theta):
    return tf.reduce_sum(
        prior.log_prob(theta)
    )
""",
        # Combine likelihood and prior.
        r"""tausq = tf.constant(0.6, dtype = tf.float64)

def joint_log_prob(theta):
    return (get_loglik(x_train, y_train, theta, tausq, model)[0] + log_prior(theta))""",
        # Draw samples from four HMC chains.
        r"""# TensorFlow has a built in HamiltonianMonteCarlo function with documentation
# https://www.tensorflow.org/probability/api_docs/python/tfp/mcmc/HamiltonianMonteCarlo

import traceback
import contextlib

@contextlib.contextmanager
def assert_raises(error_class):
    try:
        yield
    except error_class as e:
        print('Caught exception \n {}:'.format(error_class))
        traceback.print_exc(limit=2)
    except Exception as e:
        raise e
    else:
        raise Exception('Expected {} to be raised but no error was raised'. forma(error_class))

# Now let's define the HMC
num_results = int(10e3)
num_burnin_steps = 500
step_size = 0.01
frog_steps = 10

num_chains = 4

# Initialize 4 chains by initializing 4 starting states
init_chains = tf.stack([tf.cast(get_init_position(initialize_bnn_model()), dtype = tf.float64) for _ in range(num_chains)])

print(init_chains.shape)

def joint_log_batch(theta_batch):
    return tf.map_fn(joint_log_prob, theta_batch)

# HMC transition kernel

hmc = tfp.mcmc.HamiltonianMonteCarlo(
    target_log_prob_fn = joint_log_batch,
    step_size = step_size,
    num_leapfrog_steps = frog_steps
)

adaptive_hmc = tfp.mcmc.SimpleStepSizeAdaptation(hmc, num_adaptation_steps=int(num_burnin_steps * 0.8))


# wrapper tf function so it runs fast!
# debug in "eager mode" = run without this wrapper
@tf.function
def run_chain(init_pos):
    return tfp.mcmc.sample_chain(
        num_results = num_results, num_burnin_steps = num_burnin_steps,
        current_state = init_pos, kernel = adaptive_hmc,
        trace_fn = (lambda current_state, kernel_results : kernel_results),  # trace the kernel results in each state it jumps to
        parallel_iterations = 10, seed = SEED # parallel iterations allows running multiple chains parallel
    )

# Run the HMC chain and sample our thetas from the joint log probability (our approximate posterior)
samples, tr = run_chain(init_chains)""",
        # Inspect sampler output.
        r"""# The trace results:
print("Kernel results fields: ", tr._fields)
print("Inner results fields: ", tr.inner_results._fields)
print("Accepted Results fields: ", tr.inner_results.accepted_results._fields)
inn_rslts = tr.inner_results
accpt_rslts = inn_rslts.accepted_results
print(f"Samples shape: {samples.shape} and Accepted shape: {inn_rslts.is_accepted.shape}")""",
        # Predict the first test case.
        r"""# Create predictions for the first set of test weights:

draw_count, chain_count = samples.shape[:2]
preds = np.zeros((draw_count, chain_count, 1))

for n in range(draw_count):
    for j in range(chain_count):
        preds[n, j] = bnn_forward_pass(x_test[:1], samples[n, j]).numpy() # 

# preds = tf.stack([bnn_forward_pass(x_test, theta) for theta in samples])
#ess_pred = tfp.mcmc.effective_sample_size(preds)
#print(f"The min predicted effective sample size: {ess_pred.numpy().min():.3f} \n The median of the predicted effective sample size: {np.median(ess_pred.numpy()):.3f}")""",
        # Predict all test cases.
        r"""# predict for all test rows
draw_count, chain_count = samples.shape[:2]
preds_all = np.zeros((draw_count, chain_count, x_test.shape[0]))

for n in range(draw_count):
    for j in range(chain_count):
        preds_all[n, j] = bnn_forward_pass(x_test[:,], samples[n, j]).numpy()
""",
        # Check acceptance and traces.
        r"""
# the acceptance rate mean
accept_rt_mean = tf.reduce_mean(tf.cast(inn_rslts.is_accepted, tf.float64)).numpy() # turn accepted matrix into float64 then compute mean across all dimensions
# target_log_prob of accepted results
trgt_logprob = accpt_rslts.target_log_prob
print(f"The acceptance rate is: {accept_rt_mean:.3%}")

fig, ax = plt.subplots(2, 1, sharex = True)
ax[0].plot(trgt_logprob.numpy())
ax[0].set_title("Log joint probability")
ax[1].plot(preds[:,:,0])
ax[1].set_title("Predictions for first test row")
ax[1].set_xlabel("Draws")
plt.tight_layout(); plt.show()""",
        # Compute ESS and R-hat.
        r"""'''
args explained:
cross_chain_dims:
- reduces noise of cross-chain variance and is more conservative in ESS result than summing all ESS chains together
An integer Tensor or a structure of integer Tensors corresponding to each state component. 
If a list of states is provided, then this argument should also be a list of the same length. 
Which dimensions of states to treat as independent chains that ESS will be summed over. 

split_chains: divides samples from each chain into first and second halves then treats those halves as separate chains. Is recommended by TensorFlow
'''
# get the effective sample size for all predictions
ess = tfp.mcmc.effective_sample_size(preds_all, cross_chain_dims=1) # index 1 of shape states ur number of chains
# get the r_hat for both the predictions and the log probabilities
# r_hat for log probabilities will show if our chains have diverged in probabilities
r_hat_lp = tfp.mcmc.potential_scale_reduction(trgt_logprob, independent_chain_ndims=1, split_chains=True)
r_hat_pred = tfp.mcmc.potential_scale_reduction(preds_all, independent_chain_ndims= 1, split_chains=True)""",
        # Define predictive metrics.
        r"""metrics = pd.DataFrame(
    [
        {
            "ess_min" : np.min(ess.numpy()),
            "ess_median" : np.median(ess.numpy()),
            "r_hat_lp" : r_hat_lp.numpy(),
            "r_hat_pred" : np.mean(r_hat_pred.numpy()),
        }
    ]
)
metrics.round(3)""",
        # Plot prior predictive checks.
        r"""
def predictive_summary(means, tausq, y, seed=SEED):
    rng = np.random.default_rng(seed)
    mean_pred = means.mean(axis = 0) # averages the posterior draws to correspond to each test row
    mean_std = means.std(axis = 0) # uncertainty from weights
    sd_noise = np.sqrt(tausq) # likelihood sd
    z = rng.standard_normal(means.shape) # the noise is normal shaped
    # our new observations:
    # Apply our noise from our likelihood: tau
    # Then shift the posterior predictive by our network output means f(x_i; w_s): This is the posterior output we shift it all by
    # This is our draws N(f(x_i; w_s), sd_noise) = p(y_tilde | known_theta)
    y_replicated = means + sd_noise * z # replicate the observations again 

    lo, hi = np.percentile(y_replicated, [2.75, 95.75], axis=0)
    rmse = np.sqrt(np.mean((mean_pred - y)**2))
    range_ = np.mean(hi - lo)
    coverage = np.mean((lo <= y) & (y <= hi))
    result_rows = {
        "mean_preds" : mean_pred,
        "mean_stds" : mean_std,
        "y_rep" : y_replicated,
        "lo" : lo,
        "hi" : hi
    }
    return {
        "rmse" : rmse,
        "mean_weights_sd" : mean_std.mean(),
        "coverage" : coverage,
        "range" : range_
    }, result_rows
""",
        # Check prior draw dimensions.
        r"""import arviz_base as azb
import arviz_plots as azp

rng = np.random.default_rng(SEED)
# Draw weights from prior, pass it through the network
# no data except inputs
n_w = int(init_chains.shape[1]) # How many thetas in our initial position (our parameters)
W = rng.normal(0, 1, (500, n_w)) # Our prior is N(0,1) and we initialize with 500 draws containing our n weights
prior_means = np.stack([bnn_forward_pass(x_train, tf.constant(w, tf.float64)).numpy() for w in W])

_, prior_results = predictive_summary(prior_means, tausq, y_train.numpy())

prior_dt = azb.from_dict({
    "prior_predictive" : {"y" : prior_results['y_rep'][None, ...]},
    "observed_data" : {"y" : y_train.numpy().ravel()}
})

pc = azp.plot_ppc_dist(prior_dt, group='prior_predictive', num_samples = 100, visuals={"observed_dist": {"color": "black", "linewidth": 2}})
pc.viz["figure"].item().suptitle(f"Prior Predictive Distribution", y=1.02)

pc = azp.plot_ppc_dist(prior_dt, group='prior_predictive', num_samples = 100, kind='ecdf', visuals={"observed_dist": {"color": "black", "linewidth": 2}})
pc.viz["figure"].item().suptitle(f"Prior Predictive ECDF", y=1.02)""",
        # Simulate HMC and VI predictions.
        r"""print(prior_results['y_rep'].shape)
print(y_train.shape)""",
        # Compare predictive metrics.
        r"""mc_means = preds_all.reshape(-1, preds_all.shape[-1]) # flatten the predictions into all results from all 4 chains, across 89 test rows
mcmc, mcmc_rows= predictive_summary(mc_means, tausq, y_test.numpy())

x, y_vi = list(test_df.unbatch().batch(10000))[0]

means, sds = [], []

for _ in range(1000):
    i = prob_bnn_model(x, training=False)
    means.append(i.mean().numpy().ravel())
    sds.append(i.stddev().numpy().ravel())

vi, vi_rows = predictive_summary(np.stack(means), np.stack(sds)**2, y_vi.numpy().ravel())""",
        # Plot predicted and observed scores.
        r"""pd.DataFrame(
        {
            "MCMC" : mcmc,
            "VI" : vi
        }
).round(3)""",
        # Plot posterior predictive checks.
        r"""fig, ax = plt.subplots(1,1)
mcmc_preds_means = mcmc_rows['mean_preds']
mcmc_y_rep = mcmc_rows['y_rep']
vi_preds_means = vi_rows['mean_preds']
vi_y_rep = vi_rows['y_rep']
y = y_test.numpy().ravel()
ax.scatter(y, mcmc_preds_means, label="MCMC Average Prediction")
ax.scatter(y, vi_preds_means, label="VI Average Prediction")
lim = [min(y.min(), mcmc_preds_means.min()) - 0.2, max(y.max(), mcmc_preds_means.max()) + 0.2]
ax.set_xlabel("Standardized Actual")
ax.set_ylabel("Mean of Posterior Prediction Draws")
ax.plot(lim, lim, "k--")             
ax.legend()
""",
        # Overlay simulated densities.
        r"""import arviz_base as azb
import arviz_plots as azp

mcmc_y_chain = mcmc_y_rep.reshape(4, 10000, 89)
vi_y_chain = vi_y_rep[None,...] # (1 chain, 1000 draws, 89 observations)
dt_mcmc = azb.from_dict({"posterior_predictive": {"y": mcmc_y_chain},
                         "observed_data": {"y": y_test.numpy().ravel()}})
dt_vi   = azb.from_dict({"posterior_predictive": {"y": vi_y_chain},
                         "observed_data": {"y": y_vi.numpy().ravel()}})

models = {"HMC": dt_mcmc, "VI": dt_vi}

for name, dt in models.items():
    pc = azp.plot_ppc_pit(dt, coverage=True)
    pc.viz["figure"].item().suptitle(f"{name}: PIT coverage", y=1.02)

    pc = azp.plot_ppc_tstat(dt, t_stat="median")
    pc.viz["figure"].item().suptitle(f"{name}: median", y=1.02)

    pc = azp.plot_ppc_tstat(dt, t_stat="mad")
    pc.viz["figure"].item().suptitle(f"{name}: mad", y=1.02)

    pc = azp.plot_ppc_tstat(dt, t_stat="iqr")
    pc.viz["figure"].item().suptitle(f"{name}: IQR", y=1.02)

    pc = azp.plot_ppc_dist(dt, num_samples=200)
    pc.viz["figure"].item().suptitle(f"{name}: posterior predictive", y=1.02)

'''
for dt in (dt_mcmc, dt_vi):
    azp.plot_ppc_pit(dt, coverage=True)
    azp.plot_ppc_tstat(dt, t_stat="median")
    azp.plot_ppc_tstat(dt, t_stat="iqr")
    azp.plot_ppc_tstat(dt, t_stat="mean")
    azp.plot_ppc_dist(dt, num_samples=200)
'''""",
        # Compare pooled densities.
        r"""import seaborn as sns
fig, ax = plt.subplots(1,2, figsize = (11,4))
# plot multiple distributions of posterior (empirical distribution)
rng = np.random.default_rng(SEED)

for a, y_rep, title in zip(ax, [mcmc_y_rep, vi_y_rep], ["MCMC", "VI"]):
    for draw in rng.choice(y_rep.shape[0], 50, replace = False):
        if title == "MCMC":
            color = "orange"
        else:
            color = "blue"
        sns.kdeplot(y_rep[draw],  alpha = 0.5, color = color, ax=a, label = title)
    sns.kdeplot(y,  color = 'black', ax=a, label = title)
    a.set_title(title); a.set_xlabel("Standardized Actual")
plt.tight_layout()""",
        # Plot predictive intervals.
        r"""from scipy.stats import gaussian_kde

grid = np.linspace(-5, 5, 400)
rng = np.random.default_rng(0)

fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharex=True, sharey=True)
for a, y_rep, title in zip(ax, [mcmc_y_rep, vi_y_rep], ["MCMC", "VI"]):
    pooled = rng.choice(y_rep.ravel(), 50_000, replace=False)       # random subset of all simulated values
    a.plot(grid, gaussian_kde(pooled)(grid), label="simulated (pooled)")
    a.plot(grid, gaussian_kde(y)(grid), "k", linewidth=2, label="observed")
    a.set_xlabel("standardized target"); a.set_title(title); a.legend()""",
        # Check the target dimensions.
        r"""fig, ax = plt.subplots(1,2, figsize = (11,4))

for a, r, title in zip(ax, [mcmc_rows, vi_rows], ["MCMC", "VI"]):
    order = np.argsort(r['mean_preds'])# arange the predictions (mean of posterior predictive draws) in order
    xs = np.arange(len(order))  # number of observations
    a.fill_between(xs, r["lo"][order], r["hi"][order], alpha=0.3, label="95% predictive interval")
    a.plot(xs, r['mean_preds'][order], label="predicted mean")
    a.scatter(xs, y[order], s=12, c="k", label="actual")
    a.set_title(title)
    a.legend()
    


""",
        # Define summary statistics and predictive p-values.
        r"""y.shape""",
        # Summarize both models.
        r"""def get_sum_stats(y_sim):
    # compute along the observations (89 test rows) which are the columns of y_sim
    t_mean = np.mean(y_sim, axis =-1)
    t_median = np.median(y_sim, axis = -1)
    t_mad = np.mean(np.abs((y_sim - np.mean(y_sim, axis=-1, keepdims=True))), axis=-1) # mean absolute deviation, the average distance each data point from mean
    q1, q3 = np.percentile(y_sim, [25, 75], axis=-1)
    t_iqr = q3 - q1
    return {
        "t_mean" : t_mean,
        "t_median" : t_median,
         "t_mad" : t_mad,
          "t_iqr" : t_iqr
    }

def get_pppval(t_sims, y):
    t_mean, t_median, t_mad, t_iqr = t_sims['t_mean'], t_sims['t_median'], t_sims['t_mad'], t_sims['t_iqr']

    y_mean = np.mean(y)
    y_median = np.median(y)
    y_mad = np.mean(np.abs(y - np.mean(y)))
    yq1, yq3 = np.percentile(y, [25, 75])
    y_iqr = yq3 - yq1
    pppval_mean = np.mean(t_mean <= y_mean)
    pppval_median = np.mean(t_median <= y_median)
    pppval_mad = np.mean(t_mad <= y_mad)
    pppval_iqr = np.mean(t_iqr <= y_iqr) 

    return {
        "PPPval_mean" : pppval_mean,
        "PPPval_median" : pppval_median,
        "PPPval_mad" : pppval_mad,
        "PPPval_iqr" : pppval_iqr,
    }


mcmc_summ = get_sum_stats(mcmc_y_rep)
vi_summ = get_sum_stats(vi_y_rep)

mcmc_pval = get_pppval(mcmc_summ, y)
vi_pval = get_pppval(vi_summ, y)

mcmc_sumtable = pd.DataFrame([
    mcmc_summ | mcmc_pval
])
mcmc_sumtable["Model"] = "MCMC"
vi_sumtable = pd.DataFrame([
    vi_summ | vi_pval
])

vi_sumtable["Model"] = "VI"


comb_sumtable = pd.concat([mcmc_sumtable, vi_sumtable], ignore_index = True)

comb_sumtable.set_index("Model")""",
        # Build a table of observed and simulated summaries.
        r"""def create_summary_table(model, y_rep, y):

    sim_stats = get_sum_stats(y_rep)
    obs_stats = get_sum_stats(y)

    row = {"Model": model}

    for stat, values in sim_stats.items():

        name = stat.replace("t_", "")

        row[f"{name}_obs"] = float(obs_stats[stat])

        row[f"{name}_sim_median"] = np.median(values)

        row[f"{name}_iqr"] = np.percentile(values, 97.5) - np.percentile(values, 2.5)

        row[f"PPPval_{name}"] = np.mean(
            values <= obs_stats[stat]
        )

    return row

comb_sumtable = pd.DataFrame([
    create_summary_table("MCMC", mcmc_y_rep, y),
    create_summary_table("VI", vi_y_rep, y)
])

comb_sumtable = comb_sumtable.set_index("Model")
comb_sumtable.round(3)""",
        # Compare simulated and observed scores.
        r"""# Calculate proportions of y_rep <= y

mcmc_prop = np.mean(mcmc_y_rep <= y)
vi_prop = np.mean(vi_y_rep <= y)

for prop, title in zip([mcmc_prop, vi_prop], ["MCMC", "VI"]):
    print(f"The proportion of simulated data from {title} to actual target: {prop:.2%}")
""",
    ),
    "MHMC-Hamiltonian": (
        # Load dependencies.
        r"""# IMPORTS

import os
# Need to load in Keras 2 in order to use DenseVariational class which is required for BNN in Keras example
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_diabetes
import tensorflow as tf
import tf_keras
from tensorflow import keras
from tensorflow.keras import layers
import tensorflow_probability as tfp
from scipy.stats import Normal
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import root_mean_squared_error""",
        # Inspect the dataset.
        r"""# VIEWING DATASET

diabetes_sklearn = load_diabetes()
diabetes_df = pd.DataFrame(data = diabetes_sklearn.data,
                           columns = diabetes_sklearn.feature_names)

diabetes_df['target'] = diabetes_sklearn.target
print(diabetes_df.head(5))
print('Shape:', diabetes_df.shape)

print("Dataset shape:", diabetes_df.shape)
print("\nData types:\n", diabetes_df.dtypes)
print("\nMissing values per column:\n", diabetes_df.isnull().sum())
display(diabetes_df.head())""",
        # Split and scale the data.
        r"""# SPLITTING INTO TRAINING AND TESTING SETS

# Getting X and y
X = diabetes_df.drop(columns=['target']).to_numpy()
y = diabetes_df['target'].to_numpy()

# 80/20 train/test split
# random_state sets seed for reproducibility
X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
    X, y, test_size=0.2, random_state=1212026)

# Standardize X and y using training set
scaler_X = StandardScaler()
X_train = scaler_X.fit_transform(X_train_raw)
X_test = scaler_X.transform(X_test_raw) # transform test set to keep all data standardized

scaler_y = StandardScaler()
y_train = scaler_y.fit_transform(y_train_raw.reshape(-1, 1)).flatten()
y_test = scaler_y.transform(y_test_raw.reshape(-1, 1)).flatten() # transform test set to keep all data standardized

print("X_train shape:", X_train.shape, "| y_train shape:", y_train.shape)""",
        # Define the network and sampler.
        r"""# MODEL OUTLINE

def relu(z):
    return np.maximum(0.0, z)

def unpack_params(theta, input_dim, hidden_dim, output_dim=1):
    idx1 = input_dim * hidden_dim
    W1 = theta[:idx1].reshape(input_dim, hidden_dim)
    idx2 = idx1 + hidden_dim
    b1 = theta[idx1:idx2]
    idx3 = idx2 + hidden_dim * output_dim
    W2 = theta[idx2:idx3].reshape(hidden_dim, output_dim)
    b2 = theta[idx3:]
    return W1, b1, W2, b2

# Forward pass using reLu activation
def forward_pass(X, theta, input_dim, hidden_dim, output_dim=1):
    W1, b1, W2, b2 = unpack_params(theta, input_dim, hidden_dim, output_dim)
    z1 = np.dot(X, W1) + b1
    a1 = relu(z1)
    out = np.dot(a1, W2) + b2
    return out

def log_posterior(X, y, theta, input_dim, hidden_dim, prior_std=0.5, noise_std=0.7): # og prior_std=1.0
    preds = forward_pass(X, theta, input_dim, hidden_dim, output_dim=1).ravel()
    ll = -0.5 * np.sum(((y - preds) / noise_std) ** 2)
    lp = -0.5 * np.sum((theta / prior_std) ** 2)
    return ll + lp

def run_mh_bnn(X, y, hidden_dim=8, n_steps=15000, burn_in=5000, step_std=0.03,
               prior_std=0.5, noise_std=0.7, seed=42): # og prior_std=1.0
    rng = np.random.default_rng(seed)
    input_dim = X.shape[1]
    output_dim = 1
    total_params = (input_dim * hidden_dim) + hidden_dim + (hidden_dim * output_dim) + output_dim

    # Initialize current state and its log-posterior
    theta_curr = rng.normal(0.0, 0.1, size=total_params)
    log_post_curr = log_posterior(X, y, theta_curr, input_dim, hidden_dim, prior_std, noise_std)

    samples = []
    accepted = 0

    for step in range(n_steps):
        # Propose random-walk step: theta_prop = theta_curr + N(0, step_std^2 * I)
        epsilon = rng.normal(0.0, step_std, size=total_params)
        theta_prop = theta_curr + epsilon
        log_post_prop = log_posterior(X, y, theta_prop, input_dim, hidden_dim, prior_std, noise_std)

        # Log acceptance ratio
        log_alpha = log_post_prop - log_post_curr
        if np.log(rng.uniform()) < log_alpha:
            theta_curr = theta_prop
            log_post_curr = log_post_prop
            accepted += 1

        # Save post-burn-in samples
        if step >= burn_in:
            samples.append(theta_curr.copy())

    acc_rate = accepted / n_steps
    print(f"Finished {n_steps} steps | Acceptance rate: {acc_rate:.2%} | Saved samples: {len(samples)}")
    return np.array(samples)""",
        # Draw posterior weights.
        r"""# TRAINING DATA ACCURACY

hidden_dim = 8 # using 8 hidden dimensions
posterior_samples = run_mh_bnn(
    X_train, y_train,
    hidden_dim=hidden_dim,
    n_steps=30000,
    burn_in=5000, # discard first 5000 samples as burn-in
    step_std=0.02
)""",
        # Evaluate mean predictions and intervals.
        r"""# TESTING DATA ACCURACY AND RMSE

# Thin the samples by taking every 10th sample for fast prediction
thinned_samples = posterior_samples[::10]
input_dim = X_test.shape[1]

# Collect predictions on X_test for every sampled parameter vector
test_preds_scaled = np.array([
    forward_pass(X_test, theta, input_dim, hidden_dim, output_dim=1).flatten()
    for theta in thinned_samples
])

# Convert the predictions back to the original scale
test_preds_orig = scaler_y.inverse_transform(test_preds_scaled)

# Compute the posterior mean and 95% credible interval
y_pred_mean = np.mean(test_preds_orig, axis=0)
ci_lower = np.percentile(test_preds_orig, 2.5, axis=0)
ci_upper = np.percentile(test_preds_orig, 97.5, axis=0)

# Evaluate the RMSE against the original unscaled y_test_raw
test_rmse = root_mean_squared_error(y_test_raw, y_pred_mean)
coverage = np.mean((y_test_raw >= ci_lower) & (y_test_raw <= ci_upper))

print(f"Test RMSE (original units): {test_rmse:.2f}")
print(f"95% Credible Interval Coverage (model uncertainty only): {coverage:.1%}")""",
        # Add observation noise and check coverage.
        r"""# SD NOISE

rng_pred = np.random.default_rng(1212026)
noise_std = 0.7  # Must match the noise_std used in log_posterior

# Scaled forward pass predictions
test_preds_scaled = np.array([
    forward_pass(X_test, theta, input_dim, hidden_dim, output_dim=1).flatten()
    for theta in thinned_samples
])

# Adding random Gaussian noise to all predictions
noise_draws = rng_pred.normal(0.0, noise_std, size=test_preds_scaled.shape)
y_pred_noisy_scaled = test_preds_scaled + noise_draws

# Convert back to the original scale
y_pred_noisy_orig = scaler_y.inverse_transform(y_pred_noisy_scaled)

# Compute the 95% predictive interval 
ppi_lower = np.percentile(y_pred_noisy_orig, 2.5, axis=0)
ppi_upper = np.percentile(y_pred_noisy_orig, 97.5, axis=0)

full_coverage = np.mean((y_test_raw >= ppi_lower) & (y_test_raw <= ppi_upper))
print(f"95% Posterior Predictive Coverage (model + noise): {full_coverage:.1%}")""",
        # Report standardized RMSE.
        r"""# Posterior mean prediction in standardized units
y_pred_mean_scaled = np.mean(test_preds_scaled, axis=0)

# Standardized Test RMSE
test_rmse_scaled = root_mean_squared_error(y_test, y_pred_mean_scaled)
print(f"Test RMSE (standardized units): {test_rmse_scaled:.3f}")""",
        # Review the sampler notes.
        r"""'''
Process of Metropolis-Hastings MCMC sampling:
- Initial random vector chosen (theta_current)
- Random Gaussian noise added to create a candidate vector (theta_proposal = theta_current + epsilon) 
    - epsilon ~ N(0, sigma^2 * I) 
    - I is the identity matrix
- Calculate how plausible theta_proposal is compared to theta_current
    - log(alpha) = log(p)(theta_proposal | X,y) - log(p)(theta_current | X,y)
- If log(alpha) > 0, accept theta_proposal
- If log(alpha) < 0, accept theta_proposal IF:
    - probability alpha = e^{log(alpha)} by drawing u ~ Uniform(0,1) and checking if log(u) < log(alpha)
    - accepts on a downhill move stops the sampler from being stuck on a single peak and allows wider distribution mapping
- If rejected, keep theta_current and repeat the process
- First chunk discarded (burn-in) and saved sequence of theta vectors form posterior samples

Notes:
- Keep hidden_dim between 8-16 to allow the chain to move and accept proposals
- If acceptance rate is too high (e.g. > 70%), then step size is too small
- If acceptance rate is too low (e.g. < 5%), then step size is too large
- Aim for 20%-40% acceptance rate

Testing:
- After getting about 1,000 posterior samples, run test dataset through forward pass with each sample 
- Average the predictions 
- Compute standard deviation of predictions to get uncertainty estimate
'''""",
    ),
}


def run_notebook(name):
    from IPython.core.displaypub import DisplayPublisher
    from IPython.terminal.interactiveshell import TerminalInteractiveShell

    # Save inline plots and send other display output to the terminal.
    class FigurePublisher(DisplayPublisher):
        def publish(self, data, metadata=None, **kwargs):
            png = data.get("image/png")
            if png is None:
                super().publish(data, metadata, **kwargs)
                return

            figure_dir = Path("vignette_figures") / name
            figure_dir.mkdir(parents=True, exist_ok=True)
            figure_path = figure_dir / f"cell_{cell_number:02d}_{self.figure_number:02d}.png"
            figure_path.write_bytes(base64.b64decode(png))
            self.figure_number += 1
            print(f"Saved {figure_path}")

    shell = TerminalInteractiveShell.instance()
    shell.display_pub = FigurePublisher(shell=shell)
    shell.display_formatter.active_types = ["text/plain", "image/png"]
    shell.enable_matplotlib("inline")
    for cell_number, source in enumerate(NOTEBOOKS[name], start=1):
        shell.display_pub.figure_number = 1
        print(f"{name} | code cell {cell_number}", flush=True)
        shell.run_cell(source).raise_error()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", nargs="?", choices=NOTEBOOKS)
    args = parser.parse_args()

    if args.notebook:
        run_notebook(args.notebook)
        return 0

    # Isolate each notebook's variables and TensorFlow settings.
    failed = []
    for name in NOTEBOOKS:
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), name])
        if result.returncode:
            failed.append(name)

    if failed:
        print("Failed notebooks: " + ", ".join(failed), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
