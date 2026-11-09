# Jakob Linenberger and Brayden Garner

# NOT FINISHED (ONLY HELPED WITH SOME FUNCTIONALITY - PLEASE CHECK)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# establishes necessary parameters that will be used in experiments
SAMPLE_SIZES = [400, 1600, 6400]
NUM_SEEDS = 100
TEST_POINTS = 10000
SLAB_LEFT = 0.35
SLAB_RIGHT = 0.65
FLIP_PROB = 0.2
THRESHOLD = 0.5


# determines the probability of the positive class for the slab experiment
def slab_prob(x):
    eta = 0.5 + 0.5 * np.sign(x - 0.5) * np.abs(2 * x - 1)
    eta[(x >= SLAB_LEFT) & (x <= SLAB_RIGHT)] = 0.5
    return eta


# determines the probability of the positive class for the massart experiment
def massart_prob(x):
    return np.where(
        x < THRESHOLD,
        FLIP_PROB,
        1 - FLIP_PROB
    )


def create_data(experiment, n, seed):
    rand_gen = np.random.default_rng(seed)

    # random numbers are used for the training data
    x_train = rand_gen.uniform(0, 1, n)
    x_test = np.linspace(0, 1, TEST_POINTS)

    # for each experiment, find the class probabilities for the training and test data
    if experiment == "slab":
        train_prob = slab_prob(x_train)
        test_prob = slab_prob(x_test)
    elif experiment == "massart":
        train_prob = massart_prob(x_train)
        test_prob = massart_prob(x_test)
    else:
        raise ValueError("This is an unknown experiment")

    y_train = rand_gen.binomial(1, train_prob)

    return x_train, y_train, x_test, test_prob


# fits the threshold using the training data
def threshold_fit(x, y):
    sorted_idx = np.argsort(x)
    x = x[sorted_idx]
    y = y[sorted_idx]

    thresholds = np.concatenate((
        [x[0] - 1],
        (x[:-1] + x[1:]) / 2,
        [x[-1] + 1]
    ))

    train_errors = []

    # determines the error for each of the thresholds
    for threshold in thresholds:
        preds = (x >= threshold).astype(int)
        train_errors.append(np.mean(preds != y))

    return thresholds[np.argmin(train_errors)]


# calculates the excess risk from predictions and class probabilities
def find_excess_risk(preds, eta):
    risk = np.mean(
        np.where(preds == 1, 1 - eta, eta)
    )

    bayes_risk = np.mean(np.minimum(eta, 1 - eta))

    return risk - bayes_risk


# responsible for running the experiments with different sample sizes
def run_experiments():
    for experiment in ["slab", "massart"]:
        for i in SAMPLE_SIZES:
            excess_risks = []
            thresholds = []

            for seed in range(NUM_SEEDS):
                # creates the training and test data
                x_train, y_train, x_test, test_prob = create_data(
                    experiment, i, seed
                )

                # fits the threshold using the trainng data
                threshold = threshold_fit(x_train, y_train)

                # makes predictions on the test data
                preds = (x_test >= threshold).astype(int)

                # calculates the excess risk
                excess_risk = find_excess_risk(
                    preds, test_prob
                )

                excess_risks.append(excess_risk)
                thresholds.append(threshold)

            # calculates the average results across all seeds
            excess_risk_mean = np.mean(excess_risks)
            threshold_mean = np.mean(thresholds)

            # finally prints the results
            print(
                experiment,
                "n =", i,
                "average threshold =", round(threshold_mean, 4),
                "average excess risk =", round(excess_risk_mean, 4)
            )


if __name__ == "__main__":
    run_experiments()


