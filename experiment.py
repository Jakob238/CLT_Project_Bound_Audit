# Jakob Linenberger and Brayden Garner

# FINISHED
# Made the formatting more consistent, functions more readable
# Updated correct bandwidth/degree for alpha=2,
# slab plug-in, excess-risk integration, batching, per-seed results, ddof=1,
# error bars, slope fitting, banknote method rename, remove unused runner.
# unicode symbols for alpha and approx in print statements, comments, remove unused imports.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
#from pathlib import Path

# establishes necessary parameters that will be used in experiments
SAMPLE_SIZES = [400, 1600, 6400]
NUM_SEEDS = 100
TEST_POINTS = 10000
SLAB_LEFT = 0.35
SLAB_RIGHT = 0.65
FLIP_PROB = 0.2
THRESHOLD = 0.5

# Experiment configurations matching smoothness (beta) and polynomial degree
EXPERIMENT_CONFIGS = [
    {
        "gamma": 1.0,
        "alpha": 1,
        "beta": 1.0,
        "degree": 1,
    },
    {
        "gamma": 0.5,
        "alpha": 2,
        "beta": 0.5,
        "degree": 0,
    },
]

# sets up uci banknote experiment parameters
BANKNOTE_SEEDS = 30
BANKNOTE_FLIP_PROB = 0.1
BANKNOTE_TEST_SIZE = 0.30
BANKNOTE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt"

# smooth-margin model (alpha = 1/gamma)
def smooth_prob(x, gamma):
    return 0.5 + 0.5 * np.sign(x - 0.5) * np.abs(2 * x - 1)**gamma

# Epanechnikov kernel
def epanechnikov(u):
    return np.where(np.abs(u) <= 1.0, 0.75 * (1.0 - u**2), 0.0)

def local_linear_predict(X_train, y_train, X_query, h, batch_size=512):
    # Vectorized 1-D local-linear regression, processed in batches to limit memory.
    X_train = np.asarray(X_train).ravel()
    y_train = np.asarray(y_train).ravel()
    X_query = np.asarray(X_query).ravel()
    n_query = len(X_query)
    a = np.empty(n_query)
    for start in range(0, n_query, batch_size):
        end = min(start + batch_size, n_query)
        Xq = X_query[start:end]
        dx = X_train[None, :] - Xq[:, None]
        u = dx / h
        w = epanechnikov(u)
        S0 = np.sum(w, axis=1)
        S1 = np.sum(w * dx, axis=1)
        S2 = np.sum(w * dx**2, axis=1)
        T0 = np.sum(w * y_train[None, :], axis=1)
        T1 = np.sum(w * y_train[None, :] * dx, axis=1)
        det = S0 * S2 - S1**2
        batch_a = np.zeros(len(Xq))
        mask = (np.abs(det) > 1e-12) & (S0 > 1e-8)
        batch_a[mask] = (S2[mask] * T0[mask] - S1[mask] * T1[mask]) / det[mask]
        batch_a[~mask & (S0 > 1e-8)] = T0[~mask & (S0 > 1e-8)] / S0[~mask & (S0 > 1e-8)]
        batch_a[S0 < 1e-8] = np.mean(y_train)
        a[start:end] = batch_a
    return np.clip(a, 0.0, 1.0)

def local_constant_predict(X_train, y_train, X_query, h, batch_size=512):
    # Local-constant (Nadaraya-Watson) estimator for lower smoothness (degree 0).
    X_train = np.asarray(X_train).ravel()
    y_train = np.asarray(y_train).ravel()
    X_query = np.asarray(X_query).ravel()
    n_query = len(X_query)
    a = np.empty(n_query)
    for start in range(0, n_query, batch_size):
        end = min(start + batch_size, n_query)
        Xq = X_query[start:end]
        dx = X_train[None, :] - Xq[:, None]
        u = dx / h
        w = epanechnikov(u)
        S0 = np.sum(w, axis=1)
        T0 = np.sum(w * y_train[None, :], axis=1)
        batch_a = np.full(len(Xq), np.mean(y_train))
        mask = S0 > 1e-8
        batch_a[mask] = T0[mask] / S0[mask]
        a[start:end] = batch_a
    return np.clip(a, 0.0, 1.0)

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

def create_data(experiment, n, seed, gamma=1.0):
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
    elif experiment == "smooth":
        train_prob = smooth_prob(x_train, gamma)
        test_prob = smooth_prob(x_test, gamma)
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

# calculates the excess risk via numerical integration over the test grid
def find_excess_risk(preds, eta, x_test):
    integrand = np.abs(2 * eta - 1) * (preds != (eta > 0.5))
    return np.trapezoid(integrand, x_test)

# finds the classification error
def classification_error(preds, y_true):
    return np.mean(preds != y_true)

# fit log-log slope and leading constant
def fit_loglog_slope(n, risks):
    n = np.asarray(n, dtype=float)
    risks = np.asarray(risks, dtype=float)
    valid = risks > 0
    if np.sum(valid) < 2:
        return np.nan, np.nan
    slope, intercept = np.polyfit(np.log(n[valid]), np.log(risks[valid]), 1)
    return slope, np.exp(intercept)

# responsible for loading the uci banknote data
def load_banknote():
    col_names = [
        "variance",
        "skewness",
        "curtosis",
        "entropy",
        "class"
    ]

    data = pd.read_csv(
        BANKNOTE_URL,
        header=None,
        names=col_names
    )

    X = data.iloc[:, :-1].to_numpy(dtype=float)
    y = data["class"].to_numpy(dtype=int)

    return X, y


# will split into training and test sets for data
def banknote_split(X, y, seed):
    rand_gen = np.random.default_rng(seed)
    train_idx = []
    test_idx = []

    # class proportions are maintained in both sets
    for label in np.unique(y):
        idx = np.where(y == label)[0].copy()
        rand_gen.shuffle(idx)
        num_test = int(round(len(idx) * BANKNOTE_TEST_SIZE))
        test_idx.extend(idx[:num_test])
        train_idx.extend(idx[num_test:])

    train_idx = np.array(train_idx)
    test_idx = np.array(test_idx)
    rand_gen.shuffle(train_idx)
    rand_gen.shuffle(test_idx)

    return (
        X[train_idx],
        X[test_idx],
        y[train_idx],
        y[test_idx]
    )


# training and test data are standardized
def standardize_banknote(X_train, X_test):
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    std[std == 0] = 1.0
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std
    return X_train, X_test


# training data has been introduced to noise
def banknote_noise(y, seed):
    rand_gen = np.random.default_rng(seed)
    y_noisy = y.copy()

    # based on flip probability some labels are flipped
    flip_idx = rand_gen.random(len(y)) < BANKNOTE_FLIP_PROB
    y_noisy[flip_idx] = 1 - y_noisy[flip_idx]

    return y_noisy


# four-dimensional Gaussian kernel plug-in predictor
def banknote_plugin_pred(X_train, y_train, X_test):

    # finds bandwidth using the median distance between training points
    distances = np.sqrt(
        np.sum(
            (X_train[:, None, :] - X_train[None, :, :])**2,
            axis=2
        )
    )
    upper_distances = distances[
        np.triu_indices(len(X_train), k=1)
    ]
    bandwidth = np.median(upper_distances)
    if bandwidth <= 1e-12:
        bandwidth = 1.0

    # finds distances between test and training points
    test_distances = np.sum(
        (X_test[:, None, :] - X_train[None, :, :])**2,
        axis=2
    )

    weights = np.exp(-test_distances / (2 * bandwidth**2))
    weight_sums = np.sum(weights, axis=1)
    weight_sums[weight_sums == 0] = 1e-12
    eta_hat = (weights @ y_train) / weight_sums

    return (eta_hat > 0.5).astype(int)

# four features find the best threshold for the banknote data
def banknote_th_fit(X_train, y_train):
    best_error = float("inf")
    best_feature = None
    best_threshold = None
    best_direction = None

    # each feature find best threshold and direction to minimize error
    for feature in range(X_train.shape[1]):
        values = np.unique(X_train[:, feature])
        thresholds = np.concatenate((
            [values[0] - 1],
            (values[:-1] + values[1:]) / 2,
            [values[-1] + 1]
        ))

        for threshold in thresholds:
            for direction in [1, -1]:
                if direction == 1:
                    preds = (
                        X_train[:, feature] >= threshold
                    ).astype(int)
                else:
                    preds = (
                        X_train[:, feature] < threshold
                    ).astype(int)

                error = np.mean(preds != y_train)

                # best feature, threshold, and direction are updated if lower error
                if error < best_error:
                    best_error = error
                    best_feature = feature
                    best_threshold = threshold
                    best_direction = direction

    return best_feature, best_threshold, best_direction


# threshold erm predictor for the banknote data
def banknote_th_pred(
    X_test, feature, threshold, direction
):
    if direction == 1:
        return (X_test[:, feature] >= threshold).astype(int)
    return (X_test[:, feature] < threshold).astype(int)


# runs the uci banknote experiment
def run_banknote():
    X, y = load_banknote()
    records = []

    # split, standardize, and add noise to training data for each seed
    for seed in range(BANKNOTE_SEEDS):
        X_train, X_test, y_train, y_test = banknote_split(
            X, y, seed
        )
        X_train, X_test = standardize_banknote(
            X_train, X_test
        )
        y_train_noisy = banknote_noise(y_train, seed + 1000)

        # sets up plug in predctor and find classification error
        plugin_preds = banknote_plugin_pred(
            X_train, y_train_noisy, X_test
        )
        plugin_error = classification_error(
            plugin_preds, y_test
        )

        records.append({
            "seed": seed,
            "method": "plug-in",
            "test_error": plugin_error
        })

        # sets up threshold erm predctor and find classification error
        feature, threshold, direction = banknote_th_fit(
            X_train, y_train_noisy
        )
        erm_preds = banknote_th_pred(
            X_test, feature, threshold, direction
        )
        erm_error = classification_error(
            erm_preds, y_test
        )
        records.append({
            "seed": seed,
            "method": "Best single-feature threshold ERM",
            "test_error": erm_error
        })

    results = pd.DataFrame(records)
    results.to_csv("banknote_results.csv", index=False)
    summary = results.groupby("method")["test_error"].agg(
        ["mean", "std"]
    )
    print("\nUCI Banknote Results")
    print(summary.to_string(float_format="%.5f"))
    return results

# collect results and make table and plot
def collect_and_plot(n_seeds=None):
    if n_seeds is None:
        n_seeds = NUM_SEEDS
    records = []
    seed_records = []

    # threshold ERM and plug-in for slab and massart
    # Use original local-linear configuration (beta=1 bandwidth) as stress tests
    for experiment in ["slab", "massart"]:
        for n in SAMPLE_SIZES:
            excesses = []
            plugin_excesses = []
            bandwidth = 1.0 * n**(-1.0 / 3.0)

            # run the experiment for each seed
            for seed in range(n_seeds):
                x_train, y_train, x_test, test_prob = create_data(experiment, n, seed)

                # find threshold and calculate excess risk
                thr = threshold_fit(x_train, y_train)
                preds = (x_test >= thr).astype(int)
                excess = find_excess_risk(preds, test_prob, x_test)
                excesses.append(excess)
                seed_records.append({
                    "experiment": experiment,
                    "alpha": np.nan,
                    "n": n,
                    "method": "threshold-ERM",
                    "seed": seed,
                    "excess": excess
                })

                # plug-in for both slab and massart
                eta_hat = local_linear_predict(
                    x_train, y_train, x_test, bandwidth
                )
                plugin_preds = (eta_hat > 0.5).astype(int)
                plugin_excess = find_excess_risk(plugin_preds, test_prob, x_test)
                plugin_excesses.append(plugin_excess)
                seed_records.append({
                    "experiment": experiment,
                    "alpha": np.nan,
                    "n": n,
                    "method": "plug-in",
                    "seed": seed,
                    "excess": plugin_excess
                })

            records.append({
                "experiment": experiment,
                "alpha": np.nan,
                "n": n,
                "method": "threshold-ERM",
                "excess_mean": np.mean(excesses),
                "excess_std": np.std(excesses, ddof=1)
            })
            records.append({
                "experiment": experiment,
                "alpha": np.nan,
                "n": n,
                "method": "plug-in",
                "excess_mean": np.mean(plugin_excesses),
                "excess_std": np.std(plugin_excesses, ddof=1)
            })

    # smooth margin - plug-in (matched to beta/degree) and threshold ERM
    for config in EXPERIMENT_CONFIGS:
        gamma = config["gamma"]
        alpha = config["alpha"]
        beta = config["beta"]
        degree = config["degree"]
        for n in SAMPLE_SIZES:
            c = 1.0
            bandwidth = c * n**(-1.0 / (2.0 * beta + 1.0))
            plugin_ex, erm_ex = [], []
            for seed in range(n_seeds):
                x_train, y_train, x_test, test_prob = create_data(
                    "smooth", n, seed, gamma=gamma
                )
                # plug-in: local-linear or local-constant according to degree
                if degree == 1:
                    eta_hat = local_linear_predict(x_train, y_train, x_test, bandwidth)
                else:
                    eta_hat = local_constant_predict(x_train, y_train, x_test, bandwidth)
                plugin_excess = find_excess_risk((eta_hat > 0.5).astype(int), test_prob, x_test)
                plugin_ex.append(plugin_excess)
                seed_records.append({
                    "experiment": "smooth",
                    "alpha": alpha,
                    "n": n,
                    "method": "plug-in",
                    "seed": seed,
                    "excess": plugin_excess
                })
                # threshold ERM
                thr = threshold_fit(x_train, y_train)
                erm_excess = find_excess_risk((x_test >= thr).astype(int), test_prob, x_test)
                erm_ex.append(erm_excess)
                seed_records.append({
                    "experiment": "smooth",
                    "alpha": alpha,
                    "n": n,
                    "method": "threshold-ERM",
                    "seed": seed,
                    "excess": erm_excess
                })
            records.append({
                "experiment": "smooth",
                "alpha": alpha,
                "n": n,
                "method": "plug-in",
                "excess_mean": np.mean(plugin_ex),
                "excess_std": np.std(plugin_ex, ddof=1)
            })
            records.append({
                "experiment": "smooth",
                "alpha": alpha,
                "n": n,
                "method": "threshold-ERM",
                "excess_mean": np.mean(erm_ex),
                "excess_std": np.std(erm_ex, ddof=1)
            })

    df = pd.DataFrame(records)
    print(df.to_string(index=False, float_format="%.5f"))
    df.to_csv("excess_risk_results.csv", index=False)

    seed_df = pd.DataFrame(seed_records)
    seed_df.to_csv("excess_risk_per_seed.csv", index=False)

    # Fitted slopes for smooth-margin plug-in
    print("\nFitted log-log slopes (smooth-margin plug-in):")
    for alpha in [1, 2]:
        sub = df[(df.experiment == "smooth") & (df.method == "plug-in") & (df.alpha == alpha)]
        if len(sub) > 0:
            slope, C = fit_loglog_slope(sub.n.values, sub.excess_mean.values)
            print(f"alpha = {alpha}: slope ≈ {slope:.3f}, C ≈ {C:.5f}") #approx ≈

    # log-log plot for the smooth-margin plug-in with error bars
    fig, ax = plt.subplots(figsize=(6, 4))
    for alpha, style in [(1, "o-"), (2, "s--")]:
        sub = df[(df.experiment == "smooth") & (df.method == "plug-in") & (df.alpha == alpha)]
        ax.errorbar(sub.n, sub.excess_mean, yerr=sub.excess_std,
                    fmt=style, label=f"α = {alpha}", capsize=3) #alpha α
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("n")
    ax.set_ylabel("excess risk")
    ax.set_title("Smooth-margin plug-in excess risk")
    ax.legend()
    ax.grid(True, which="both", ls=":")
    fig.tight_layout()
    fig.savefig("smooth_margin_loglog.pdf")
    fig.savefig("smooth_margin_loglog.png", dpi=150)
    print("\nSaved: excess_risk_results.csv, excess_risk_per_seed.csv, smooth_margin_loglog.pdf/.png")
    return df

if __name__ == "__main__":
    collect_and_plot() # produces the table and figure
    run_banknote() # runs the uci banknote experiment