"""Stationary fraud investigation bandit."""
import random
from time import perf_counter

import numpy as np
import pandas as pd


ROUNDS = 50_000
CONFIGS = [
    ("Random", "random", 0), ("Greedy", "greedy", 0),
    ("Epsilon 0.01", "epsilon", .01), ("Epsilon 0.05", "epsilon", .05),
    ("Epsilon 0.10", "epsilon", .10), ("UCB c=2", "ucb", 2),
    ("UCB c=0.5", "ucb", .5),
]


def prepare(path, clusters):
    # Select only the required fields at ingestion to exclude personal data.
    frame = pd.read_csv(path, usecols=["amt", "category", "is_fraud"])
    frame = frame.rename(columns=dict(amt="transaction_amount",
                                      category="merchant_category",
                                      is_fraud="fraud_label"))
    if frame.isna().any().any() or not frame.fraud_label.isin([0, 1]).all():
        raise ValueError("Expected complete records with binary fraud labels")
    frame["amount_cluster"], edges = pd.qcut(frame.transaction_amount, clusters,
                                            labels=False, retbins=True)
    categories = sorted(frame.merchant_category.unique())
    codes = frame.merchant_category.map(dict(zip(categories, range(len(categories)))))
    frame["arm_index"] = frame.amount_cluster * len(categories) + codes
    return frame[["transaction_amount", "amount_cluster", "merchant_category",
                  "fraud_label", "arm_index"]], edges, categories


class CardFraud:
    def __init__(self, samples, seed):
        self._samples = samples
        self.seed = seed
        self.reset()

    def reset(self):
        self._rng = np.random.default_rng(self.seed)
        return tuple(self._samples)

    def step(self, action):
        # Uniform draw independently of the preceding investigation.
        outcomes = self._samples[action]
        return int(outcomes[self._rng.integers(len(outcomes))])


def run_policy(env, strategy, parameter, rng):
    arms = env.reset()
    size = len(arms)
    counts = np.zeros(size, dtype=int)
    estimates = np.zeros(size)
    rewards = np.empty(ROUNDS, dtype=int)
    selections = np.empty(ROUNDS, dtype=int)
    initialization = rng.permutation(size)
    log_time = np.log(np.arange(1, ROUNDS + 1))
    for step in range(ROUNDS):
        if strategy == "random":
            index = rng.integers(size)
        elif step < size:
            index = initialization[step]
        elif strategy == "epsilon" and rng.random() < parameter:
            index = rng.integers(size)
        else:
            scores = estimates
            if strategy == "ucb":
                # Each arm has already been pulled, so all pre-pull counts are positive.
                scores = estimates + parameter * np.sqrt(log_time[step] / counts)
            best = np.flatnonzero(scores == scores.max())
            index = best[0] if len(best) == 1 else best[rng.integers(len(best))]
        action = arms[index]
        reward = env.step(action)
        counts[index] += 1
        estimates[index] += (reward - estimates[index]) / counts[index]
        rewards[step], selections[step] = reward, index
    return rewards, selections


def experiment(path, seed, clusters):
    random.seed(seed)
    np.random.seed(seed)
    frame, edges, categories = prepare(path, clusters)
    grouped = frame.groupby("arm_index", sort=True)
    arms = grouped.agg(cluster=("amount_cluster", "first"),
                       category=("merchant_category", "first"),
                       rows=("fraud_label", "size"), frauds=("fraud_label", "sum"))
    arms["mu"] = arms.frauds / arms.rows
    samples = {arm: rows.fraud_label.to_numpy(dtype=np.uint8)
               for arm, rows in grouped}
    probabilities = arms.mu.to_numpy()
    optimal = probabilities == probabilities.max()
    results = {}
    for config, (label, strategy, parameter) in enumerate(CONFIGS):
        start = perf_counter()
        curves, seeds = [], []
        for run in range(5):
            # Each policy and environment has its own reproducible random stream.
            run_seed = (seed, config, run)
            seeds.append(run_seed)
            env = CardFraud(samples, (*run_seed, 0))
            rewards, selected = run_policy(env, strategy, parameter,
                                           np.random.default_rng((*run_seed, 1)))
            curves.append([rewards.cumsum(),
                           (probabilities.max() - probabilities[selected]).cumsum(),
                           optimal[selected].cumsum() * 100 / np.arange(1, ROUNDS + 1)])
        results[label] = (np.mean(curves, axis=0), perf_counter() - start, seeds)
    assert all(result[0].shape == (3, ROUNDS) for result in results.values())
    return frame.head(10), edges, categories, arms, results
