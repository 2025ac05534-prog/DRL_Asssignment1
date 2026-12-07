"""Finite-horizon inventory control with synchronous Bellman sweeps."""
import random
from collections import defaultdict
from time import perf_counter

import numpy as np
import pandas as pd

MONTHS = 12
THETA = 1e-3
TRAJECTORIES = 250


def nearest(value, delta):
    """Use nearest grid point with half ties rounded up for nonnegative data."""
    return int(np.floor(value / delta + .5)) * delta


def prepare(path, seed, product_count):
    random.seed(seed)
    np.random.seed(seed)
    aliases = {"ProductName": "product", "OrderItemQuantity": "demand",
               "PerUnitPrice": "cost", "OrderDate": "date"}
    data = pd.read_csv(path, usecols=list(aliases)).rename(columns=aliases)
    data["month"] = pd.to_datetime(data.date, format="%d-%b-%y").dt.month
    products = random.sample(sorted(data["product"].unique()), product_count)
    monthly = data.groupby(["product", "month"]).agg(
        demand=("demand", "sum"), cost=("cost", "mean"))
    configs = {}
    for product in products:
        rows = monthly.loc[product].reindex(range(1, MONTHS + 1))
        demand = rows.demand.fillna(0).to_numpy()
        fallback = data.loc[data["product"] == product, "cost"].mean()
        costs = rows.cost.fillna(fallback).fillna(data.cost.mean()).to_numpy()
        configs[product] = demand, costs, rows.cost.isna().to_numpy()
    return configs


def outcome(opening, order, demand, cost, penalty):
    available = opening + order
    remaining = max(0, available - demand)
    unmet = max(0, demand - available)
    return remaining, np.array([cost * order, .05 * cost * remaining,
                                penalty * cost * unmet, unmet, demand])


class Inventory:
    def __init__(self, demand, costs, seed, penalty=2):
        raw_capacity = 2 * max(demand)
        raw_limit = int(np.ceil(.75 * np.mean(demand)))
        if min(raw_capacity, raw_limit) < 1:
            raise ValueError("Positive inventory and order bounds are required")
        self.delta = min(10, int(raw_capacity), raw_limit)
        self.capacity = int(raw_capacity // self.delta) * self.delta
        self.limit = raw_limit // self.delta * self.delta
        self.initial = nearest(.5 * np.mean(demand), self.delta)
        self.nominal = [nearest(value, self.delta) for value in demand]
        self.costs, self.penalty = costs, penalty
        self.grid = np.arange(0, self.capacity + 1, self.delta)
        self.distributions = []
        for nominal in self.nominal:
            # Merge demand scenarios that collapse onto the same grid point.
            distribution = defaultdict(float)
            for factor, probability in ((.8, .2), (1, .6), (1.2, .2)):
                distribution[nearest(factor * nominal, self.delta)] += probability
            self.distributions.append(dict(sorted(distribution.items())))
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.state = (1, self.initial)
        return self.state

    def get_valid_actions(self, state):
        month, opening = state
        if not (1 <= month <= MONTHS and opening in self.grid):
            return range(0)
        return range(0, min(self.limit, self.capacity - opening) + 1, self.delta)

    def _outcome(self, state, action, demand):
        month, opening = state
        stock, metrics = outcome(opening, action, demand,
                                 self.costs[month - 1], self.penalty)
        return (month + 1, stock), -metrics[:3].sum(), metrics

    def model(self, state, action):
        if action not in self.get_valid_actions(state):
            raise ValueError("Infeasible order")
        # Merge next states and preserve their conditional expected reward.
        transitions = defaultdict(lambda: [0., 0.])
        for demand, probability in self.distributions[state[0] - 1].items():
            target, reward, _ = self._outcome(state, action, demand)
            transitions[target][0] += probability
            transitions[target][1] += probability * reward
        return [(target, prob, weighted / prob)
                for target, (prob, weighted) in transitions.items()]

    def step(self, action):
        if action not in self.get_valid_actions(self.state):
            raise ValueError("Infeasible order")
        distribution = self.distributions[self.state[0] - 1]
        demand = self.rng.choice(list(distribution), p=list(distribution.values()))
        self.state, reward, metrics = self._outcome(self.state, action, demand)
        return self.state, reward, self.state[0] == MONTHS + 1, metrics


def compile_model(env):
    # Precompute Bellman operands for both solvers. The final axis holds scenarios.
    shape = (MONTHS, len(env.grid), env.limit // env.delta + 1, 3)
    next_stock = np.zeros(shape, dtype=int)
    probabilities = np.zeros(shape)
    immediate = np.full(shape[:-1], -np.inf)
    for month in range(MONTHS):
        for stock, opening in enumerate(env.grid):
            state = month + 1, opening
            for order in env.get_valid_actions(state):
                index = month, stock, order // env.delta
                immediate[index] = 0
                transitions = env.model(state, order)
                assert np.isclose(sum(prob for _, prob, _ in transitions), 1)
                for scenario, ((_, target), prob, reward) in enumerate(transitions):
                    next_stock[index + (scenario,)] = target // env.delta
                    probabilities[index + (scenario,)] = prob
                    immediate[index] += prob * reward
    return next_stock, probabilities, immediate


def solve(model, method):
    start = perf_counter()
    next_stock, probabilities, immediate = model
    values = np.zeros((MONTHS + 1, immediate.shape[1]))
    policy = np.zeros(immediate.shape[:2], dtype=int)
    future_month = np.arange(1, MONTHS + 1)[:, None, None, None]
    changes, improvements, backups = [], [], 0
    feasible_pairs = int(np.isfinite(immediate).sum())
    while True:
        while True:
            if method == "VI":
                scores = immediate + (probabilities * values[future_month, next_stock]).sum(-1)
                updated = scores.max(axis=2)
                backups += feasible_pairs
            else:
                # Evaluate only the action prescribed by the current policy.
                month, stock = np.indices(policy.shape)
                index = month, stock, policy
                updated = immediate[index] + (
                    probabilities[index] * values[month[..., None] + 1, next_stock[index]]
                ).sum(-1)
                backups += policy.size
            changes.append(float(np.max(np.abs(updated - values[:-1]))))
            values[:-1] = updated
            if changes[-1] < THETA:
                break
        scores = immediate + (probabilities * values[future_month, next_stock]).sum(-1)
        # Feasible actions have ascending indices so argmax breaks ties toward zero.
        improved = scores.argmax(axis=2)
        backups += feasible_pairs
        if method == "VI":
            policy = improved
            break
        changes_count = int(np.count_nonzero(policy != improved))
        improvements.append((len(changes), changes_count))
        policy = improved
        if not changes_count:
            break
    return dict(values=values, policy=policy, changes=changes,
                improvements=improvements, backups=backups, seconds=perf_counter() - start)


def trajectories(env, seed):
    rng = np.random.default_rng(seed)
    return np.column_stack([
        rng.choice(list(dist), size=TRAJECTORIES, p=list(dist.values()))
        for dist in env.distributions])


def evaluate(env, policy, paths):
    totals = []
    for path in paths:
        state = env.reset()
        metrics = np.zeros(5)
        for demand in path:
            month, opening = state
            order = env.delta * policy[month - 1, opening // env.delta]
            state, _, period = env._outcome(state, order, demand)
            metrics += period
        totals.append(metrics)
    purchase, holding, shortage, unmet, demand = np.mean(totals, axis=0)
    return [purchase, holding, shortage, purchase + holding + shortage, unmet,
            100 * (1 - unmet / demand) if demand else None]


def verify_examples():
    examples = [(50, 80, 100, 30, 0, 8150), (50, 80, 120, 10, 0, 8050),
                (50, 80, 140, 0, 10, 10000), (20, 0, 0, 20, 0, 100)]
    for opening, order, demand, stock, unmet, cost in examples:
        target, metrics = outcome(opening, order, demand, 100, 2)
        assert (target, metrics[3], metrics[:3].sum()) == (stock, unmet, cost)
    assert .2 * 8150 + .6 * 8050 + .2 * 10000 == 8460
    return examples
