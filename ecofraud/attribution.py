"""Explicit coalition games and exact/permutation Shapley estimators."""
from itertools import combinations
from math import factorial
import numpy as np


def game_values(risks, confidence, prior, weight, game='anchored'):
    r, c = np.asarray(risks, float), np.asarray(confidence, float)
    if r.ndim != 1 or c.shape != r.shape or not len(r):
        raise ValueError('Expected nonempty matching risk and confidence vectors')
    if not np.isfinite(r).all() or not np.isfinite(c).all() or ((r < 0) | (r > 1) | (c < 0) | (c > 1)).any():
        raise ValueError('Risk and confidence must be finite and in [0,1]')
    if not 0 <= prior <= 1 or not np.isfinite(weight) or weight <= 0:
        raise ValueError('Expected prior in [0,1] and positive finite anchor weight')
    if game not in ('anchored', 'naive', 'additive'):
        raise ValueError('Unknown game')
    values, undefined = {}, 0
    for mask in range(1 << len(r)):
        selected = np.array([bool(mask & (1 << i)) for i in range(len(r))])
        total = c[selected].sum()
        numerator = (c[selected] * r[selected]).sum()
        if game == 'anchored':
            value = (weight * prior + numerator) / (weight + total)
        elif game == 'naive':
            # Explicit extension: every zero-denominator coalition takes the prior.
            undefined += int(total == 0)
            value = numerator / total if total else prior
        else:
            value = prior + (c[selected] * (r[selected] - prior)).sum() / c.sum() if c.sum() else prior
        values[mask] = float(value)
    return values, undefined


def exact_shapley(values, n):
    phi = np.zeros(n)
    for i in range(n):
        others = [j for j in range(n) if j != i]
        for k in range(n):
            scale = factorial(k) * factorial(n - k - 1) / factorial(n)
            for subset in combinations(others, k):
                mask = sum(1 << j for j in subset)
                phi[i] += scale * (values[mask | (1 << i)] - values[mask])
    return phi


def permutation_shapley(values, n, draws, seed):
    rng, phi = np.random.default_rng(seed), np.zeros(n)
    for _ in range(draws):
        mask = 0
        for i in rng.permutation(n):
            next_mask = mask | (1 << int(i))
            phi[i] += values[next_mask] - values[mask]
            mask = next_mask
    return phi / draws


def loo(r, c):
    r, c = np.asarray(r, float), np.asarray(c, float)
    total = c.sum()
    if total == 0:
        return [None] * len(r)
    score = np.dot(r, c) / total
    return [float(c[i] * (r[i] - score) / (total - c[i])) if total > c[i] else None for i in range(len(r))]
