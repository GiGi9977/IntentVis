"""Seeded synthetic scatterplot data for dev tasks and measurement tests.

Gaussian-mixture clusters with very uneven densities (one dense core so that 1e4-1e5 marks
overplot heavily) plus a handful of isolated outliers that serve as special entities.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def gaussian_mixture_scatter(
    n: int,
    *,
    n_clusters: int = 4,
    n_outliers: int = 6,
    dense_core_share: float = 0.6,
    seed: int = 0,
) -> pd.DataFrame:
    """Return columns: id (str), x, y (float), group (str), is_outlier (bool).

    `dense_core_share` of the non-outlier points go to cluster g0, which is tight, so the
    centre of the plot is heavily overplotted while other clusters stay readable.
    """
    if n <= n_outliers:
        raise ValueError("n must exceed n_outliers")
    rng = np.random.default_rng(seed)
    n_body = n - n_outliers

    shares = np.full(n_clusters, (1 - dense_core_share) / max(n_clusters - 1, 1))
    shares[0] = dense_core_share if n_clusters > 1 else 1.0
    counts = rng.multinomial(n_body, shares / shares.sum())

    centers = np.vstack([[0.0, 0.0], rng.uniform(-6, 6, size=(n_clusters - 1, 2))])
    spreads = np.concatenate([[0.6], rng.uniform(0.8, 1.6, size=n_clusters - 1)])

    xs, ys, groups = [], [], []
    for g, (c, s, k) in enumerate(zip(centers, spreads, counts)):
        cov = np.diag([s, s * rng.uniform(0.5, 1.5)]) ** 2
        pts = rng.multivariate_normal(c, cov, size=k)
        xs.append(pts[:, 0])
        ys.append(pts[:, 1])
        groups += [f"g{g}"] * k

    x = np.concatenate(xs)
    y = np.concatenate(ys)
    is_outlier = np.zeros(n_body, dtype=bool)

    # Outliers: placed on a ring outside the body, plus one hidden inside the dense core
    # (the hard case: an entity the user cares about that is occluded by default).
    angles = rng.uniform(0, 2 * np.pi, size=n_outliers - 1)
    radius = np.abs(np.concatenate([x, y])).max() * rng.uniform(1.05, 1.2, size=n_outliers - 1)
    ox = np.concatenate([radius * np.cos(angles), [centers[0, 0] + 0.05]])
    oy = np.concatenate([radius * np.sin(angles), [centers[0, 1] - 0.05]])

    x = np.concatenate([x, ox])
    y = np.concatenate([y, oy])
    groups += ["outlier"] * n_outliers
    is_outlier = np.concatenate([is_outlier, np.ones(n_outliers, dtype=bool)])

    # Shuffle so draw order is not grouped by cluster (as in real data files).
    perm = rng.permutation(n)
    df = pd.DataFrame(
        {
            "x": x[perm],
            "y": y[perm],
            "group": np.asarray(groups)[perm],
            "is_outlier": is_outlier[perm],
        }
    )
    df.insert(0, "id", [f"r{i}" for i in range(n)])
    return df
