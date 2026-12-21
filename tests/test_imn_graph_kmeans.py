"""Regression tests for custom K-means used by TM/DM prototypes."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from src.metrics.imn_graph import kmeans_fit_predict  # noqa: E402


def test_k1_updates_center_to_mean_instead_of_sampled_point():
    """Zero-initialized labels made the first all-zero assignment look converged."""
    X = np.array([[0.0], [10.0]])
    centers, labels, k_eff = kmeans_fit_predict(X, 1, seed=42, n_init=1)

    assert k_eff == 1
    np.testing.assert_array_equal(labels, np.array([0, 0]))
    np.testing.assert_allclose(centers, np.array([[5.0]]))


def test_k1_three_point_line_uses_mean():
    X = np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0]])
    centers, labels, k_eff = kmeans_fit_predict(X, 1, seed=0, n_init=1)

    assert k_eff == 1
    np.testing.assert_array_equal(labels, np.array([0, 0, 0]))
    np.testing.assert_allclose(centers, np.array([[2.0, 0.0]]))


def test_separated_two_cluster_partition_is_stable():
    rng = np.random.default_rng(7)
    X = np.vstack(
        [
            rng.normal([0.0, 0.0], 0.15, size=(20, 2)),
            rng.normal([4.0, 4.0], 0.15, size=(20, 2)),
        ]
    )
    centers, labels, k_eff = kmeans_fit_predict(X, 2, seed=0, n_init=3, max_iter=50)

    assert k_eff == 2
    assert set(labels[:20]) == {labels[0]}
    assert set(labels[20:]) == {labels[20]}
    assert labels[0] != labels[20]
    blob_means = np.vstack([X[:20].mean(axis=0), X[20:].mean(axis=0)])
    ordered = centers[np.argsort(centers[:, 0])]
    np.testing.assert_allclose(ordered, blob_means, atol=1e-12)
