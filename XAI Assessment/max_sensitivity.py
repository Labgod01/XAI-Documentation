import numpy as np


def max_sensitivity_points(x, X_background, radius=0.1, n_samples=50, seed=42):
    """
    The perturbed points y of Max-Sensitivity (Yeh et al., 2019): uniform noise
    in [-r * std, +r * std] for every feature (L-infinity ball, as in the
    authors' code; the radius is scaled by each feature's standard deviation
    because tabular features have different units).

    Returns a 2D array (n_samples, n_features).
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float).ravel()
    scale = radius * np.asarray(X_background, dtype=float).std(axis=0)
    return x + rng.uniform(-scale, scale, size=(n_samples, x.shape[0]))


def max_sensitivity_from_explanations(phi_x, phi_y):
    """
    Max-Sensitivity from explanations already computed:
        max_y ||Phi(y) - Phi(x)|| / ||Phi(x)||

    phi_x : explanation of x, 1D array (n_features,)
    phi_y : explanations of the perturbed points, 2D array (n_samples, n_features)

    Returns max-sensitivity >= 0 (relative change): lower = more stable.
    """
    phi_x = np.asarray(phi_x, dtype=float).ravel()
    phi_y = np.atleast_2d(np.asarray(phi_y, dtype=float))
    norm_x = np.linalg.norm(phi_x)
    if norm_x == 0:
        raise ValueError("The explanation of x is all zeros; relative change is undefined.")
    return float(np.max(np.linalg.norm(phi_y - phi_x, axis=1) / norm_x))


def max_sensitivity(explain_fn, x, X_background, radius=0.1, n_samples=50, seed=42):
    """Max-Sensitivity with an explanation function (same result as the two steps above)."""
    points = max_sensitivity_points(x, X_background, radius, n_samples, seed)
    phi_x = explain_fn(x)
    phi_y = np.array([explain_fn(y) for y in points])
    return max_sensitivity_from_explanations(phi_x, phi_y)