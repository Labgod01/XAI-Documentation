import numpy as np

def sparsity_gini(array):
    """
    Sparsity as the Gini index of the absolute attributions
    (Chalasani et al., 2020; Hurley & Rickard, 2009).

    Code adapted from the original implementation of Chalasani et al. (2020).

    Measures how concentrated the importance is on a few features.
    It does not use the model: only the explanation vector.

    array : explanation (attributions), 1D array (n_features,)
 
    Returns G in [0, (n-1)/n]: 0 = importance spread equally over all features,
    higher = importance concentrated on fewer features.
    """

    # All values are treated equally, arrays must be 1d:
    array = np.array(array, dtype=np.float64).ravel()
    array = np.abs(array)

    # Avoid division by zero if all values are 0:
    array += 0.0000001

    # Values must be sorted:
    array = np.sort(array)

    # Index per array element:
    index = np.arange(1, array.shape[0] + 1)

    # Number of array elements:
    n = array.shape[0]
    
    # Gini coefficient:
    return ((np.sum((2 * index - n - 1) * array)) / (n * np.sum(array)))

def counterfactual_sparsity(x, counterfactuals, rtol=1e-5, atol=1e-8):
    """
    Sparsity of counterfactuals as the number of changed features,
    ||x - x'||_0 (Mothilal et al., 2020), averaged over the counterfactuals.

    Measures how many features the user must change. Lower = sparser.
    It does not use the model: only the instance and its counterfactuals.

    x               : explained instance, 1D array (n_features,)
    counterfactuals : 2D array (k, n_features)
    rtol, atol      : a change within np.isclose(rtol, atol) is not counted
                      (float noise)

    Returns the mean number of changed features in [0, n_features],
    or NaN if there are no counterfactuals.
    """

    x = np.asarray(x, dtype=np.float64).ravel()
    counterfactuals = np.asarray(counterfactuals, dtype=np.float64).reshape(-1, x.shape[0])

    # No counterfactuals: sparsity is not defined
    if counterfactuals.shape[0] == 0:
        return np.nan

    # Features changed per counterfactual. The tolerance is relative to the
    # value (numpy's isclose defaults): DiCE returns values rounded / passed
    # through float32, so an unchanged feature can differ from x by ~1e-8
    changed = ~np.isclose(counterfactuals, x, rtol=rtol, atol=atol)

    # Mean over the counterfactuals:
    return float(np.mean(np.sum(changed, axis=1)))
