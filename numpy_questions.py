import numpy as np


def max_index(X):
    """Return the index of the maximum in a numpy array.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        The input array.

    Returns
    -------
    (i, j) : tuple(int)
        The row and columnd index of the maximum.

    Raises
    ------
    ValueError
        If the input is not a numpy array or
        if the shape is not 2D.
    """
    if not isinstance(X, np.ndarray):
        raise ValueError("Input must be a numpy array.")

    if X.ndim != 2:
        error_msg = (f"Input must be 2D, but shape is {X.shape} "
                     f"(ndim={X.ndim}).")
        raise ValueError(error_msg)

    flat_index = np.argmax(X)

    i, j = np.unravel_index(flat_index, X.shape)

    return int(i), int(j)


def wallis_product(n_terms):
    """Implement the Wallis product to compute an approximation of pi.

    See:
    https://en.wikipedia.org/wiki/Wallis_product

    Parameters
    ----------
    n_terms : int
        Number of steps in the Wallis product. Note that `n_terms=0` will
        consider the product to be `1`.

    Returns
    -------
    pi : float
        The approximation of order `n_terms` of pi using the Wallis product.
    """
    if n_terms < 0:
        raise ValueError("n_terms must be a non-negative integer.")

    if n_terms == 0:
        return 2.0

    k = np.arange(1, n_terms + 1, dtype=np.float64)

    numerator = 4.0 * k * k

    denominator = 4.0 * k * k - 1.0

    terms = numerator / denominator

    product = np.prod(terms)

    pi_approx = 2.0 * product

    return pi_approx
