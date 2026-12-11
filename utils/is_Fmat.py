import numpy as np


def is_Fmat_debug(Fmat, tol=0.0):
    """
    Validates if a given matrix is a valid F-matrix.

    Args:
        Fmat (np.ndarray): The candidate matrix to check.
        tol (float): Numerical tolerance for float comparisons.

    Returns:
        int or bool:
            True if valid.
            Negative integer error code if invalid:
            -0.1: Dimensions are wrong or not 2D.
            -2: Upper triangle is not zero.
            -3: Diagonal values are incorrect.
            -4: Subdiagonal values are incorrect.
            -5: First column constraints violated.
            -6: Inner column constraints violated.
    """
    F = np.asarray(Fmat, dtype=float)

    if F.ndim != 2:
        return -0.1

    n_rows, n_cols = F.shape
    n = n_cols + 1

    # Check number of rows
    if n_rows != (n - 1):
        return -0.1

    # Upper triangular entries (strictly above diagonal) must be 0
    r_idx, c_idx = np.triu_indices_from(F, k=1)
    if not np.all(np.abs(F[r_idx, c_idx]) <= tol):
        return -2

    # Diagonal must be 2, 3, ..., n
    diag = np.diag(F)
    expected_diag = np.arange(2, n + 1)
    if not np.all(np.abs(diag - expected_diag) <= tol):
        return -3

    # Subdiagonal
    for i1 in range(1, n - 1):  # i1 = 1,...,n-2
        row = i1
        col = i1 - 1
        if not (abs(F[row, col] - i1) <= tol):
            return -4

    if n >= 4:
        for i1 in range(3, n):  # i1 = 3,...,n-1
            row = i1 - 1

            # First column constraint:
            diff1 = F[row, 0] - F[row - 1, 0]
            cond_step = (abs(diff1) <= tol) or (abs(diff1 + 1) <= tol)
            cond_nonneg = F[row, 0] >= -tol

            if not (cond_step and cond_nonneg):
                return -5

            if i1 >= 4:
                for i2 in range(2, i1 - 1):  # i2 = 2,...,i1-2
                    col = i2 - 1

                    diff_vert = F[row, col] - F[row - 1, col]
                    cond_step2 = (abs(diff_vert) <= tol) or (abs(diff_vert + 1) <= tol)

                    cond_monotone = F[row, col] >= F[row, col - 1] - tol

                    cond_convex = (
                        (F[row - 1, col] - F[row, col])
                        >= (F[row - 1, col - 1] - F[row, col - 1] - tol)
                    )

                    if not (cond_step2 and cond_monotone and cond_convex):
                        return -6

    return True


def is_Fmat(Fmat, tol=0.0):
    """
    Boolean wrapper for is_Fmat_debug.

    Args:
        Fmat (np.ndarray): Candidate matrix.
        tol (float): Tolerance.

    Returns:
        bool: True if valid F-matrix, False otherwise.
    """
    return is_Fmat_debug(Fmat, tol) > 0
