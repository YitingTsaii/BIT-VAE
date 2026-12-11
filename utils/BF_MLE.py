import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from typing import List, Dict, Tuple, Union

from src.datasets.Fij_bij_conversion import bij_vec_to_Fij_mat

ArrayLike = Union[float, List[float], np.ndarray]

def find_drop(upperrow: np.ndarray, lowerrow: np.ndarray) -> int:
    """
    Exact translation of:
      check <- lowerrow == (upperrow - 1)
      out <- which(check)[1]
      return(out + 1)

    Returns a 1-based integer (node label).
    """
    upperrow = np.asarray(upperrow)
    lowerrow = np.asarray(lowerrow)

    check = (lowerrow == (upperrow - 1))
    idx = np.where(check)[0]
    if idx.size == 0:
        raise ValueError("No valid drop found between rows.")
    # R: which(check)[1] is 1-based; then +1 again
    # Python idx[0] is 0-based -> +1 to get R index, +1 again per return(out + 1)
    return int(idx[0] + 2)


def my_encod(Fmat: np.ndarray) -> List[int]:
    """
    Exact translation of:

    my_encod <- function(Fmat){
      n <- ncol(Fmat) + 1
      nn <- n - 1
      out <- c()
      for(ind1 in 1:(nn-1)){
        out <- append(out, find_drop(Fmat[ind1, ], Fmat[ind1 + 1, ]))
      }
      return(out)
    }

    Returns a list of 1-based node labels (ints).
    """
    Fmat = np.asarray(Fmat)
    nn = Fmat.shape[1]  # nn = ncol(Fmat)
    out: List[int] = []
    for i in range(nn - 1):
        out.append(find_drop(Fmat[i, :], Fmat[i + 1, :]))
    return out


def child_seq(myencod: List[int], node: int) -> Dict[str, List[int]]:
    """
    Direct port of the R logic.
    myencod: list of 1-based node labels (ints)
    node: 1-based internal node label (int)
    """
    nn = len(myencod) + 1
    left = 2

    childL: List[int] = []
    childR: List[int] = []
    childL_set = set()
    childR_set = set()

    # R: for (ind1 in (node-1):(nn-1)) with 1-based ind1
    for ind1 in range(node - 1, nn):  # goes to nn-1 inclusive
        # R: myencod[ind1] with ind1 1-based -> python ind1-1
        v = myencod[ind1 - 1]

        if v == node:
            val = ind1 + 2
            if left == 2:
                childR.append(val)
                childR_set.add(val)
            elif left == 1:
                childL.append(val)
                childL_set.add(val)
            left -= 1

        elif v in childL_set:
            val = ind1 + 2
            childL.append(val)
            childL_set.add(val)

        elif v in childR_set:
            val = ind1 + 2
            childR.append(val)
            childR_set.add(val)

    return {"childL": childL, "childR": childR}


def beta_BF_numden_from_encod(myencod: List[int]) -> Tuple[List[int], List[int]]:
    """
    Returns (num, den) lists exactly as in the R code.
    """
    n = len(myencod) + 2

    num: List[int] = []
    den: List[int] = []

    # R: for(ind1 in 4:n)  (ind1 is size of tree)
    for ind1 in range(4, n + 1):
        # R: for(ind2 in (ind1-1):2) descending
        for ind2 in range(ind1 - 1, 1, -1):  # down to 2 inclusive
            # R: child_seq(myencod[1:(ind1-2)], ind2)
            prefix = myencod[: (ind1 - 2)]
            childs = child_seq(prefix, ind2)
            childL = childs["childL"]
            childR = childs["childR"]

            if ind1 in childL:
                l = len(childL)
                r = len(childR) + 1
                if not (l == 1 and r == 1):
                    num.append(l)
                    den.append(l + r)

            elif ind1 in childR:
                l = len(childL) + 1
                r = len(childR)
                if not (l == 1 and r == 1):
                    num.append(r)
                    den.append(l + r)

    return num, den


def beta_BF_likelihood(Fmat: np.ndarray, betas: ArrayLike = 0.0, return_log: bool = False) -> np.ndarray:
    """
    Blum & Francois (2006) Beta-splitting likelihood as implemented in your R code.

    Args:
        Fmat : np.ndarray
               (n-1) x (n-1) F-matrix.
        betas : scalar or array-like
                One or many beta values.
        return_log : If True, return log-likelihoods (more stable).

    Returns
        Likelihoods (or log-likelihoods) for each beta (np.ndarray).
    """
    Fmat = np.asarray(Fmat)
    n = Fmat.shape[1] + 1

    betas_arr = np.atleast_1d(np.asarray(betas, dtype=float))

    if n <= 3:
        out = np.ones_like(betas_arr)
        return np.log(out) if return_log else out

    enc = my_encod(Fmat)
    num, den = beta_BF_numden_from_encod(enc)

    num_arr = np.asarray(num, dtype=float)
    den_arr = np.asarray(den, dtype=float)

    if return_log:
        # vectorized log-product over betas
        beta_mat = betas_arr.reshape(-1, 1)  # (m, 1)
        log_terms = np.log(beta_mat + num_arr.reshape(1, -1)) - np.log(2.0 * beta_mat + den_arr.reshape(1, -1))
        return log_terms.sum(axis=1)
    else:
        vals = []
        for b in betas_arr:
            vals.append(np.prod((b + num_arr) / (2.0 * b + den_arr)))
        return np.asarray(vals, dtype=float)


def get_mle_beta(Fmat, bounds=(-0.99, 100.0)):
    """
    Finds the Maximum Likelihood Estimate (MLE) for beta given a single F-matrix.

    Args:
        Fmat (np.ndarray): The F-matrix (shape: n-1 x n-1).
        bounds (tuple): Search range for beta.
                        Lower bound usually > -1 (for B-F).

    Returns:
        float: The optimal beta value.
    """
    # 1. Define the objective function (Negative Log Likelihood)
    # We use negative because optimizers minimize, but we want to maximize.
    def negative_log_likelihood(beta):
        # Handle the edge case where the optimizer tries exactly -2 or lower
        if beta <= -1:
            return 1e9

        # Get log-likelihood
        # Note: We wrap beta in a list because your function expects array-like
        ll = beta_BF_likelihood(Fmat, betas=[beta], return_log=True)
        return -ll[0] # Return scalar negative log-likelihood

    # 2. Optimize
    # 'bounded' method is robust for 1D scalar optimization within a range
    result = minimize_scalar(
        negative_log_likelihood,
        bounds=bounds,
        method='bounded'
    )

    if result.success:
        return result.x
    else:
        print(f"Warning: Optimization failed for matrix. Message: {result.message}")
        return np.nan


def simulated_beta_MLEs(csv_path, bounds=(-0.99, 100.0)):
    """
    Compute beta MLEs for each tree in a simulated bij CSV.

    Args:
        csv_path (str): path to a CSV file with one row per bij vector.
        bounds (tuple): optimization bounds passed to get_mle_beta.

    Returns:
        np.ndarray: estimated beta value for each row in the CSV.
    """
    bij_df = pd.read_csv(csv_path)
    bij_array = bij_df.to_numpy(dtype=float)

    mle_beta_vec = []
    for row in bij_array:
        fij_mat = bij_vec_to_Fij_mat(row)
        mle_beta = get_mle_beta(fij_mat, bounds=bounds)
        mle_beta_vec.append(mle_beta)

    return np.asarray(mle_beta_vec, dtype=float)



