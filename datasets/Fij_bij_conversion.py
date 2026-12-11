import numpy as np

def Fij_vec_to_mat(Fij_vec):
    """
    Reconstructs a full k x k F-matrix from a flattened vector containing only
    the elements strictly below the subdiagonal. (k = ntip - 1)

    Args:
        Fij_vec (np.array): Flattened vector containing elements Fij
                             where i > j + 1.
                             The length L must satisfy L = (k-1)(k-2)/2.

    Returns:
        Fij_mat (np.array): The reconstructed k x k lower-triangular matrix.
                            - Upper triangle (i < j) is 0.
                            - Diagonal (i == j) is fixed to [2, 3, ..., k+1].
                            - Subdiagonal (i == j + 1) is fixed to [1, 2, ..., k-1].
                            - Deep lower triangle is filled from the input vector.
    """
    # Calculate matrix dimension k
    k = int((3 + np.sqrt(1 + 8 * len(Fij_vec))) / 2)

    Fij_mat = np.zeros((k, k))

    # 2. Fill Fixed Diagonal: 2, 3, ..., k+1
    idx_diag = np.arange(k)
    Fij_mat[idx_diag, idx_diag] = idx_diag + 2.0

    # 3. Fill Fixed Sub-diagonal: 1, 2, ..., k-1
    idx_sub_r = np.arange(1, k)
    idx_sub_c = np.arange(0, k-1)
    Fij_mat[idx_sub_r, idx_sub_c] = idx_sub_c + 1.0

    # 4. Fill Deep Lower Triangle (Column-Wise)
    vector_idx = 0
    for c in range(k):
        # only rows strictly below subdiagonal: r > c + 1
        for r in range(c + 2, k):
            Fij_mat[r, c] = Fij_vec[vector_idx]
            vector_idx += 1

    return Fij_mat


def Fij_mat_to_vec(Fij_mat):
    """
    Flattens the deep lower triangle of a k x k F-matrix into a vector in a column-wise manner. 
    Only the elements strictly below the subdiagonal are included in the output vector.

    Args:
        Fij_mat (np.array): A k x k lower-triangular matrix.
 
    Returns:
        Fij_vec (np.array): Flattened vector containing elements Fij
                             where i > j + 1.
    """
    k = Fij_mat.shape[0]
    Fij_vec = np.array([])

    for c in range(k):
        for r in range(c + 2, k):
            Fij_vec = np.append(Fij_vec, Fij_mat[r, c])

    return Fij_vec


def Fij_mat_to_bij_vec(Fij_mat):
    """
    Converts a k x k lower-triangular F-matrix into a corresponding bij-vector.

    Args:
        Fij_mat (np.array): A k x k lower-triangular matrix.

    Returns:
        bij_vec (np.array): Vector of the same shape as Fij_vec containing
                            encoded bij values:
                            - 0.5 if the corresponding entry is uniquely
                              determined by the constraints,
                            - 1 if the entry equals the upper feasible bound,
                            - 0 otherwise.
    """
    k = Fij_mat.shape[0]
    bij_vec = np.zeros((k - 1) * (k - 2) // 2)
    entry_idx = 0
    
    # Column-major order: iterate columns first, then rows within each column
    for j in range(k):
        for i in range(j + 2, k):  # i > j + 1 (strictly below subdiagonal)
            if j == 0:
                top = Fij_mat[i-1, 0]
                curr = Fij_mat[i, 0]
                
                if top == 0:
                    bij_vec[entry_idx] = 0.5
                elif curr == top:
                    bij_vec[entry_idx] = 1
                else:                    
                    bij_vec[entry_idx] = 0

            else:
                # Internal columns (j >= 1)
                top = Fij_mat[i-1, j]
                left = Fij_mat[i, j-1]
                top_left = Fij_mat[i-1, j-1]
                curr = Fij_mat[i, j]
                
                U_ij = np.minimum(top, left + top - top_left)
                L_ij = np.maximum(left, np.maximum(top - 1, left + top - top_left - 1))
                
                if U_ij == L_ij:
                    bij_vec[entry_idx] = 0.5
                elif curr == U_ij:
                    bij_vec[entry_idx] = 1
                else:
                    bij_vec[entry_idx] = 0
            
            entry_idx += 1

    return bij_vec


def Fij_vec_to_bij_vec(Fij_vec):
    """
    Converts a flattened F-matrix vector representation into the corresponding
    bij-vector representation.

    The input vector represents the entries of an F-matrix strictly below the
    subdiagonal, stored in column-major order. For each entry Fij, the
    corresponding bij value is determined from local constraints involving
    neighboring matrix entries.

    Args:
        Fij_vec (np.array): Flattened vector containing elements F[i,j]
                            where i > j + 1, stored in column-major order.
                            The length L must satisfy L = (k-1)(k-2)/2 for
                            some matrix dimension k.

    Returns:
        bij_vec (np.array): Vector of the same shape as Fij_vec containing
                            encoded bij values.
    """
    Fij_mat = Fij_vec_to_mat(Fij_vec)
    return Fij_mat_to_bij_vec(Fij_mat)


def bij_vec_to_Fij_mat(bij_vec):
    """
    Converts a bij-vector representation back into the corresponding F-matrix.

    Args:
        bij_vec (np.array): Vector containing encoded bij values.

    Returns:
        Fij_mat (np.array): The reconstructed k x k lower-triangular matrix.
    """
    # Calculate matrix dimension k from bij_vec length
    k = int((3 + np.sqrt(1 + 8 * len(bij_vec))) / 2)

    Fij_mat = np.zeros((k, k))

    # Fill Fixed Diagonal: 2, 3, ..., k+1
    idx_diag = np.arange(k)
    Fij_mat[idx_diag, idx_diag] = idx_diag + 2.0

    # Fill Fixed Sub-diagonal: 1, 2, ..., k-1
    idx_sub_r = np.arange(1, k)
    idx_sub_c = np.arange(0, k-1)
    Fij_mat[idx_sub_r, idx_sub_c] = idx_sub_c + 1.0

    # Fill Deep Lower Triangle (Column-Wise) using bij_vec
    entry_idx = 0
    for j in range(k - 1):
        for i in range(j + 2, k):
            bij = bij_vec[entry_idx]

            if j == 0:
                # First column (j = 0)
                top = Fij_mat[i-1, 0]
                if bij == 0.5:
                    Fij_mat[i, 0] = 0
                elif bij == 1:
                    Fij_mat[i, 0] = top
                else:
                    Fij_mat[i, 0] = top - 1

            else:
                # Internal columns (j >= 1)
                top = Fij_mat[i-1, j]
                left = Fij_mat[i, j-1]
                top_left = Fij_mat[i-1, j-1]

                if bij == 0.5 or bij == 1:
                    Uij = np.minimum(top, left + top - top_left)
                    Fij_mat[i, j] = Uij
                else: # bij == 0
                    Lij = np.maximum(left, np.maximum(top - 1, left + top - top_left - 1))
                    Fij_mat[i, j] = Lij

            entry_idx += 1

    return Fij_mat


def bij_vec_to_Fij_vec(bij_vec):
    """
    Converts a bij-vector representation back into the corresponding flattened
    F-matrix vector representation.

    Args:
        bij_vec (np.array): Vector containing encoded bij values.

    Returns:
        Fij_vec (np.array): The reconstructed flattened F-matrix vector.
    """
    Fij_mat = bij_vec_to_Fij_mat(bij_vec)
    return Fij_mat_to_vec(Fij_mat)


def Fij_vecs_to_bij_vecs(Fij_vecs):
    """
    Applies Fij_vec_to_bij_vec row-wise to a 2D array.

    Args:
        Fij_vecs (np.array): 2D array where each row is a flattened
                              F-matrix vector representation.

    Returns:
        bij_vecs (np.array): 2D array where each row contains the
                              corresponding bij-vector representation.
    """
    return np.array([
        Fij_vec_to_bij_vec(row)
        for row in Fij_vecs
    ])


def bij_vecs_to_Fij_vecs(bij_vecs):
    """
    Applies bij_vec_to_Fij_vec row-wise to a 2D array.

    Args:
        bij_vecs (np.array): 2D array where each row is a 
                              bij-vector representation.

    Returns:
        Fij_vecs (np.array): 2D array where each row contains the
                              corresponding F-matrix vector representation.
    """
    return np.array([
        bij_vec_to_Fij_vec(row)
        for row in bij_vecs
    ])