"""All the linear algebra used by the project (pure NumPy, no ML libraries)."""
import numpy as np


# ---------- Modules 1 & 3: vectors and matrices ----------
def to_matrix(df, columns):
    """Each student is a row vector; all students together form an m x n matrix."""
    return df[columns].to_numpy(dtype=float)


# ---------- Module 2: independence, basis, dimension ----------
def basis_columns(A):
    """Indices of linearly independent columns (a basis of the column space).
    A column is kept only if it increases the rank of the columns kept so far."""
    kept = []
    for j in range(A.shape[1]):
        if np.linalg.matrix_rank(A[:, kept + [j]]) == len(kept) + 1:
            kept.append(j)
    return kept


# ---------- Module 4: linear transformations ----------
def fit_scaler(X):
    mean, std = X.mean(axis=0), X.std(axis=0)
    std[std == 0] = 1.0          # avoid dividing by zero for constant columns
    return mean, std


def standardize(X, mean, std):
    """z = D^-1 (x - mean), where D is the diagonal matrix of standard deviations."""
    return (X - mean) @ np.diag(1.0 / std)


def rank_nullity(T):
    """Rank-Nullity Theorem: rank(T) + nullity(T) = number of input dimensions."""
    rank = int(np.linalg.matrix_rank(T))
    return rank, T.shape[1] - rank


# ---------- Module 5: systems of linear equations ----------
def gaussian_elimination(A, b):
    """Solve Ax = b using Gaussian elimination with partial pivoting."""
    A, b = np.array(A, dtype=float), np.array(b, dtype=float)
    n = len(b)
    for k in range(n):
        p = k + np.argmax(np.abs(A[k:, k]))
        if abs(A[p, k]) < 1e-10:
            raise ValueError("Matrix is singular: no unique solution.")
        A[[k, p]], b[[k, p]] = A[[p, k]], b[[p, k]]
        for i in range(k + 1, n):
            factor = A[i, k] / A[k, k]
            A[i, k:] -= factor * A[k, k:]
            b[i] -= factor * b[k]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):          # back substitution
        x[i] = (b[i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i]
    return x


def gauss_seidel(A, b, tol=1e-8, max_iter=20000):
    """Iterative solver. Converges here because X^T X is symmetric positive definite."""
    x = np.zeros(len(b))
    for it in range(1, max_iter + 1):
        old = x.copy()
        for i in range(len(b)):
            x[i] = (b[i] - A[i, :i] @ x[:i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i]
        if np.max(np.abs(x - old)) < tol:
            return x, it, True
    return x, max_iter, False


class LinearModel:
    """Least-squares prediction: solve the normal equations (X^T X) w = X^T y."""

    def fit(self, X, y):
        self.mean, self.std = fit_scaler(X)
        Z = standardize(X, self.mean, self.std)
        Z = np.column_stack([np.ones(len(Z)), Z])   # column of 1s = intercept
        self.cols = basis_columns(Z)                # drop dependent features
        B = Z[:, self.cols]
        self.A, self.b = B.T @ B, B.T @ y
        self.w = gaussian_elimination(self.A, self.b)
        return self

    def predict(self, X):
        Z = standardize(X, self.mean, self.std)
        Z = np.column_stack([np.ones(len(Z)), Z])
        return np.clip(Z[:, self.cols] @ self.w, 0, 100)


# ---------- Module 6: eigenvalues and eigenvectors ----------
def eigen_patterns(X):
    """Eigen-decomposition of the correlation matrix of the features."""
    Z = standardize(X, *fit_scaler(X))
    C = Z.T @ Z / len(Z)
    values, vectors = np.linalg.eigh(C)          # C is symmetric
    order = np.argsort(values)[::-1]             # largest first
    return C, values[order], vectors[:, order]


# ---------- Module 10: SVD ----------
def svd_reduce(X, k):
    """Return k-dimensional student coordinates, singular values,
    the share of information retained and the reconstruction error."""
    Z = standardize(X, *fit_scaler(X))
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    coords = U[:, :k] * S[:k]
    Z_k = coords @ Vt[:k]                        # best rank-k approximation
    retained = np.sum(S[:k] ** 2) / np.sum(S ** 2)
    error = np.linalg.norm(Z - Z_k)
    return coords, S, retained, error
