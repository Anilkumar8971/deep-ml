import numpy as np


def _sigmoid(z):
    z = np.asarray(z, dtype=float)
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def laplace_logreg(X, y, prior_var, n_iter=50):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    _, D = X.shape

    w = np.zeros(D, dtype=float)
    prior_prec = np.eye(D, dtype=float) / prior_var

    for _ in range(n_iter):
        mu = _sigmoid(X @ w)
        s = mu * (1.0 - mu)

        # Gradient and negative Hessian of the log posterior
        grad = X.T @ (y - mu) - w / prior_var
        H = (X.T * s) @ X + prior_prec

        step = np.linalg.solve(H, grad)
        w = w + step

        if np.linalg.norm(step) < 1e-12:
            break

    # Evaluate posterior covariance Sigma = H^{-1} at the final MAP estimate
    mu = _sigmoid(X @ w)
    s = mu * (1.0 - mu)
    H = (X.T * s) @ X + prior_prec
    Sigma = np.linalg.inv(H)

    return w, Sigma


def predictive(X_test, w_map, Sigma, method, n_samples=1000, seed=0):
    X_test = np.asarray(X_test, dtype=float)
    w_map = np.asarray(w_map, dtype=float)
    Sigma = np.asarray(Sigma, dtype=float)

    if method == "plugin":
        return _sigmoid(X_test @ w_map)

    if method == "mc":
        rng = np.random.default_rng(seed)
        D = w_map.shape[0]
        Z = rng.standard_normal((n_samples, D))
        L = np.linalg.cholesky(Sigma)
        # Rows of W are w_s = w_map + L @ z_s
        W = w_map + Z @ L.T
        return _sigmoid(X_test @ W.T).mean(axis=1)

    if method == "probit":
        m = X_test @ w_map
        v = np.sum((X_test @ Sigma) * X_test, axis=1)
        kappa = 1.0 / np.sqrt(1.0 + (np.pi * v) / 8.0)
        return _sigmoid(kappa * m)

    raise ValueError(f"Unknown predictive method: {method!r}")
