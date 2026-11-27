# Cell 1
import numpy as np

def feature_density_approximation(
    train_states: np.ndarray,
    train_values: np.ndarray,
    test_states: np.ndarray,
    test_values: np.ndarray,
    n_centers: int,
    sigma: float
) -> dict:
    """
    Approximate a value function using RBF features and evaluate quality.
    """
    train_states = np.asarray(train_states, dtype=float)
    train_values = np.asarray(train_values, dtype=float)
    test_states = np.asarray(test_states, dtype=float)
    test_values = np.asarray(test_values, dtype=float)

    # 1. Place RBF centers uniformly across [0, 1]
    if n_centers == 1:
        centers = np.array([0.5])
    else:
        centers = np.linspace(0.0, 1.0, n_centers)

    # 2. Compute RBF feature matrix for a given set of states
    def compute_rbf_features(states: np.ndarray) -> np.ndarray:
        # Broadcast difference: (n_states, 1) - (1, n_centers) -> (n_states, n_centers)
        sq_dist = (states[:, None] - centers[None, :]) ** 2
        return np.exp(-sq_dist / (2.0 * (sigma ** 2)))

    Phi_train = compute_rbf_features(train_states)

    # 3. Fit weights using linear least squares
    weights, _, _, _ = np.linalg.lstsq(Phi_train, train_values, rcond=None)

    # 4. Evaluate on test states and compute RMSE
    Phi_test = compute_rbf_features(test_states)
    predictions = Phi_test @ weights
    rmse = np.sqrt(np.mean((predictions - test_values) ** 2))

    # 5. Return rounded results as standard Python lists/floats
    return {
        'centers': np.round(centers, 4).tolist(),
        'weights': np.round(weights, 4).tolist(),
        'predictions': np.round(predictions, 4).tolist(),
        'rmse': round(float(rmse), 4)
    }