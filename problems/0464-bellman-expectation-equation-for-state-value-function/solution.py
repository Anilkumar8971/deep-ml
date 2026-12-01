import numpy as np


def bellman_expectation_value(P, R, policy, gamma):
    """
    Compute the state-value function V^pi for a given policy using
    the Bellman expectation equation.
    
    Args:
        P: Transition probabilities, shape (num_states, num_actions, num_states)
        R: Rewards, shape (num_states, num_actions, num_states)
        policy: Stochastic policy, shape (num_states, num_actions)
        gamma: Discount factor
    
    Returns:
        State-value function as numpy array of shape (num_states,)
    """
    P = np.asarray(P, dtype=float)
    R = np.asarray(R, dtype=float)
    policy = np.asarray(policy, dtype=float)

    num_states = P.shape[0]

    # Policy-weighted transition matrix P^pi[s, s'] = sum_a pi(a|s) * P(s'|s, a)
    P_pi = np.einsum("sa,san->sn", policy, P)

    # Expected immediate reward R^pi[s] = sum_a pi(a|s) * sum_{s'} P(s'|s, a) * R(s, a, s')
    R_pi = np.einsum("sa,san,san->s", policy, P, R)

    # Solve (I - gamma * P^pi) * V^pi = R^pi
    A = np.eye(num_states) - gamma * P_pi
    return np.linalg.solve(A, R_pi)