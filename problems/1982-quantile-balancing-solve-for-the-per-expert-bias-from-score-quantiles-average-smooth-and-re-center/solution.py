import numpy as np

def qb_route(scores: np.ndarray, beta: np.ndarray, k: int):
    scores = np.asarray(scores, dtype=float)
    beta = np.asarray(beta, dtype=float)
    T, N = scores.shape
    
    if (T * k) % N != 0:
        raise ValueError(f"T * k ({T * k}) must be divisible by N ({N}).")
    
    C = (T * k) // N
    
    # Adjusted scores: s_{t,e} - beta_e
    adj = scores - beta[None, :]
    
    # Sort descending by adjusted score, breaking ties with lower expert index first
    # np.argsort sorts ascending, so we sort (-adj) using stable mergesort/timsort
    order = np.argsort(-adj, axis=1, kind='stable')
    
    # Top-k expert indices per token
    idx = order[:, :k]
    
    # a_t: the (k+1)-th largest adjusted score per token
    # If k == N, no runner-up exists; otherwise take the k-th index (0-based)
    if k < N:
        runner_up_idx = order[:, k]
        a_t = adj[np.arange(T), runner_up_idx]
    else:
        a_t = np.full(T, -np.inf)
        
    # Margins: s_{t,e} - a_t
    margins = scores - a_t[:, None]
    
    # beta_e^local: (C + 1)-th largest value over tokens of (s_{t,e} - a_t)
    # Sorting ascending along axis=0 puts the (C + 1)-th largest at index (T - 1 - C)
    sorted_margins = np.sort(margins, axis=0)
    beta_local = sorted_margins[T - 1 - C, :]
    
    return idx, beta_local


def qb_train(steps, k: int, ema: float = 0.0):
    r4 = lambda a: (np.round(np.asarray(a, dtype=float), 4) + 0.0).tolist()
    
    # Infer N from the first micro-batch of the first global batch
    N = np.asarray(steps[0][0]).shape[1]
    beta = np.zeros(N, dtype=float)
    
    global_maxvio_list = []
    micro_maxvio_list = []
    
    for global_batch in steps:
        global_counts = np.zeros(N, dtype=float)
        micro_maxvios = []
        beta_locals = []
        
        for micro_scores in global_batch:
            micro_scores = np.asarray(micro_scores, dtype=float)
            idx, beta_local = qb_route(micro_scores, beta, k)
            
            # Count expert assignments in this micro-batch
            counts = np.bincount(idx.ravel(), minlength=N).astype(float)
            global_counts += counts
            beta_locals.append(beta_local)
            
            # Micro-batch MaxVio: max_e (c_e / c_bar - 1)
            c_bar_micro = counts.mean()
            micro_maxvios.append(np.max(counts / c_bar_micro - 1.0))
            
        # Global-batch MaxVio
        c_bar_global = global_counts.mean()
        global_maxvio = np.max(global_counts / c_bar_global - 1.0)
        
        global_maxvio_list.append(r4(global_maxvio))
        micro_maxvio_list.append(r4(np.mean(micro_maxvios)))
        
        # Average local biases, apply EMA smoothing, and re-center to zero-sum
        beta_bar = np.mean(beta_locals, axis=0)
        beta = ema * beta + (1.0 - ema) * beta_bar
        beta -= np.mean(beta)
        
    return {
        "global_maxvio": global_maxvio_list,
        "micro_maxvio": micro_maxvio_list,
        "beta": r4(beta),
    }

