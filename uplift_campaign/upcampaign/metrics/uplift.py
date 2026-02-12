import numpy as np

def uplift_at_k(
    score: np.ndarray,
    treatment: np.ndarray,
    y: np.ndarray,
    k: float = 0.3
    ) -> float:
    order = np.argsort(score)[::-1]

    n = int(len(order) * k)

    yt = y[order][treatment[order] == 1][:n].mean()
    yc = y[order][treatment[order] == 0][:n].mean()

    return yt - yc