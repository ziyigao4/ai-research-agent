"""Protected evaluation code."""

import numpy as np


def metrics(y_true, y_pred) -> dict[str, float]:
    return {"accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))}
