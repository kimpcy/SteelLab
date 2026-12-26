import numpy as np
import pandas as pd
from steel import FEATURES

def screen(values, reference, models):
    x = pd.DataFrame([values], columns=FEATURES).astype(float)
    if not np.isfinite(x.to_numpy()).all() or (x < 0).any().any() or x.sum(axis=1).iloc[0] >= 100:
        raise ValueError("Composition must be finite, nonnegative and total below 100 wt%.")
    lo, hi = reference[FEATURES].min(), reference[FEATURES].max()
    if ((x.iloc[0] < lo) | (x.iloc[0] > hi)).any():
        raise ValueError("Outside observed elemental ranges.")
    span = (hi - lo).replace(0, 1)
    distance = np.sqrt((((reference[FEATURES] - x.iloc[0]) / span) ** 2).sum(axis=1))
    return {k: float(m.predict(x)[0]) for k, m in models.items()}, float(distance.min())
