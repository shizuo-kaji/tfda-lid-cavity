"""Past-delay embedding with explicit anchor indices."""

import numpy as np

from .validation import numeric_series, positive_int


def delay_embed(series, *, dimension=3, delay=1, stride=1):
    """Return (vectors, anchors); row k = [x[t], x[t-delay], ...].

    dimension counts lags, so a d-channel input has dimension*d output columns.
    """
    dimension = positive_int(dimension, "dimension")
    delay = positive_int(delay, "delay")
    stride = positive_int(stride, "stride")
    x = numeric_series(series)
    anchors = np.arange((dimension - 1) * delay, len(x), stride)
    if not len(anchors):
        raise ValueError("series is too short for the requested embedding")
    indices = anchors[:, None] - np.arange(dimension) * delay
    return x[indices].reshape(len(anchors), -1), anchors
