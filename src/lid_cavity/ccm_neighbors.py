"""Exact CCM neighbours on original times, independent of library row order.

pyEDM 2.3.1's exclusion code uses lib_i[0]/lib_i[-1] as temporal bounds,
but CCM draws an unordered random library. Avoid that assumption and its
fallback to unexcluded neighbours. Retain pyEDM embedding, sampling, weights,
projection and scoring; replace only the neighbour search on each instance.
"""

from types import MethodType

import numpy as np
from scipy.spatial.distance import cdist


def install_strict_neighbors(simplex, *, max_cache_entries=32_000_000):
    """Cache exact distances once, enforce exclusion on EVERY library resample."""
    anchors = simplex.lib_i.copy()
    predictions = simplex.pred_i.copy()
    cloud = simplex.Embedding.to_numpy()
    distance = None
    if len(predictions) * len(anchors) <= max_cache_entries:
        distance = cdist(cloud[predictions], cloud[anchors])
        distance[np.abs(predictions[:, None] - anchors) <= simplex.exclusionRadius] = np.inf
    lookup = np.full(len(cloud), -1, dtype=int)
    lookup[anchors] = np.arange(len(anchors))

    def find_neighbors(self):
        # Sorting makes tied selections independent of the random draw's order.
        library = np.sort(self.lib_i)
        columns = lookup[library]
        if np.any(columns < 0):
            raise ValueError("library anchor not in the original supported library")
        if self.knn > len(library):
            raise ValueError("library smaller than required neighbour count")
        if distance is None:
            nearest_chunks, selected_chunks = [], []
            for start in range(0, len(predictions), 512):
                p_chunk = predictions[start : start + 512]
                d_chunk = cdist(cloud[p_chunk], cloud[library])
                d_chunk[np.abs(p_chunk[:, None] - library) <= self.exclusionRadius] = np.inf
                n_idx = np.argpartition(d_chunk, self.knn - 1, axis=1)[:, : self.knn]
                s_val = np.take_along_axis(d_chunk, n_idx, axis=1)
                ord_idx = np.argsort(s_val, axis=1, kind="stable")
                nearest_chunks.append(np.take_along_axis(n_idx, ord_idx, axis=1))
                selected_chunks.append(np.take_along_axis(s_val, ord_idx, axis=1))
            nearest = np.vstack(nearest_chunks)
            selected = np.vstack(selected_chunks)
        else:
            d = distance[:, columns]
            nearest = np.argpartition(d, self.knn - 1, axis=1)[:, : self.knn]
            selected = np.take_along_axis(d, nearest, axis=1)
            order = np.argsort(selected, axis=1, kind="stable")
            nearest = np.take_along_axis(nearest, order, axis=1)
            selected = np.take_along_axis(selected, order, axis=1)
        if not np.isfinite(selected).all():
            raise ValueError("insufficient neighbours outside temporal exclusion; no fallback")
        self.knn_neighbors = library[nearest]
        self.knn_distances = selected
        if np.any(np.abs(predictions[:, None] - self.knn_neighbors) <= self.exclusionRadius):
            raise AssertionError("temporal exclusion violated")

    simplex.FindNeighbors = MethodType(find_neighbors, simplex)


def strict_ccm(**kwargs):
    """pyEDM 2.3.1 CCM with an instance-local exact, strict neighbour search."""
    from pyEDM.CCM import CCM

    kwargs.pop("showPlot", None)
    instance = CCM(**kwargs)
    try:
        for simplex in (instance.FwdMap, instance.RevMap):
            simplex.EmbedData()
            simplex.RemoveNan()
            install_strict_neighbors(simplex)
        instance.Project()
        return instance.libMeans
    finally:
        # Release potentially large cached arrays immediately (bound method cycles).
        for simplex in (instance.FwdMap, instance.RevMap):
            if "FindNeighbors" in simplex.__dict__:
                del simplex.FindNeighbors
