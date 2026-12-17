"""The pairwise KDE proposal from MorphZ 0.4.4, for Python 3.9."""

# Adapted from MorphZ under the BSD 3-Clause License.
# Copyright (c) 2025, morphZ authors. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

import warnings
from itertools import combinations

import numpy as np
from scipy.stats import gaussian_kde


def _loo_log_density(points, rng):
    """Score candidate groups with MorphZ's leave-one-out density convention."""
    data = points
    for jitter_scale in (1e-9, 1e-8):
        try:
            kde = gaussian_kde(data, bw_method="silverman")
            break
        except np.linalg.LinAlgError:
            warnings.warn(
                "Singular covariance while scoring a Morph group. Retrying with jitter.",
                RuntimeWarning,
                stacklevel=2,
            )
            data = data + rng.normal(scale=jitter_scale, size=data.shape)
    else:
        kde = gaussian_kde(data, bw_method="silverman")
    ndim, n = points.shape
    # Retain MorphZ 0.4.4's self-term formula so pair rankings agree.
    kernel_at_zero = 1.0 / np.sqrt((2 * np.pi) ** ndim * np.linalg.det(kde.covariance))
    densities = (n * kde.evaluate(points) - kernel_at_zero * (1.0 / n)) / (n - 1)
    return np.log(np.maximum(densities, 1e-300))


def _select_groups(data, names, seed):
    ndim = len(names)
    if ndim == 1:
        return [], list(names)

    # MorphZ thins the scoring rows at high dimension and fits on all input rows.
    score_data = data
    if ndim >= 15:
        cap = 100 if ndim >= 100 else 200 if ndim >= 75 else 300
        if len(data) > cap:
            indices = np.random.default_rng(seed).choice(len(data), cap, replace=False)
            score_data = data[indices]

    points = np.ascontiguousarray(score_data).T
    rng = np.random.default_rng(seed)
    marginals = [_loo_log_density(points[[i]], rng) for i in range(ndim)]
    ranked_pairs = []
    for i, j in combinations(range(ndim), 2):
        joint = _loo_log_density(points[[i, j]], rng)
        score = max(0.0, float(np.mean(joint - (marginals[i] + marginals[j]))))
        ranked_pairs.append((tuple(sorted((names[i], names[j]))), score))

    remaining = set(names)
    groups = []
    for pair, score in sorted(ranked_pairs, key=lambda entry: -entry[1]):
        if remaining.issuperset(pair):
            groups.append({"names": pair, "tc": score})
            remaining.difference_update(pair)
    return groups, sorted(remaining)


class SciPyMorphGroup:
    """Fit the same disjoint pairs and singletons using SciPy directly."""

    def __init__(self, data, names, bandwidth, seed):
        self.ndim = len(names)
        self.groups, self.singles = _select_groups(data, names, seed)
        columns = {name: index for index, name in enumerate(names)}
        self.group_kdes = []
        for group in self.groups:
            pair = group["names"]
            indices = tuple(columns[name] for name in pair)
            factor = bandwidth
            if isinstance(bandwidth, dict):
                factor = np.exp(np.mean(np.log([bandwidth[name] for name in pair])))
            kde = gaussian_kde(data[:, list(indices)].T.copy(), bw_method=factor)
            self.group_kdes.append({**group, "indices": indices, "kde": kde})

        self.single_kdes = {}
        for name in self.singles:
            index = columns[name]
            factor = bandwidth[name] if isinstance(bandwidth, dict) else bandwidth
            kde = gaussian_kde(data[:, [index]].T.copy(), bw_method=factor)
            self.single_kdes[name] = {"index": index, "kde": kde}

    def _blocks(self):
        for group in self.group_kdes:
            yield list(group["indices"]), group["kde"]
        for info in self.single_kdes.values():
            yield [info["index"]], info["kde"]

    def logpdf(self, coordinates):
        log_density = np.zeros(coordinates.shape[1])
        for indices, kde in self._blocks():
            log_density += kde.logpdf(coordinates[indices, :])
        return log_density

    def resample(self, n, random_state):
        rng = np.random.RandomState(random_state)
        samples = np.empty((n, self.ndim))
        for indices, kde in self._blocks():
            samples[:, indices] = kde.resample(n, seed=rng).T
        return samples
