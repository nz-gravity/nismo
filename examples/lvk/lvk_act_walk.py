"""Configurable chain target for Bilby 2.8.2's Dynesty 3 act-walk.

The sample/build_cache methods are adapted from Bilby's dynesty3_utils.py.
ACT estimation and proposal generation remain Bilby's implementation. Changes:
expose the 50-ACT target, isolate the cache, and account for all likelihood calls.
This adapter is for the serial LVK demo; it requires Dynesty >= 3.
"""

# MIT License
#
# Copyright (c) 2018 Paul D. Lasky
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from typing import ClassVar

import numpy as np
from bilby.core.sampler.dynesty3_utils import (
    ACTTrackingEnsembleWalk,
    _get_proposal_kwargs,
    apply_boundaries_,
    proposal_funcs,
)
from bilby.core.utils.log import logger
from dynesty.internal_samplers import SamplerReturn
from dynesty.utils import SamplerHistoryItem


class ConfigurableACTWalk(ACTTrackingEnsembleWalk):
    """Use act_nact for chain length and Bilby's nact for cache thinning."""

    _cache: ClassVar[list] = []

    def __init__(self, *, act_nact=50, nact=2, maxmcmc=5000, **kwargs):
        if not isinstance(act_nact, int) or act_nact < 1:
            raise ValueError("act_nact must be a positive integer")
        if not isinstance(nact, int) or not 0 < nact < act_nact:
            raise ValueError("nact must be positive and smaller than act_nact")
        if not isinstance(maxmcmc, int) or maxmcmc < 1:
            raise ValueError("maxmcmc must be a positive integer")
        super().__init__(nact=nact, maxmcmc=maxmcmc, **kwargs)
        self.input_kwargs["act_nact"] = act_nact
        self.maxmcmc = maxmcmc * act_nact
        self.sampler_kwargs["maxmcmc"] = self.maxmcmc
        self.sampler_kwargs["act_nact"] = act_nact

    @staticmethod
    def sample(args):
        cache = ConfigurableACTWalk._cache
        if args.kwargs.get("rebuild", False):
            logger.debug(f"Force rebuilding cache with {len(cache)}.")
            cache.clear()
        if len(cache) == 0:
            ConfigurableACTWalk.build_cache(args)

        discarded_calls = 0
        discarded_history = []
        while len(cache) > 0 and cache[0][2] <= args.loglstar:
            state = cache.pop(0)
            discarded_calls += state[3]
            discarded_history.extend(state[5])

        if len(cache) == 0:
            current_u, current_v, logl, _, blob, _ = state
            ncall = 0
            evaluation_history = []
        else:
            current_u, current_v, logl, ncall, blob, evaluation_history = cache.pop(0)

        ncall += discarded_calls
        evaluation_history = discarded_history + evaluation_history
        blob = dict(blob, remaining=len(cache))
        logger.debug(f"Returning point from cache with {len(cache)} remaining")
        return SamplerReturn(
            u=current_u,
            v=current_v,
            logl=logl,
            tuning_info=blob,
            ncalls=ncall,
            proposal_stats=blob,
            evaluation_history=evaluation_history,
        )

    @staticmethod
    def build_cache(args):
        # Bounds
        periodic = args.kwargs.get("periodic", None)
        reflective = args.kwargs.get("reflective", None)
        boundary_kwargs = dict(periodic=periodic, reflective=reflective)

        proposals, common_kwargs, proposal_kwargs = _get_proposal_kwargs(args)

        # Setup
        current_u = args.u
        old_act = args.kwargs.get("act", 100)
        check_interval = ConfigurableACTWalk.integer_act(old_act)
        target_nact = args.kwargs["act_nact"]
        next_check = check_interval
        maxmcmc = args.kwargs.get("maxmcmc", 5000)
        evaluation_history = list()

        # Initialize internal variables
        current_v = args.prior_transform(np.array(current_u))
        logl = args.loglikelihood(np.array(current_v))
        evaluation_history.append(
            SamplerHistoryItem(u=current_u, v=current_v, logl=logl)
        )
        accept = 0
        reject = 0
        nfail = 0
        ncall = 1
        act = np.inf
        u_list = list()
        v_list = list()
        logl_list = list()
        most_failures = 0
        current_failures = 0

        iteration = 0
        while iteration < min(target_nact * act, maxmcmc):
            iteration += 1

            prop = proposals[iteration % len(proposals)]
            u_prop = proposal_funcs[prop](
                u=current_u, **common_kwargs, **proposal_kwargs[prop]
            )
            u_prop = apply_boundaries_(u_prop=u_prop, **boundary_kwargs)
            success = False
            if u_prop is not None:
                v_prop = args.prior_transform(np.array(u_prop))
                logl_prop = args.loglikelihood(np.array(v_prop))
                evaluation_history.append(
                    SamplerHistoryItem(u=u_prop, v=v_prop, logl=logl_prop)
                )
                ncall += 1
                if logl_prop > args.loglstar:
                    success = True
                    current_u = u_prop
                    current_v = v_prop
                    logl = logl_prop

            u_list.append(current_u)
            v_list.append(current_v)
            logl_list.append(logl)

            if success:
                accept += 1
                most_failures = max(most_failures, current_failures)
                current_failures = 0
            else:
                nfail += 1
                current_failures += 1

            # If we've taken the minimum number of steps, calculate the ACT
            if iteration > next_check and accept > target_nact:
                most_failures = max(most_failures, current_failures)
                act = ConfigurableACTWalk._calculate_act(
                    accept=accept,
                    iteration=iteration,
                    samples=np.array(u_list),
                    most_failures=most_failures,
                )
                to_next_update = (act * target_nact - iteration) // 2
                to_next_update = max(to_next_update, iteration // 100)
                next_check += to_next_update
                logger.debug(
                    f"it: {iteration}, accept: {accept}, reject: {reject}, "
                    f"fail: {nfail}, act: {act:.2f}, nact: {iteration / act:.2f} "
                )
            elif iteration > next_check:
                next_check += check_interval

        most_failures = max(most_failures, current_failures)
        act = ConfigurableACTWalk._calculate_act(
            accept=accept,
            iteration=iteration,
            samples=np.array(u_list),
            most_failures=most_failures,
        )
        reject += nfail
        blob = {"accept": accept, "reject": reject, "act": act}
        iact = ConfigurableACTWalk.integer_act(act)
        thin = args.kwargs.get("thin", 2) * iact

        cache = ConfigurableACTWalk._cache

        if accept == 0:
            logger.warning(
                "Unable to find a new point using walk: returning a random point"
            )
            u = common_kwargs["rstate"].uniform(size=len(current_u))
            v = args.prior_transform(u)
            logl = args.loglikelihood(v)
            ncall += 1
            evaluation_history.append(SamplerHistoryItem(u=u, v=v, logl=logl))
            cache.append((u, v, logl, ncall, blob, evaluation_history))
        elif not np.isfinite(act):
            logger.warning(
                "Unable to find a new point using walk: try increasing maxmcmc"
            )
            cache.append((current_u, current_v, logl, ncall, blob, evaluation_history))
        elif (thin == -1) or (len(u_list) <= thin):
            cache.append((current_u, current_v, logl, ncall, blob, evaluation_history))
        else:
            u_list = u_list[thin::thin]
            v_list = v_list[thin::thin]
            logl_list = logl_list[thin::thin]
            evaluation_history_list = [evaluation_history] + [[] for _ in u_list[1:]]
            n_found = len(u_list)
            accept = max(accept // n_found, 1)
            reject //= n_found
            nfail //= n_found
            ncall_list = [ncall] + [0] * (n_found - 1)
            blob_list = [
                dict(accept=accept, reject=reject, fail=nfail, act=act)
            ] * n_found
            cache.extend(
                zip(
                    u_list,
                    v_list,
                    logl_list,
                    ncall_list,
                    blob_list,
                    evaluation_history_list,
                )
            )
            logger.debug(
                f"act: {act:.2f}, max failures: {most_failures}, thin: {thin}, "
                f"iteration: {iteration}, n_found: {n_found}"
            )
        logger.debug(
            f"Finished building cache with length {len(cache)} after "
            f"{iteration} iterations with {ncall} likelihood calls and ACT={act:.2f}"
        )
