from sys import version_info

import numpy as np
import pytest

from nismo import Evaluator, GaussianProposal, Model


@pytest.fixture(scope="module")
def morph_dependency():
    pytest.importorskip("scipy.stats" if version_info < (3, 10) else "morphZ")


@pytest.fixture
def half_normal_evaluator():
    proposal = GaussianProposal(np.zeros(2), np.eye(2))
    model = Model(
        ("x", "y"),
        log_likelihood=lambda theta: float(theta[0]),
        log_prior=lambda theta: float(proposal.log_prob(theta)),
    )
    # log_psi = theta[0], so threshold=0 truncates q to x>0.
    return Evaluator(model, proposal)
