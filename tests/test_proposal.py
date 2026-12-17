import numpy as np
import pytest

from nismo import GaussianProposal


def test_gaussian_normalization_shapes_and_reproducibility():
    proposal = GaussianProposal([1.0, 2.0], [[4.0, 1.0], [1.0, 2.0]])
    first = proposal.sample(40, np.random.default_rng(42))
    second = proposal.sample(40, np.random.default_rng(42))
    np.testing.assert_array_equal(first, second)
    assert first.shape == (40, 2)
    assert proposal.sample(0, np.random.default_rng()).shape == (0, 2)
    assert proposal.log_prob(first[0]).shape == ()
    np.testing.assert_allclose(
        proposal.log_prob(first), [proposal.log_prob(row) for row in first]
    )
    delta = first - proposal.mean
    expected = (
        -np.log(2 * np.pi)
        - np.log(7) / 2
        - np.einsum("ni,ij,nj->n", delta, np.linalg.inv(proposal.covariance), delta) / 2
    )
    np.testing.assert_allclose(proposal.log_prob(first), expected)


@pytest.mark.parametrize(
    "mean,covariance",
    [([], []), ([0], [[0]]), ([0], [[np.nan]]), ([0, 0], [[1, 2], [0, 1]])],
)
def test_gaussian_rejects_invalid_parameters(mean, covariance):
    with pytest.raises(ValueError):
        GaussianProposal(mean, covariance)
