import torch
from test_reference_behaviour import make_batch, make_runner


def test_reported_volatility_is_the_marginal_volatility_of_each_asset():
    runner, batch = make_runner(joint=True), make_batch(joint=True)
    with torch.no_grad():
        out = runner._compute_loss(batch)
    covariance = out["chol_sigma"] @ out["chol_sigma"].mT
    torch.testing.assert_close(out["sigma"], covariance.diagonal(dim1=-2, dim2=-1).sqrt())
    # The diagonal of the Cholesky factor is smaller for every asset after the first
    assert (out["sigma"][:, 1:] > 1.1 * out["chol_sigma"].diagonal(dim1=-2, dim2=-1)[:, 1:]).all()
