"""MCMC driver: convergence stopping, posterior recovery with the DE moves,
checkpoint resume (ebfit.fit.EBFitter.sample / run_chain)."""
import numpy as np

from ebfit import fit

COV = np.array([[1.0, 0.95, 0.0], [0.95, 1.0, 0.3], [0.0, 0.3, 2.0]])
MEAN = np.array([0.5, -1.0, 3.0])
ICOV = np.linalg.inv(COV)


class _Toy:
    """Just what EBFitter.sample needs: a correlated 3-d Gaussian posterior."""
    names = ["a", "b", "c"]
    mcmc_processes = 1

    def log_prob(self, th):
        d = np.asarray(th) - MEAN
        return -0.5 * d @ ICOV @ d

    def default_scales(self):
        return np.full(3, 1e-3)


def _sample(**kw):
    return fit.EBFitter.sample(_Toy(), MEAN.copy(), nwalkers=24, progress=False,
                               processes=1, **kw)


def test_converges_and_recovers_posterior():
    sampler, info = _sample(nsteps=40000, converge=True, check_every=200, min_steps=5000)
    assert info["converged"] is True
    assert info["steps"] < 40000                      # stopped early
    tau = np.array(info["tau"])
    burn = int(3 * tau.max())
    x = sampler.get_chain(discard=burn, flat=True, thin=max(1, int(tau.min() / 2)))
    assert np.allclose(x.mean(0), MEAN, atol=0.1)
    assert np.allclose(np.cov(x.T), COV, atol=0.1)
    assert 0.1 < np.mean(sampler.acceptance_fraction) < 0.9


def test_unconverged_is_flagged():
    _, info = _sample(nsteps=300, converge=True, check_every=100)
    assert info["converged"] is False and info["steps"] == 300


def test_checkpoint_resume(tmp_path):
    ck = tmp_path / "chain.h5"
    s1, i1 = _sample(nsteps=200, converge=False, checkpoint=ck, meta=dict(opt=1), thin_by=2)
    first = s1.get_chain().copy()
    assert not i1["resumed"] and s1.iteration == 100
    s2, i2 = _sample(nsteps=400, converge=False, checkpoint=ck, meta=dict(opt=1), thin_by=2)
    assert i2["resumed"] and s2.iteration == 200 and i2["steps"] == 400
    assert np.array_equal(s2.get_chain()[:100], first)          # old steps kept
    # a different setup must not resume the old chain
    s3, i3 = _sample(nsteps=50, converge=False, checkpoint=ck, meta=dict(opt=2), thin_by=2)
    assert not i3["resumed"] and s3.iteration == 25
    # a converge run resumes too and counts the stored steps
    s4, i4 = _sample(nsteps=100, converge=True, checkpoint=ck, meta=dict(opt=2), thin_by=2,
                     check_every=10)
    assert i4["resumed"] and i4["steps"] == 100
