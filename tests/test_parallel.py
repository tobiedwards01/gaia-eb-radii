import numpy as np
import pandas as pd

import config
from ebfit import model, pipeline


def test_parallel_jacobian_matches_serial_optimise():
    """optimise(workers=2) (Jacobian columns spread over processes) gives the same
    MAP as the serial run: the column evaluations are independent and identical."""
    t = np.linspace(0, 10, 300)
    P, t0 = 2.0, 0.3
    rng = np.random.default_rng(5)
    f = model.light_curve(t, P, t0, 0.0, np.pi / 2, np.radians(88), 0.1, 0.09, 0.8)
    tt = np.arange(0, 6, 10 / 1440)
    ft = model.light_curve(tt, P, t0, 0.0, np.pi / 2, np.radians(88), 0.1, 0.09, 0.8)
    phot = {"g": pd.DataFrame(dict(time_btjd=t, flux=f + 1e-3 * rng.standard_normal(t.size),
                                   flux_err=1e-3, band="G")),
            "tess": pd.DataFrame(dict(time_btjd=tt, flux=ft + 5e-4 * rng.standard_normal(tt.size),
                                      flux_err=5e-4, band="TESS"))}
    tr = np.linspace(0, 10, 12)
    v1, v2 = model.radial_velocities(tr, P, t0, 0.0, np.pi / 2, 80, 90, 5)
    rv = pd.DataFrame(dict(time_btjd=tr, rv1=v1, rv1_err=1.0, rv2=v2, rv2_err=1.0))
    fitter = pipeline.make_fitter(phot, rv, config)
    guess = dict(P=P, t0=t0 + 1e-3, secosw=0.0, sesinw=0.0, cosi=np.cos(np.radians(87.5)),
                 rsum=0.2, k=0.85, J_G=0.8, J_TESS=0.8, norm_g=1.0, norm_tess=1.0,
                 lnjit_g=-8.0, lnjit_tess=-8.0, K1=80.0, K2=90.0, gamma=5.0,
                 lnjit_rv=-3.0, f_out_rv=0.02)
    theta0 = fitter.initial_vector({k: v for k, v in guess.items() if k in fitter.names})
    a = fitter.optimise(theta0, max_rounds=2, verbose=False, workers=1)
    b = fitter.optimise(theta0, max_rounds=2, verbose=False, workers=2)
    np.testing.assert_allclose(b, a, rtol=1e-12, atol=0)
