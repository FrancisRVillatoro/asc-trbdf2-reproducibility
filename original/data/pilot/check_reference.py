"""Independent DOP853 check of the Allen–Cahn temporal reference."""
import numpy as np
from scipy.integrate import solve_ivp
from threadpoolctl import threadpool_limits

from models import ReactionDiffusion
from run import GRID, OUTPUT, save


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        model = ReactionDiffusion(96, False)
        with np.load(OUTPUT / 'AllenCahn96_reference.npz') as data:
            reference = data['ref']
            assert np.array_equal(data['grid'], GRID)
        checks = []
        for max_step, rtol, atol in [(np.inf, 1e-13, 2e-15), (1/512, 1e-13, 2e-15),
                                     (1/1024, 1e-13, 2e-15), (1.5/max(abs(model.eig)), 3e-13, 8e-15)]:
            sol = solve_ivp(model.f, (0., 1.), model.y0, method='DOP853',
                            rtol=rtol, atol=atol, max_step=max_step, dense_output=True)
            if not sol.success:
                raise RuntimeError(sol.message)
            error = np.abs(sol.sol(GRID).T - reference)
            info = dict(case=model.name, method='DOP853', rtol=rtol, atol=atol,
                        max_step=float(max_step) if np.isfinite(max_step) else None,
                        steps=len(sol.t)-1, nfev=sol.nfev,
                        max_gap_to_Radau=float(error.max()),
                        endpoint_gap_to_Radau=float(error[-1].max()))
            checks.append(info)
            print(info)
        save('reference_independent.json', checks)
