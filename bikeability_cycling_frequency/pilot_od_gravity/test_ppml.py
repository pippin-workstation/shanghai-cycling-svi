"""Check ppml.fit against statsmodels GLM Poisson with dummy fixed effects."""
import numpy as np, pandas as pd
import statsmodels.api as sm
import ppml

def make(seed=0, ni=25, nj=25):
    rng = np.random.default_rng(seed)
    i, j = np.meshgrid(np.arange(ni), np.arange(nj)); i, j = i.ravel(), j.ravel()
    a, d = rng.normal(0, 1, ni), rng.normal(0, 1, nj)
    x1, x2 = rng.normal(size=i.size), rng.normal(size=i.size)
    mu = np.exp(1 + a[i] + d[j] - 0.8 * x1 + 0.3 * x2)
    y = rng.negative_binomial(2, 2 / (2 + mu))          # overdispersed counts
    return y, np.column_stack([x1, x2]), i, j

def test_against_statsmodels():
    y, X, i, j = make()
    r = ppml.fit(y, X, i, j)
    D = pd.get_dummies(pd.DataFrame({'i': i.astype(str), 'j': j.astype(str)}), drop_first=True).astype(float)
    Z = np.column_stack([X, D.values, np.ones(len(y))])
    m = sm.GLM(y, Z, family=sm.families.Poisson()).fit(cov_type='cluster', cov_kwds={'groups': i})
    assert np.allclose(r['beta'], m.params[:2], atol=1e-5), (r['beta'], m.params[:2])
    assert np.allclose(r['deviance'], m.deviance, rtol=1e-6)
    assert np.allclose(r['se_origin'], m.bse[:2], rtol=0.05), (r['se_origin'], m.bse[:2])

if __name__ == '__main__':
    test_against_statsmodels(); print('ppml matches statsmodels')
