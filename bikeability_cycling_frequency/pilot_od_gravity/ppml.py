"""Poisson pseudo-maximum likelihood with origin and destination fixed effects.

A doubly constrained Poisson spatial interaction model: E[y_ij] = exp(a_i + d_j + X_ij b).
The fixed effects are absorbed by weighted alternating projections inside IRLS
(the approach of ppmlhdfe), so no dummy matrix is built. Standard errors are
cluster-robust by origin, by destination, and two-way (Cameron, Gelbach and Miller).
"""
from __future__ import annotations

import numpy as np


def _demean(v: np.ndarray, w: np.ndarray, gi: np.ndarray, gj: np.ndarray,
            ni: int, nj: int, tol: float = 1e-10, maxit: int = 1000) -> np.ndarray:
    """Weighted two-way demeaning of the columns of v (alternating projections)."""
    v = v.copy()
    wi = np.bincount(gi, weights=w, minlength=ni)
    wj = np.bincount(gj, weights=w, minlength=nj)
    for _ in range(maxit):
        old = v.copy()
        for g, wg, n in ((gi, wi, ni), (gj, wj, nj)):
            means = np.vstack([np.bincount(g, weights=w * v[:, k], minlength=n) for k in range(v.shape[1])]).T
            v -= (means / wg[:, None])[g]
        if np.max(np.abs(v - old)) < tol:
            break
    return v


def drop_unestimable(y, gi, gj):
    """Rows whose origin or destination has no positive flow cannot be estimated."""
    keep = np.ones(len(y), bool)
    while True:
        si = np.bincount(gi[keep], weights=y[keep], minlength=gi.max() + 1)
        sj = np.bincount(gj[keep], weights=y[keep], minlength=gj.max() + 1)
        new = keep & (si[gi] > 0) & (sj[gj] > 0)
        if new.sum() == keep.sum():
            return keep
        keep = new


def fit(y, X, gi, gj, tol=1e-8, maxit=200):
    """Return dict with beta, fitted mu, fixed-effect component, deviance and SEs."""
    y = np.asarray(y, float); X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    _, gi = np.unique(gi, return_inverse=True); _, gj = np.unique(gj, return_inverse=True)
    ni, nj = gi.max() + 1, gj.max() + 1
    mu = (y + y.mean()) / 2.0
    eta = np.log(mu)
    dev_old = np.inf
    beta = np.zeros(X.shape[1])
    for it in range(maxit):
        z = eta + (y - mu) / mu
        w = mu
        M = _demean(np.column_stack([z, X]), w, gi, gj, ni, nj)
        zd, Xd = M[:, 0], M[:, 1:]
        sw = np.sqrt(w)
        beta, *_ = np.linalg.lstsq(Xd * sw[:, None], zd * sw, rcond=None)
        eta = z - (zd - Xd @ beta)
        mu = np.exp(eta)
        dev = deviance(y, mu)
        if abs(dev - dev_old) / (abs(dev) + 0.1) < tol:
            break
        dev_old = dev
    # sandwich standard errors on the demeaned (partialled-out) design
    w = mu
    Xd = _demean(X.copy(), w, gi, gj, ni, nj)
    bread = np.linalg.pinv((Xd * w[:, None]).T @ Xd)
    score = Xd * (y - mu)[:, None]

    def meat(groups):
        G = groups.max() + 1
        S = np.vstack([np.bincount(groups, weights=score[:, k], minlength=G) for k in range(score.shape[1])]).T
        return S.T @ S, G

    n, k = Xd.shape
    def vcov(groups):
        m, G = meat(groups)
        c = G / (G - 1) * (n - 1) / (n - k)
        return c * bread @ m @ bread
    v_o = vcov(gi); v_d = vcov(gj); v_h = vcov(np.arange(n))
    v_2 = v_o + v_d - v_h
    # guard against a non positive-definite two-way matrix (use the larger one-way diagonal)
    se2 = np.sqrt(np.where(np.diag(v_2) > 0, np.diag(v_2), np.maximum(np.diag(v_o), np.diag(v_d))))
    fe = eta - X @ beta
    return dict(beta=beta, mu=mu, fe=fe, deviance=deviance(y, mu), iterations=it + 1,
                se_origin=np.sqrt(np.diag(v_o)), se_dest=np.sqrt(np.diag(v_d)),
                se_het=np.sqrt(np.diag(v_h)), se_twoway=se2, n=n, n_origins=ni, n_dests=nj,
                deviance_null=deviance(y, _fe_only_mu(y, gi, gj, ni, nj)))


def _fe_only_mu(y, gi, gj, ni, nj, iters=500):
    """Fitted values of the model with fixed effects only (iterative proportional fitting)."""
    a = np.ones(ni); d = np.ones(nj)
    oi = np.bincount(gi, weights=y, minlength=ni); dj = np.bincount(gj, weights=y, minlength=nj)
    for _ in range(iters):
        a = oi / np.maximum(np.bincount(gi, weights=d[gj], minlength=ni), 1e-300)
        d = dj / np.maximum(np.bincount(gj, weights=a[gi], minlength=nj), 1e-300)
    return a[gi] * d[gj]


def deviance(y, mu):
    y = np.asarray(y, float); mu = np.maximum(np.asarray(mu, float), 1e-300)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
    return 2.0 * np.sum(t - (y - mu))


def recover_fe(fe, gi, gj, iters=500):
    """Split the fitted fixed-effect component into origin and destination effects."""
    ui, gi = np.unique(gi, return_inverse=True); uj, gj = np.unique(gj, return_inverse=True)
    a = np.zeros(len(ui)); d = np.zeros(len(uj))
    ci = np.bincount(gi, minlength=len(ui)); cj = np.bincount(gj, minlength=len(uj))
    for _ in range(iters):
        a = np.bincount(gi, weights=fe - d[gj], minlength=len(ui)) / ci
        d = np.bincount(gj, weights=fe - a[gi], minlength=len(uj)) / cj
    return dict(zip(ui, a)), dict(zip(uj, d))
