"""Linear GP (Bayesian linear regression) over (arm, chunk embedding).

    k((x, a), (x', a')) = B[a, a'] * x . x',   B = [[s_d^2, eta s_d s_e], [eta s_d s_e, s_e^2]]

The model predicts the answer change h_a(x) with prior mean m_a, the average
training label of arm a. In weight space the weights w = [w_d; w_e] have prior
covariance B (x) I, so the posterior is exact and uses a 2d x 2d matrix
(64 x 64 for 32 features). Everything is computed from stored sums, which is
what makes chat-by-chat updates equal to one solve on all rows.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from ..core import Row

LOG2PI = float(np.log(2 * np.pi))


@dataclass
class Params:
    s_d: float
    s_e: float
    eta: float
    sigma: float

    def B(self) -> np.ndarray:
        c = self.eta * self.s_d * self.s_e
        return np.array([[self.s_d ** 2, c], [c, self.s_e ** 2]], dtype=np.float64)

    def as_dict(self) -> dict:
        return {"s_d": self.s_d, "s_e": self.s_e, "eta": self.eta, "sigma": self.sigma}


def _sigmoid(u):
    return 1.0 / (1.0 + np.exp(-np.clip(u, -500.0, 500.0)))


def _logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p) - np.log1p(-p)


class LinearRewardGP:
    def __init__(self, dim: int = 32, *, scale_bounds=(0.001, 1.0), eta_bounds=(-0.95, 0.95),
                 noise_bounds=(0.01, 1.0), start_scale: float = 0.05, start_eta: float = 0.5,
                 restarts: int = 5, max_iter: int = 100, seed: int = 0):
        self.dim = dim
        self.scale_bounds, self.eta_bounds, self.noise_bounds = scale_bounds, eta_bounds, noise_bounds
        self.start_scale, self.start_eta = start_scale, start_eta
        self.restarts, self.max_iter, self.seed = restarts, max_iter, seed
        self.means = np.zeros(2)
        self.params = Params(start_scale, start_scale, start_eta, noise_bounds[0])
        self.fit_info: dict = {}
        self._reset_sums()
        self._refresh()

    # ------------------------------------------------------------ sums ----
    def _reset_sums(self) -> None:
        d = self.dim
        self.G = np.zeros((2, d, d))      # per arm: sum of x x^T
        self.c = np.zeros((2, d))         # per arm: sum of x (y - m_a)
        self.rr = 0.0                     # sum of (y - m_a)^2
        self.n = np.zeros(2, dtype=np.int64)

    def _add(self, X: np.ndarray, arms: np.ndarray, y: np.ndarray) -> None:
        X = np.asarray(X, dtype=np.float64).reshape(len(y), self.dim)
        for a in (0, 1):
            sel = arms == a
            if not sel.any():
                continue
            Xa, ra = X[sel], y[sel] - self.means[a]
            self.G[a] += Xa.T @ Xa
            self.c[a] += Xa.T @ ra
            self.rr += float(ra @ ra)
            self.n[a] += int(sel.sum())

    @staticmethod
    def _arrays(rows: list[Row]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = np.array([r.x for r in rows], dtype=np.float64)
        arms = np.array([int(r.arm) for r in rows], dtype=np.int64)
        y = np.array([r.answer_change for r in rows], dtype=np.float64)
        return X, arms, y

    # ------------------------------------------------- linear algebra ----
    def _blocks(self) -> tuple[np.ndarray, np.ndarray]:
        d = self.dim
        G = np.zeros((2 * d, 2 * d))
        G[:d, :d], G[d:, d:] = self.G[0], self.G[1]
        return G, np.concatenate([self.c[0], self.c[1]])

    def _factor(self, p: Params):
        """L with K_w = L L^T, and the Cholesky of A' = I + L^T G L / sigma^2."""
        d = self.dim
        L = np.kron(np.linalg.cholesky(p.B()), np.eye(d))
        G, c = self._blocks()
        A = np.eye(2 * d) + L.T @ G @ L / p.sigma ** 2
        return L, cho_factor(A, lower=True), L.T @ c

    def log_marginal_likelihood(self, p: Params | None = None) -> float:
        p = p or self.params
        n = int(self.n.sum())
        if self.dim == 0:
            return -0.5 * self.rr / p.sigma ** 2 - n * np.log(p.sigma) - 0.5 * n * LOG2PI
        _, (cf, low), Ltc = self._factor(p)
        logdet = 2 * n * np.log(p.sigma) + 2 * np.log(np.diag(cf)).sum()
        quad = (self.rr - Ltc @ cho_solve((cf, low), Ltc) / p.sigma ** 2) / p.sigma ** 2
        return float(-0.5 * quad - 0.5 * logdet - 0.5 * n * LOG2PI)

    def _refresh(self) -> None:
        """Posterior over the weights from the stored sums, parameters fixed."""
        d = self.dim
        if d == 0:
            self.w_mean, self.w_cov = np.zeros(0), np.zeros((0, 0))
            return
        p = self.params
        L, chol, Ltc = self._factor(p)
        self.w_cov = L @ cho_solve(chol, L.T)
        self.w_mean = L @ cho_solve(chol, Ltc) / p.sigma ** 2

    # ------------------------------------------------------------ fit ----
    def _unpack(self, u: np.ndarray) -> Params:
        (slo, shi), (elo, ehi), (nlo, nhi) = self.scale_bounds, self.eta_bounds, self.noise_bounds
        ls = lambda v: float(np.exp(np.log(slo) + (np.log(shi) - np.log(slo)) * _sigmoid(v)))
        return Params(ls(u[0]), ls(u[1]), float(elo + (ehi - elo) * _sigmoid(u[2])),
                      float(np.exp(np.log(nlo) + (np.log(nhi) - np.log(nlo)) * _sigmoid(u[3]))))

    def _pack(self, p: Params) -> np.ndarray:
        (slo, shi), (elo, ehi), (nlo, nhi) = self.scale_bounds, self.eta_bounds, self.noise_bounds
        ls = lambda s: _logit((np.log(s) - np.log(slo)) / (np.log(shi) - np.log(slo)))
        return np.array([ls(p.s_d), ls(p.s_e), _logit((p.eta - elo) / (ehi - elo)),
                         _logit((np.log(p.sigma) - np.log(nlo)) / (np.log(nhi) - np.log(nlo)))])

    def fit_arrays(self, X: np.ndarray, arms: np.ndarray, y: np.ndarray) -> None:
        """Set the means, then maximize the exact marginal likelihood over s_d, s_e, eta, sigma."""
        arms, y = np.asarray(arms, dtype=np.int64), np.asarray(y, dtype=np.float64)
        self.means = np.array([y[arms == a].mean() if (arms == a).any() else 0.0 for a in (0, 1)])
        self._reset_sums()
        self._add(X, arms, y)
        nlo, nhi = self.noise_bounds
        sd = float(np.clip(y.std() if len(y) else nlo, nlo * 1.001, nhi * 0.999))
        if self.dim == 0:                 # the constant-mean model: only the noise is free
            n = max(int(self.n.sum()), 1)
            sigma = float(np.clip(np.sqrt(self.rr / n), nlo, nhi))
            self.params = Params(self.start_scale, self.start_scale, 0.0, sigma)
            self.fit_info = {"objective": -self.log_marginal_likelihood(), "starts": 1,
                             "sigma_at_lower_bound": sigma <= nlo * 1.01}
            self._refresh()
            return
        rng = np.random.default_rng(self.seed)
        starts = [self._pack(Params(self.start_scale, self.start_scale, self.start_eta, sd))]
        for _ in range(self.restarts - 1):   # random draws within the bounds
            starts.append(rng.uniform(-3.0, 3.0, size=4))
        best, objs = None, []
        for u0 in starts:
            res = minimize(lambda u: -self.log_marginal_likelihood(self._unpack(u)), u0,
                           method="L-BFGS-B", options={"maxiter": self.max_iter})
            objs.append(float(res.fun))
            if best is None or res.fun < best.fun:
                best = res
        self.params = self._unpack(best.x)
        self.fit_info = {"objective": float(best.fun), "objectives": objs, "starts": len(starts),
                         "sigma_at_lower_bound": bool(self.params.sigma <= nlo * 1.01)}
        self._refresh()

    def fit(self, rows: list[Row]) -> None:
        self.fit_arrays(*self._arrays(rows))

    # ------------------------------------------------------ condition ----
    def condition_arrays(self, X: np.ndarray, arms: np.ndarray, y: np.ndarray) -> None:
        if len(y) == 0:
            return
        self._add(X, np.asarray(arms, dtype=np.int64), np.asarray(y, dtype=np.float64))
        self._refresh()

    def condition(self, rows: list[Row]) -> None:
        """Add rows to the stored sums; means and parameters stay fixed."""
        if rows:
            self.condition_arrays(*self._arrays(rows))

    # -------------------------------------------------------- predict ----
    def predict_many(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Posterior mean and sd of the answer change, shape (n, 2): [delete, edit]."""
        X = np.asarray(X, dtype=np.float64)
        d = self.dim
        if d == 0:
            return np.tile(self.means, (len(X), 1)), np.zeros((len(X), 2))
        X = X.reshape(-1, d)
        mu, sd = np.tile(self.means, (len(X), 1)), np.zeros((len(X), 2))
        for a in (0, 1):
            blk = slice(a * d, (a + 1) * d)
            mu[:, a] += X @ self.w_mean[blk]
            sd[:, a] = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", X, self.w_cov[blk, blk], X), 0, None))
        return mu, sd

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu, sd = self.predict_many(np.asarray(x, dtype=np.float64).reshape(1, self.dim))
        return mu[0], sd[0]

    def nlpd(self, X: np.ndarray, arms: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Negative log predictive density of each row, with variance sd_post^2 + sigma^2."""
        mu, sd = self.predict_many(X)
        arms = np.asarray(arms, dtype=np.int64)
        i = np.arange(len(arms))
        var = sd[i, arms] ** 2 + self.params.sigma ** 2
        return 0.5 * (LOG2PI + np.log(var) + (np.asarray(y) - mu[i, arms]) ** 2 / var)

    # ---------------------------------------------------------- state ----
    def state(self) -> dict:
        return {"dim": self.dim, "means": self.means.copy(), "params": self.params.as_dict(),
                "G": self.G.copy(), "c": self.c.copy(), "rr": self.rr, "n": self.n.copy()}

    def snapshot(self) -> dict:
        """The posterior mean and covariance, enough to recompute any decision."""
        return {"w_mean": self.w_mean.copy(), "w_cov": self.w_cov.copy(), "means": self.means.copy()}

    @classmethod
    def from_state(cls, s: dict, **kw) -> "LinearRewardGP":
        gp = cls(dim=int(s["dim"]), **kw)
        gp.means = np.asarray(s["means"], dtype=np.float64).copy()
        gp.params = Params(**{k: float(v) for k, v in dict(s["params"]).items()})
        gp.G, gp.c = np.asarray(s["G"]).copy(), np.asarray(s["c"]).copy()
        gp.rr, gp.n = float(s["rr"]), np.asarray(s["n"]).copy()
        gp._refresh()
        return gp

    def copy(self) -> "LinearRewardGP":
        return LinearRewardGP.from_state(self.state(), scale_bounds=self.scale_bounds,
                                         eta_bounds=self.eta_bounds, noise_bounds=self.noise_bounds)


def predict_from_snapshot(snap: dict, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recompute a decision's mean and sd from a logged posterior."""
    x = np.asarray(x, dtype=np.float64)
    d = len(x)
    mu, sd = np.array(snap["means"], dtype=np.float64), np.zeros(2)
    for a in (0, 1):
        blk = slice(a * d, (a + 1) * d)
        mu[a] += x @ snap["w_mean"][blk]
        sd[a] = np.sqrt(max(float(x @ snap["w_cov"][blk, blk] @ x), 0.0))
    return mu, sd
