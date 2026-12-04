"""Δt-native Legendre Memory Unit (Approach-C).

A Legendre Memory Unit (LMU; Voelker, Kajić & Eliasmith 2019, NeurIPS) maintains a
continuous-time representation of an input's recent history by orthogonalising it onto
the Legendre polynomial basis over a sliding window of length ``theta``. Its linear
memory state obeys

    theta * m'(t) = A @ m(t) + B * u(t)

with **fixed, closed-form** matrices ``A`` (``d x d``) and ``B`` (``d x 1``) — the
HiPPO-LegT operator (Gu et al. 2020). Because the system is *linear*, its exact
discretisation is a matrix exponential — no numerical ODE solver is required.

**Approach C — the irregular-Δt win.** Standard LMU implementations bake the discrete
``Abar``/``Bbar`` as constants for one fixed step. For irregularly-sampled data the
*matrices* need one change: evaluate them at the *actual* per-step gap ``dt_k`` — i.e.
the dataset's ``dt`` channel *is* the discretisation step (the same role the per-step
``Delta`` parameter plays in S4/Mamba). This is done in closed form via a one-time
eigendecomposition of the fixed ``A``, so each step costs only ``d`` scalar exponentials.

**The drive is a separate choice** (``ALIGNMENTS``, juniper-recurrence#247): which observation
the zero-order hold integrates over ``(t[k-1], t[k]]``. The default, ``"previous"``, holds
``u[k-1]`` and so departs from the paper's equation (4), which drives with the current input;
``"current"`` holds ``u[k]``, as equation (4) does.

**C1-clean (first-principles).** No ODE solver, no autodiff-through-solver — only scalar
exponentials of the eigenvalues of a FIXED, closed-form matrix. ``A`` and ``B`` are not
learned and not data-dependent; only the read-in (features -> drive ``u``) and the readout
(memory -> output) are trained, and they live outside this module.

Verified reference: the numerics here match ``util/ad-hoc/verify_delta_t_reference_code.py``
in juniper-ml (numpy 2.4.4 / Python 3.13): ``A`` (d=16) max eigenvalue real part = -6.49
(stable); delayed-sinusoid reconstruction ``e_reg`` ≈ 0.035 and grid-invariant
``e_irr`` ≈ 0.039–0.043 (≈1.15×). See
``notes/JUNIPER_RECURSE_DELTA_T_HANDLING_2026-06-05.md`` §8 and
``notes/JUNIPER_RECURRENCE_MODEL_DETAILED_DESIGN_2026-06-14.md`` Part 3.

References
---------
- Voelker, Kajić & Eliasmith (2019). Legendre Memory Units. NeurIPS.
- Gu, Dao, Ermon, Rudra & Ré (2020). HiPPO. NeurIPS; arXiv:2008.07669.
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import Legendre

__all__ = ["ALIGNMENTS", "lmu_matrices", "VariableStepLMUMemory"]

# Below this magnitude an eigenvalue is treated as zero for the removable
# singularity in (exp(z) - 1) / lambda. LegT's A has no zero eigenvalue, but the
# guard keeps the code correct for hygiene / other bases.
_LAMBDA_ZERO_TOL = 1e-12

#: The input alignments of the zero-order hold (juniper-recurrence#247). Step ``k`` integrates over the interval
#: ``(t[k-1], t[k]]`` of length ``dt[k]``, holding the drive constant across it:
#:
#: * ``"previous"`` (the default, and the only drive before this option) holds ``u[k-1]``, the observation at the
#:   interval's START. The state after step ``k`` therefore holds ``u[0..k-1]`` and never ``u[k]``: the state read at
#:   a window's last step leaves out the window's last row.
#: * ``"current"`` holds ``u[k]``, the observation at the interval's END -- a daily bar summarizes the interval that
#:   ends at its date. The state after step ``k`` holds ``u[1..k]``: the last row is in, and ``u[0]`` never enters
#:   (step 0 has no interval, so the state there stays zero, where equation (4) run from a zero state adds ``u[0]``).
#:
#: Voelker, Kajić & Eliasmith (2019), equation (4), is ``m_t = Abar m_{t-1} + Bbar u_t``: the current input. At unit
#: gaps the decoder of delay ``theta`` lags exactly one step more under ``"previous"`` than under equation (4)'s drive:
#: a DC group delay of about ``theta + 0.5`` steps against ``theta - 0.5`` (within 0.17 steps at theta 5 and 0.012 at
#: theta 91, d 1 to 16; the LMU reevaluation's check N5, juniper-ml
#: ``notes/JUNIPER_2026-12-03_JUNIPER-RECURRENCE_LMU-VS-VOELKER-2019-IMPLEMENTATION-AUDIT.md``, row P4).
ALIGNMENTS = ("previous", "current")


def _check_alignment(alignment: str) -> None:
    if alignment not in ALIGNMENTS:
        raise ValueError(f"alignment must be one of {ALIGNMENTS}; got {alignment!r}")


def lmu_matrices(d: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the fixed, closed-form Legendre (HiPPO-LegT) state matrices.

    Parameters
    ----------
    d:
        Memory order (number of Legendre coefficients). Practical range ~4..64;
        the eigenvector matrix of ``A`` becomes ill-conditioned for large ``d``.

    Returns
    -------
    (A, B):
        ``A`` of shape ``(d, d)`` and ``B`` of shape ``(d, 1)``. These depend only
        on ``d`` — they are not learned and not data-dependent.
    """
    if d < 1:
        raise ValueError(f"order d must be >= 1, got {d}")
    A = np.zeros((d, d))
    B = np.zeros((d, 1))
    for i in range(d):
        B[i, 0] = (2 * i + 1) * ((-1) ** i)
        for j in range(d):
            A[i, j] = (2 * i + 1) * (-1.0 if i < j else (-1.0) ** (i - j + 1))
    return A, B


class VariableStepLMUMemory:
    """Irregular-Δt-native LMU memory (Approach-C).

    The linear LMU memory, exactly discretised at an arbitrary per-step real gap
    ``dt`` via the zero-order-hold update

        m_{k+1} = Abar(dt) @ m_k + Bbar(dt) * u_k          (alignment="previous", the default)
        m_{k+1} = Abar(dt) @ m_k + Bbar(dt) * u_{k+1}      (alignment="current"; see ALIGNMENTS)

    where ``Abar``/``Bbar`` are computed from a one-time eigendecomposition of the
    fixed matrix ``A``::

        z_i      = lambda_i * dt / theta
        Abar(dt) = V @ diag(exp(z_i))            @ Vinv
        Bbar(dt) = V @ diag(expm1(z_i) / lam_i)  @ (Vinv @ B)

    ``expm1`` (not ``exp(z) - 1``) avoids catastrophic cancellation at small ``z``.
    Stability is automatic for ``dt > 0`` because every eigenvalue has negative real
    part, so ``|exp(z_i)| < 1`` and ``Abar`` is a contraction.

    Parameters
    ----------
    d:
        Memory order (see :func:`lmu_matrices`).
    theta:
        Memory window length, in the *same real-time units* as ``dt`` (e.g. calendar
        days for the equities use-case).
    """

    def __init__(self, d: int, theta: float) -> None:
        if theta <= 0:
            raise ValueError(f"theta must be > 0, got {theta}")
        self.d = int(d)
        self.theta = float(theta)
        A, B = lmu_matrices(self.d)
        lam, V = np.linalg.eig(A)
        # Precomputed once; depend only on (d, theta).
        self.lam = lam
        self.V = V
        self.Vinv = np.linalg.inv(V)
        self.VinvB = self.Vinv @ B

    def step_matrices(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(Abar, Bbar)`` for a single real gap ``dt`` (both real-valued)."""
        z = self.lam * (dt / self.theta)
        Abar = (self.V * np.exp(z)) @ self.Vinv
        with np.errstate(divide="ignore", invalid="ignore"):
            fac = np.expm1(z) / self.lam
        fac = np.where(np.abs(self.lam) < _LAMBDA_ZERO_TOL, dt / self.theta, fac)
        Bbar = (self.V * fac) @ self.VinvB
        return Abar.real, Bbar.real

    def rollout(self, u: np.ndarray, dt: np.ndarray, *, alignment: str = "previous") -> np.ndarray:
        """Roll the memory over a 1-D input ``u`` with per-step gaps ``dt``.

        Zero-order-hold convention: one observation is held constant across the interval
        ``(t[k-1], t[k]]`` of length ``dt[k]`` -- ``u[k-1]`` under ``alignment="previous"``
        (the default), ``u[k]`` under ``"current"`` (``ALIGNMENTS``). ``dt[0]`` is unused
        (empty window); the returned ``out[0]`` is the zero initial state, so ``u[0]`` never
        enters under ``"current"``.

        Parameters
        ----------
        u:
            Scalar drive per step, shape ``(n,)``.
        dt:
            Per-step elapsed real time, shape ``(n,)``; ``dt[k] > 0`` for ``k >= 1``.
        alignment:
            ``"previous"`` or ``"current"``.

        Returns
        -------
        np.ndarray
            Memory trajectory of shape ``(n, d)``.
        """
        _check_alignment(alignment)
        u = np.asarray(u, dtype=float)
        dt = np.asarray(dt, dtype=float)
        if u.ndim != 1 or dt.ndim != 1 or u.shape[0] != dt.shape[0]:
            raise ValueError(f"u and dt must be 1-D and equal length; got {u.shape}, {dt.shape}")
        if not np.all(np.isfinite(u)) or not np.all(np.isfinite(dt)):
            raise ValueError("u and dt must be finite (no NaN/Inf)")
        n = u.shape[0]
        lag = 1 if alignment == "previous" else 0
        m = np.zeros((self.d, 1))
        out = np.zeros((n, self.d))
        for k in range(1, n):
            if dt[k] <= 0:
                raise ValueError(f"dt[{k}]={dt[k]} must be > 0 for k >= 1")
            Abar, Bbar = self.step_matrices(float(dt[k]))
            m = Abar @ m + Bbar * u[k - lag]
            out[k] = m[:, 0]
        return out

    def rollout_batch(self, u: np.ndarray, dt: np.ndarray, *, alignment: str = "previous") -> np.ndarray:
        """Batched, multi-channel ZOH rollout, integrated in the eigenbasis.

        Rolls ``F`` independent input channels through this *same* fixed LMU memory
        operator, for a batch of ``n`` sequences, with per-(sequence, step) real gaps
        ``dt``. Channel ``f`` of sequence ``i`` evolves exactly as :meth:`rollout`
        would for the 1-D drive ``u[i, :, f]`` — this is the per-feature identity
        read-in of the recurrence regressor (each feature drives its own memory).

        The recurrence is integrated in the eigenbasis of the fixed matrix ``A`` so a
        step is an elementwise scaling by ``exp(z)`` rather than a per-sequence ``d×d``
        matmul. The memory matrices are never differentiated (C1-clean); this returns
        plain arrays with no autograd graph.

        Parameters
        ----------
        u:
            Per-step channel drives, shape ``(n, T, F)`` (``(n, T)`` is accepted and
            treated as a single channel, ``F == 1``).
        dt:
            Per-step elapsed real time, shape ``(n, T)``. ``dt[:, 0]`` is unused (empty
            initial window). Gaps must be ``>= 0``; ``dt == 0`` is a *no-op* step (the
            memory is held and the step's drive is ignored), so padded tails past
            ``seq_lengths`` pass through harmlessly. Negative gaps are a contract
            violation.
        alignment:
            Which observation the hold integrates over ``(t[k-1], t[k]]`` (``ALIGNMENTS``):
            ``"previous"`` (the default) ``u[:, k-1]``, ``"current"`` ``u[:, k]``. At an
            INTERIOR zero gap two rows share a time and one of them is ignored with the
            step: the earlier, ``u[:, k-1]``, under ``"previous"``, and the later, ``u[:, k]``,
            under ``"current"``.

        Returns
        -------
        np.ndarray
            Real memory trajectory of shape ``(n, T, F, d)``; ``out[:, 0]`` is the zero
            initial state.

        Notes
        -----
        Returns the full trajectory (needed for parity testing and a future dense
        many-to-many readout); a many-to-one consumer keeps only the readout step.
        A per-``dt``-bucket cache of ``exp(z)`` / ``expm1(z)/λ`` is a future
        optimisation when ``dt`` is quantised (e.g. integer calendar-day gaps).
        """
        _check_alignment(alignment)
        u = np.asarray(u, dtype=float)
        if u.ndim == 2:
            u = u[:, :, None]
        if u.ndim != 3:
            raise ValueError(f"u must be (n, T, F) or (n, T); got shape {u.shape}")
        dt = np.asarray(dt, dtype=float)
        n, n_steps, n_channels = u.shape
        if dt.shape != (n, n_steps):
            raise ValueError(f"dt must have shape {(n, n_steps)} to match u; got {dt.shape}")
        if not np.all(np.isfinite(u)):
            raise ValueError("u must be finite (no NaN/Inf)")
        if not np.all(np.isfinite(dt)):
            raise ValueError("dt must be finite (no NaN/Inf); a non-finite gap would silently poison the rollout")
        if np.any(dt < 0):
            raise ValueError("dt must be >= 0 everywhere (dt == 0 is a held/no-op step)")

        lag = 1 if alignment == "previous" else 0
        lam = self.lam[None, :]  # (1, d)
        vinv_b = self.VinvB[:, 0]  # (d,) — B projected into the eigenbasis
        # eigen-coordinate state, complex: p[i, :, f] are the eigen-coefficients of memory f.
        p = np.zeros((n, self.d, n_channels), dtype=np.complex128)
        out = np.zeros((n, n_steps, n_channels, self.d), dtype=float)
        for k in range(1, n_steps):
            z = lam * (dt[:, k][:, None] / self.theta)  # (n, d)
            ez = np.exp(z)
            with np.errstate(divide="ignore", invalid="ignore"):
                fac = np.expm1(z) / lam
            fac = np.where(np.abs(self.lam)[None, :] < _LAMBDA_ZERO_TOL, dt[:, k][:, None] / self.theta, fac)
            gain = fac * vinv_b[None, :]  # (n, d) per-eigenmode input gain
            p = ez[:, :, None] * p + gain[:, :, None] * u[:, k - lag, :][:, None, :]
            out[:, k] = np.einsum("ij,njf->nif", self.V, p).real.transpose(0, 2, 1)
        return out

    def decode_weights(self, rho: float) -> np.ndarray:
        """Readout weights to reconstruct the input at delay ``rho * theta`` into the past.

        Uses shifted-Legendre evaluation: ``w[i] = P_i(2*rho - 1)`` for ``i in 0..d-1``,
        with ``rho in [0, 1]`` (0 = now, 1 = the full window ago).
        """
        x = 2.0 * float(rho) - 1.0
        return np.array([Legendre.basis(i)(x) for i in range(self.d)])
