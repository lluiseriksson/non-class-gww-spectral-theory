"""
Comprehensive verification test suite (pytest -W error) for Cycle #46:
Exact Non-Class Spectral Theory of Single-Plaquette Gross-Witten-Wadia Diffusions
Across U(N), SU(N), SO(N), and Sp(n).
"""

import ast
import json
import math
import os
import numpy as np
import pytest
import sympy as sp
from scipy.linalg import eigh, expm
from scipy.special import eval_jacobi, roots_jacobi, iv as bessel_iv


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CERT_PATH = os.path.join(REPO_ROOT, "certificates", "cycle46_certificates.json")
VERIFY_SCRIPT = os.path.join(REPO_ROOT, "scripts", "verify_zero_float.py")


# ---------------------------------------------------------------------------
# Helpers: Lie algebra orthonormal bases (<X, Y> = -Tr(XY) = Tr(X^dag Y))
# ---------------------------------------------------------------------------

def basis_u(N):
    basis = []
    for a in range(N):
        E = np.zeros((N, N), dtype=complex)
        E[a, a] = 1j
        basis.append(E)
    for a in range(N):
        for b in range(a + 1, N):
            E1 = np.zeros((N, N), dtype=complex)
            E1[a, b] = 1.0 / np.sqrt(2.0)
            E1[b, a] = -1.0 / np.sqrt(2.0)
            E2 = np.zeros((N, N), dtype=complex)
            E2[a, b] = 1j / np.sqrt(2.0)
            E2[b, a] = 1j / np.sqrt(2.0)
            basis.extend([E1, E2])
    return basis


def basis_su(N):
    basis = []
    # Orthonormal Cartan subalgebra of su(N)
    for k in range(1, N):
        E = np.zeros((N, N), dtype=complex)
        for j in range(k):
            E[j, j] = 1j
        E[k, k] = -1j * k
        E /= np.sqrt(k * (k + 1.0))
        basis.append(E)
    for a in range(N):
        for b in range(a + 1, N):
            E1 = np.zeros((N, N), dtype=complex)
            E1[a, b] = 1.0 / np.sqrt(2.0)
            E1[b, a] = -1.0 / np.sqrt(2.0)
            E2 = np.zeros((N, N), dtype=complex)
            E2[a, b] = 1j / np.sqrt(2.0)
            E2[b, a] = 1j / np.sqrt(2.0)
            basis.extend([E1, E2])
    return basis


def basis_so(N):
    basis = []
    for p in range(N):
        for q in range(p + 1, N):
            E = np.zeros((N, N), dtype=float)
            E[p, q] = 1.0 / np.sqrt(2.0)
            E[q, p] = -1.0 / np.sqrt(2.0)
            basis.append(E)
    return basis


def basis_sp(n):
    N = 2 * n
    basis = []
    for a in range(n):
        X = np.zeros((N, N), dtype=complex)
        X[a, a] = 1j / np.sqrt(2.0)
        X[n + a, n + a] = -1j / np.sqrt(2.0)
        basis.append(X)
    for a in range(n):
        for ph in (1.0, 1j):
            X = np.zeros((N, N), dtype=complex)
            X[a, n + a] = ph / np.sqrt(2.0)
            X[n + a, a] = -np.conj(ph) / np.sqrt(2.0)
            basis.append(X)
    for a in range(n):
        for b in range(a + 1, n):
            for ph in (1.0, 1j):
                X = np.zeros((N, N), dtype=complex)
                X[a, b] = ph / 2.0
                X[b, a] = -np.conj(ph) / 2.0
                X[n + a, n + b] = np.conj(ph) / 2.0
                X[n + b, n + a] = -ph / 2.0
                basis.append(X)
    for a in range(n):
        for b in range(a + 1, n):
            for ph in (1.0, 1j):
                X = np.zeros((N, N), dtype=complex)
                X[a, n + b] = ph / 2.0
                X[b, n + a] = ph / 2.0
                X[n + a, b] = -np.conj(ph) / 2.0
                X[n + b, a] = -np.conj(ph) / 2.0
                basis.append(X)
    return basis


def random_group_elem(basis, seed, scale=0.45):
    rng = np.random.default_rng(seed)
    X = sum(rng.normal(scale=scale) * E for E in basis)
    return expm(X)


# ---------------------------------------------------------------------------
# Layer 0: Exact Finite-N Tridiagonal / D^n-Liouville Class Gap & U(N)<->SO(N+1) (Prop 2.1)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n,beta", [(3, 1.7), (5, 5.3), (8, 12.0)])
def test_exact_finite_N_UN_vs_SONp1_class_gap_identity(n, beta):
    """Verify Proposition 2.1(c): exact finite-N identity
    lambda_1^{class}(U(N); 2*beta) == 2 * lambda_1^{class}(SO(N+1); beta)
    for both even N = 2n (B_n) and odd N = 2n+1 (D_{n+1})."""
    M = 85

    def hU_gap(N_val, B):
        js = (np.arange(-M, M, dtype=float) + 0.5) if (N_val % 2 == 0) else np.arange(-M, M + 1, dtype=float)
        H = np.diag(js ** 2) + 0.5 * B * B * np.eye(len(js))
        for i in range(len(js) - 1):
            H[i, i + 1] -= 0.5 * B * N_val
            H[i + 1, i] -= 0.5 * B * N_val
        for i in range(len(js) - 2):
            H[i, i + 2] -= 0.25 * B * B
            H[i + 2, i] -= 0.25 * B * B
        ev = eigh(H, eigvals_only=True)
        return ev[N_val] - ev[N_val - 1]

    def so_gap(kind, n_eff, B):
        if kind == "B_n":
            ks = np.arange(M, dtype=float) + 0.5
            C1 = np.zeros((M, M))
            C1[0, 0] = -0.5
            for k in range(M - 1):
                C1[k, k + 1] = C1[k + 1, k] = 0.5
            s_G = 0.0
        else:  # D_n
            ks = np.arange(M, dtype=float)
            C1 = np.zeros((M, M))
            C1[0, 1] = C1[1, 0] = 1.0 / np.sqrt(2.0)
            for k in range(1, M - 1):
                C1[k, k + 1] = C1[k + 1, k] = 0.5
            s_G = -0.5
        C2 = 2.0 * (C1 @ C1) - np.eye(M)
        H = np.diag(ks ** 2) + 0.5 * B * B * (np.eye(M) - C2) - 2.0 * B * (n_eff + s_G) * C1
        ev = eigh(H, eigvals_only=True)
        return 0.5 * (ev[n_eff] - ev[n_eff - 1])

    assert abs(hU_gap(2 * n, beta) - 2.0 * so_gap("B_n", n, beta)) < 1e-10
    assert abs(hU_gap(2 * n + 1, beta) - 2.0 * so_gap("D_n", n + 1, beta)) < 1e-10


# ---------------------------------------------------------------------------
# Layer 1: Exact Finite-N Cayley & Resolvent Dirichlet Energy Identities (Thm 1.1)
# ---------------------------------------------------------------------------

def cayley_dirichlet_direct(U, basis, traceless=False):
    """Exact sum_E ||L_E C(U)||_HS^2 using exact differential L_E C(U) = 2 (U+I)^{-1} U E (U+I)^{-1}."""
    N = U.shape[0]
    R = np.linalg.inv(U + np.eye(N))
    total = 0.0
    for E in basis:
        dC = 2.0 * (R @ U @ E @ R)
        if traceless:
            dC = dC - (np.trace(dC) / N) * np.eye(N)
        total += float(np.real(np.trace(dC.conj().T @ dC)))
    return total


def resolvent_dirichlet_direct(U, lam, basis, traceless=False):
    """Exact sum_E ||L_E F_{res,lam}(U)||_HS^2 using exact differential
    L_E F = (1/2) S^{-1} ((U + lam I) E + (I + lam U) E U^dag) S^{-1}."""
    N = U.shape[0]
    S = np.eye(N) + 0.5 * lam * (U + U.conj().T)
    Sinv = np.linalg.inv(S)
    U_p = U + lam * np.eye(N)
    I_p = np.eye(N) + lam * U
    Udag = U.conj().T
    total = 0.0
    for E in basis:
        dF = 0.5 * Sinv @ (U_p @ E + I_p @ E @ Udag) @ Sinv
        if traceless:
            dF = dF - (np.trace(dF) / N) * np.eye(N)
        total += float(np.real(np.trace(dF.conj().T @ dF)))
    return total


@pytest.mark.parametrize("N", [3, 4, 5])
def test_cayley_exact_UN_and_SUN(N):
    b_u = basis_u(N)
    b_su = basis_su(N)
    U = random_group_elem(b_su, seed=100 + N)
    R = np.linalg.inv(U + np.eye(N))
    M = R.conj().T @ R
    T = float(np.real(np.trace(M)))
    Q = float(np.real(np.trace(M @ M)))

    # Norm^2 identity ||C(U)||_HS^2 = 4T - N
    C = (U - np.eye(N)) @ R
    assert abs(float(np.real(np.trace(C.conj().T @ C))) - (4.0 * T - N)) < 1e-12

    # U(N) full C: 4 T^2; traceless C_0: 4(T^2 - Q/N)
    assert abs(cayley_dirichlet_direct(U, b_u, traceless=False) - 4.0 * T * T) < 1e-11
    assert abs(cayley_dirichlet_direct(U, b_u, traceless=True) - 4.0 * (T * T - Q / N)) < 1e-11

    # SU(N) full C: 4(T^2 - Q/N); traceless C_0: 4(T^2 - 2Q/N + T^2/N^2)
    assert abs(cayley_dirichlet_direct(U, b_su, traceless=False) - 4.0 * (T * T - Q / N)) < 1e-11
    assert abs(
        cayley_dirichlet_direct(U, b_su, traceless=True) - 4.0 * (T * T - 2.0 * Q / N + T * T / (N * N))
    ) < 1e-11


@pytest.mark.parametrize("N", [4, 5, 6])
def test_cayley_exact_SO(N):
    b = basis_so(N)
    U = random_group_elem(b, seed=200 + N)
    R = np.linalg.inv(U + np.eye(N))
    M = R.T @ R
    T = float(np.trace(M))
    Q = float(np.trace(M @ M))
    # Exact SO(N) formula: 2(T^2 - Q)
    val = cayley_dirichlet_direct(U, b, traceless=False)
    assert abs(val - 2.0 * (T * T - Q)) < 1e-11


@pytest.mark.parametrize("n", [2, 3, 4])
def test_cayley_exact_Sp_and_negative_dim_duality(n):
    b = basis_sp(n)
    U = random_group_elem(b, seed=300 + n)
    R = np.linalg.inv(U + np.eye(2 * n))
    M = R.conj().T @ R
    T = float(np.real(np.trace(M)))
    Q = float(np.real(np.trace(M @ M)))
    # Exact Sp(n) formula: 2(T^2 + Q) (negative-dimension dual of SO(N)'s 2(T^2 - Q)!)
    val = cayley_dirichlet_direct(U, b, traceless=False)
    assert abs(val - 2.0 * (T * T + Q)) < 1e-11


def test_cayley_finite_difference_differential():
    """Verify exact differential L_E C(U) = 2 (U+I)^{-1} U E (U+I)^{-1} against central finite difference."""
    N = 4
    b = basis_u(N)
    U = random_group_elem(b, seed=404)
    R = np.linalg.inv(U + np.eye(N))
    eps = 1e-6
    for E in b[:5]:
        Up = U @ expm(eps * E)
        Um = U @ expm(-eps * E)
        Cp = (Up - np.eye(N)) @ np.linalg.inv(Up + np.eye(N))
        Cm = (Um - np.eye(N)) @ np.linalg.inv(Um + np.eye(N))
        fd = (Cp - Cm) / (2.0 * eps)
        ex = 2.0 * (R @ U @ E @ R)
        assert np.linalg.norm(fd - ex) < 1e-8


@pytest.mark.parametrize("lam", [0.0, 0.4, 0.85])
def test_resolvent_exact_UN_SUN(lam):
    N = 4
    b_u = basis_u(N)
    b_su = basis_su(N)
    U = random_group_elem(b_su, seed=500 + int(lam * 100))
    S = np.eye(N) + 0.5 * lam * (U + U.conj().T)
    Sinv = np.linalg.inv(S)
    S2 = Sinv @ Sinv
    CU = 0.5 * (U + U.conj().T)
    SU_mat = (U - U.conj().T) / (2j)
    A = float(np.real(np.trace(S2)))
    B = float(np.real(np.trace(CU @ S2)))
    D = float(np.real(np.trace(SU_mat @ S2)))
    pred_u = 0.5 * (1.0 + lam * lam) * (A * A + B * B) + 2.0 * lam * A * B - 0.5 * (1.0 - lam * lam) * D * D
    val_u = resolvent_dirichlet_direct(U, lam, b_u, traceless=False)
    assert abs(val_u - pred_u) < 1e-11
    # Verify differential L_E F against finite difference
    eps = 1e-6
    E = b_su[0]
    def F_res(W):
        return 0.5 * (W - W.conj().T) @ np.linalg.inv(np.eye(N) + 0.5 * lam * (W + W.conj().T))
    fd = (F_res(U @ expm(eps * E)) - F_res(U @ expm(-eps * E))) / (2.0 * eps)
    ex = 0.5 * Sinv @ ((U + lam * np.eye(N)) @ E + (np.eye(N) + lam * U) @ E @ U.conj().T) @ Sinv
    assert np.linalg.norm(fd - ex) < 1e-8


@pytest.mark.parametrize("group,dim_arg", [("SO", 5), ("SO", 6), ("Sp", 2), ("Sp", 3)])
def test_resolvent_exact_SO_Sp_duality(group, dim_arg):
    lam = 0.65
    if group == "SO":
        N = dim_arg
        b = basis_so(N)
        sgn = -1.0
    else:
        N = 2 * dim_arg
        b = basis_sp(dim_arg)
        sgn = +1.0
    U = random_group_elem(b, seed=600 + N + (10 if group == "Sp" else 0))
    S = np.eye(N) + 0.5 * lam * (U + U.conj().T)
    Sinv = np.linalg.inv(S)
    S2 = Sinv @ Sinv
    CU = 0.5 * (U + U.conj().T)
    A = float(np.real(np.trace(S2)))
    B = float(np.real(np.trace(CU @ S2)))
    pred = 0.25 * (1.0 + lam * lam) * (A * A + B * B) + lam * A * B + 0.5 * sgn * A
    val = resolvent_dirichlet_direct(U, lam, b, traceless=False)
    assert abs(val - pred) < 1e-11


def test_resolvent_continuity_to_cayley_at_lambda_1():
    """Verify F_{res, lam}(U) -> (1/2) (U - U^dag)(2 + U + U^dag)^{-1} * 2 = C(U) at lam -> 1."""
    N = 4
    b = basis_u(N)
    U = random_group_elem(b, seed=707)
    # Algebraically: (U - U^dag) (2I + U + U^dag)^{-1} = (U - U^dag) (U (I + U^{-1})^2)^{-1}
    # = (U - I)(U + I) U^{-1} * U (U + I)^{-2} = (U - I)(U + I)^{-1} = C(U)!!
    F1 = 0.5 * (U - U.conj().T) @ np.linalg.inv(np.eye(N) + 0.5 * (U + U.conj().T))
    C = (U - np.eye(N)) @ np.linalg.inv(U + np.eye(N))
    assert np.linalg.norm(F1 - C) < 1e-13


# ---------------------------------------------------------------------------
# Layer 2: Nonlocal Daleckii-Krein Operator K_lambda Across All Phases (Thm 1.2)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lam", [0.0, 0.5, 0.8])
def test_daleckii_krein_strong_coupling_exact_spectrum(lam):
    """Verify K_lambda g_k = (1 + (k-1) sqrt(1-lam^2)) g_k on circle via FFT |D_theta|."""
    M = 256
    thetas = np.linspace(0, 2 * np.pi, M, endpoint=False)
    rho = (1.0 + lam * np.cos(thetas)) / (2.0 * np.pi)
    freqs = np.fft.fftfreq(M, d=1.0 / M)
    abs_k = np.abs(freqs)

    def apply_absD(f):
        return np.fft.ifft(abs_k * np.fft.fft(f))

    absD_rho = apply_absD(rho)
    r = (1.0 - np.sqrt(1.0 - lam * lam)) / lam if lam > 0 else 0.0
    z = np.exp(1j * thetas)
    w = (z + r) / (1.0 + r * z)
    s = np.sqrt(1.0 - lam * lam)

    for k in range(1, 6):
        g = z * (w ** (k - 1)) / (1.0 + lam * np.cos(thetas))
        Kg = 2.0 * np.pi * (apply_absD(rho * g) - g * absD_rho)
        mu_pred = 1.0 + (k - 1) * s
        resid = np.linalg.norm(Kg - mu_pred * g) / np.linalg.norm(g)
        assert resid < 1e-11


def test_daleckii_krein_critical_plane_waves():
    """Verify exact criticality lambda = 1:
    (i) embedded threshold eigenvalue K_1(tan(t/2)) = 1 * tan(t/2) with ||tan(t/2)||_{L^2(rho_1)} = 1,
    (ii) exact unitary conjugation of (K_1 - 1) on H_perp to (-i d/dx) oplus (+i d/dx) via Blaschke factor (x-i)/(x+i),
    (iii) exact ODE (1/2)(z+1)^2 f'(z) = xi f(z) for generalized Cayley plane waves."""
    z, xi, x = sp.symbols("z xi x")
    # (i) Exact threshold eigenvalue g_0(t) = tan(t/2) = sin(t)/(1+cos(t))
    t = sp.symbols("t", real=True)
    rho1 = (1 + sp.cos(t)) / (2 * sp.pi)
    g0 = sp.tan(t / 2)
    assert sp.simplify((g0 ** 2 * rho1 - (1 - sp.cos(t)) / (2 * sp.pi)).rewrite(sp.exp)) == 0
    assert sp.simplify(sp.integrate((1 - sp.cos(t)) / (2 * sp.pi), (t, -sp.pi, sp.pi)) - 1) == 0
    # 2*pi*(|D|(rho1*g0) - g0*|D|rho1) = sin(t) - tan(t/2)*cos(t) == tan(t/2)
    assert sp.simplify((sp.sin(t) - g0 * sp.cos(t) - g0).rewrite(sp.exp)) == 0

    # (ii) Exact Blaschke cancellation: (-i d/dx - 2/(1+x^2))((x-i)/(x+i) * psi(x)) == ((x-i)/(x+i)) * (-i psi'(x))
    psi = sp.Function("psi")(x)
    B = (x - sp.I) / (x + sp.I)
    lhs_h = -sp.I * sp.diff(B * psi, x) - 2 / (1 + x ** 2) * (B * psi)
    rhs_h = B * (-sp.I * sp.diff(psi, x))
    assert sp.simplify(lhs_h - rhs_h) == 0
    # And conjugate H^2(C_-) branch: (+i d/dx - 2/(1+x^2))((x+i)/(x-i) * psi(x)) == ((x+i)/(x-i)) * (+i psi'(x))
    Bm = (x + sp.I) / (x - sp.I)
    lhs_hm = sp.I * sp.diff(Bm * psi, x) - 2 / (1 + x ** 2) * (Bm * psi)
    rhs_hm = Bm * (sp.I * sp.diff(psi, x))
    assert sp.simplify(lhs_hm - rhs_hm) == 0

    # (iii) Generalized Cayley plane waves
    f = sp.exp(-xi) * sp.exp(xi * (z - 1) / (z + 1))
    lhs = sp.simplify(sp.Rational(1, 2) * (z + 1) ** 2 * sp.diff(f, z))
    rhs = sp.simplify(xi * f)
    assert sp.simplify(lhs - rhs) == 0


@pytest.mark.parametrize("lam", [1.25, 4.0 / 3.0, 1.5, 2.0, 3.0])
def test_daleckii_krein_weak_coupling_cayley_chebyshev(lam):
    """Verify exact weak-coupling eigenvalues mu_k = lam + (k-1)sqrt(lam(lam-1)) and G_k(y) via Chebyshev collocation."""
    s = np.sqrt(lam * (lam - 1.0))
    r = np.sqrt(lam) - np.sqrt(lam - 1.0)
    a = r * r
    M = 128
    # Grid in phi in (0, pi), y = cos(phi)
    phis = np.pi * (np.arange(1, M + 1)) / (M + 1)
    ys = np.cos(phis)
    h = 1.0 / (1.0 + ys * ys / (lam - 1.0))

    # Discrete sine transform maps sin(phi)*f(y) -> coefficients of U_m(y) (m = 0..M-1)
    # Apply N(U_m) = (m+1) U_m via DST-I!
    from scipy.fft import dst, idst
    def apply_N(f):
        s_f = np.sin(phis) * f
        c = dst(s_f, type=1)
        modes = np.arange(1, M + 1, dtype=float)
        return idst(modes * c, type=1) / np.sin(phis)

    Nh = apply_N(h)
    def U_poly(m, phi):
        if m < 0:
            return np.zeros_like(phi) if m == -1 else -U_poly(-m - 2, phi)
        return np.sin((m + 1) * phi) / np.sin(phi)

    for k in range(1, 7):
        Gk = U_poly(k, phis) + 2.0 * a * U_poly(k - 2, phis) + (a * a) * U_poly(k - 4, phis)
        lhs = s * (apply_N(h * Gk) - Gk * Nh)
        mu_k = lam + (k - 1) * s
        rhs = mu_k * h * Gk
        resid = np.linalg.norm(lhs - rhs) / np.linalg.norm(rhs)
        assert resid < 1e-10


def test_sp_casimir_ordering_inversion_numerical():
    """Verify on Sp(n) that odd adj mode (lam/2) < Sp class gap (sqrt(lam(lam-1))) < even Lambda^2_0 mode ((lam+sqrt)/2) for lam > 4/3."""
    for lam in [1.35, 1.5, 2.0, 5.0]:
        s = math.sqrt(lam * (lam - 1.0))
        mu_adj = 0.5 * lam
        mu_lam2 = 0.5 * (lam + s)
        assert mu_adj < s < mu_lam2


# ---------------------------------------------------------------------------
# Layer 3: Minkowski Orbital Normalization & SU(N) Schur Positivity (Thm 1.3)
# ---------------------------------------------------------------------------

def test_orbital_normalization_UN():
    N = 4
    rng = np.random.default_rng(101)
    t_vals = rng.uniform(0.25, 2.75, size=N)
    D = np.diag(np.exp(1j * t_vals))
    Z = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    Q, R = np.linalg.qr(Z)
    V = Q @ np.diag(np.diag(R) / np.abs(np.diag(R)))
    U0 = V @ D @ V.conj().T
    target = np.exp(1j * t_vals[0])

    def f_proj(U):
        ev, vec = np.linalg.eig(U)
        v = vec[:, np.argmin(np.abs(ev - target))]
        return v[0] * np.conj(v[1])

    f0 = f_proj(U0)
    eps = 1e-5
    lap_direct = sum(
        (f_proj(U0 @ expm(eps * E)) - 2 * f0 + f_proj(U0 @ expm(-eps * E))) / (eps * eps)
        for E in basis_u(N)
    )
    lap_orb = 0j
    for a in range(N):
        for b in range(a + 1, N):
            w = 1.0 / (4.0 * np.sin((t_vals[a] - t_vals[b]) / 2.0) ** 2)
            E1 = np.zeros((N, N), dtype=complex)
            E1[a, b] = 1.0 / np.sqrt(2.0); E1[b, a] = -1.0 / np.sqrt(2.0)
            E2 = np.zeros((N, N), dtype=complex)
            E2[a, b] = 1j / np.sqrt(2.0); E2[b, a] = 1j / np.sqrt(2.0)
            for E in (E1, E2):
                Vp = V @ expm(eps * E); Vm = V @ expm(-eps * E)
                lap_orb += w * (Vp[0, 0] * np.conj(Vp[1, 0]) - 2 * f0 + Vm[0, 0] * np.conj(Vm[1, 0])) / (eps * eps)
    assert abs((lap_direct / lap_orb).real - 1.0) < 5e-4


def test_orbital_normalization_Sp():
    n = 2
    N = 2 * n
    rng = np.random.default_rng(303)
    t_vals = rng.uniform(0.3, 2.4, size=n)
    D = np.diag(np.concatenate([np.exp(1j * t_vals), np.exp(-1j * t_vals)]))
    b_sp = basis_sp(n)
    V = random_group_elem(b_sp, seed=304)
    U0 = V @ D @ V.conj().T
    target = np.exp(1j * t_vals[0])

    def f_proj(U):
        ev, vec = np.linalg.eig(U)
        v = vec[:, np.argmin(np.abs(ev - target))]
        return v[0] * np.conj(v[1])

    f0 = f_proj(U0)
    eps = 1e-5
    # Verify Casimirs C_2(adj) = 2n+2 = 6 and C_2(Lambda^2_0) = 2n = 4
    for label, fn, expected in [
        ("adj", lambda W: W[0, 0] * np.conj(W[1, 0]) - W[0, n] * np.conj(W[1, n]), 2 * n + 2),
        ("Lambda^2_0", lambda W: W[0, 0] * np.conj(W[1, 0]) + W[0, n] * np.conj(W[1, n]), 2 * n),
    ]:
        fv0 = fn(V)
        cas = -sum((fn(V @ expm(eps * E)) - 2 * fv0 + fn(V @ expm(-eps * E))) / (eps * eps) for E in b_sp)
        assert abs((cas / fv0).real - expected) < 5e-4


@pytest.mark.parametrize("lam", [1.5, 2.0, 3.0])
def test_arc_confinement_stieltjes_and_barrier(lam):
    """Verify exact Stieltjes transform G(z) = lam*(sqrt((z-x_c)/(z-1)) - 1) and exterior barrier
    Psi_tilde_lam(cos(theta)) == Psi_lam(theta) > 0 from the self-contained proof of Lemma 2.2."""
    from scipy.integrate import quad

    xc = 1.0 - 2.0 / lam
    # 1. Total mass of pushforward equilibrium measure dmu_eq = (lam/pi) sqrt((x-xc)/(1-x)) dx on [xc, 1]
    # Substitute x = xc + (1-xc)*sin^2(phi) to remove the (1-x)^{-1/2} endpoint singularity cleanly.
    mass, _ = quad(lambda phi: (lam / np.pi) * (2.0 * (1.0 - xc) * np.sin(phi) ** 2), 0.0, 0.5 * np.pi)
    assert abs(mass - 1.0) < 1e-14

    # 2. Exact Stieltjes transform G(z) at exterior real point x < xc and complex point z = 0.2 + 0.7j
    for z in [-0.9, xc - 0.15, 0.2 + 0.7j]:
        def st_kern(phi, part):
            t_val = xc + (1.0 - xc) * (np.sin(phi) ** 2)
            w_val = (lam / np.pi) * (2.0 * (1.0 - xc) * (np.sin(phi) ** 2))
            val = w_val / (z - t_val)
            return float(np.real(val)) if part == "re" else float(np.imag(val))
        num_re, _ = quad(lambda phi: st_kern(phi, "re"), 0.0, 0.5 * np.pi)
        num_im, _ = quad(lambda phi: st_kern(phi, "im"), 0.0, 0.5 * np.pi)
        G_num = num_re + 1j * num_im
        G_ex = lam * (np.sqrt((z - xc) / (z - 1.0)) - 1.0)
        assert abs(G_num - G_ex) < 1e-13

    # 3. Exact equality of x-space barrier Psi_tilde_lam(cos(theta)) and angle-space barrier Psi_lam(theta) > 0
    theta_c = 2.0 * np.arcsin(1.0 / np.sqrt(lam))
    theta_test = 0.5 * (theta_c + np.pi)
    x_test = np.cos(theta_test)
    psi_x, _ = quad(lambda t: lam * np.sqrt((xc - t) / (1.0 - t)), x_test, xc, limit=200)
    psi_th, _ = quad(lambda s: 2.0 * np.sqrt(lam) * np.cos(0.5 * s) * np.sqrt(lam * np.sin(0.5 * s) ** 2 - 1.0), theta_c, theta_test, limit=200)
    assert psi_x > 0.0
    assert abs(psi_x - psi_th) < 1e-11


@pytest.mark.parametrize("N,beta", [(2, 1.5), (3, 2.5), (4, 4.0)])
def test_su_vs_u_partition_function_schur_positivity(N, beta):
    """Verify exact Toeplitz Fourier coefficients c_k = det(I_{j-l+k}(beta)) > 0 and Z_SU(beta) >= Z_U(beta)."""
    # Exact U(N) character expansion: Z_{U(N), k}(beta) = det_{1<=j,l<=N} I_{j - l + k}(beta)
    def Z_sector(k):
        M = np.array([[bessel_iv(j - l + k, beta) for l in range(N)] for j in range(N)], dtype=float)
        return float(np.linalg.det(M))

    z_u = Z_sector(0)
    assert z_u > 0
    z_su = z_u
    for k in range(1, 15):
        ck = Z_sector(k)
        assert ck >= -1e-15
        z_su += 2.0 * ck
    assert z_su > z_u


# ---------------------------------------------------------------------------
# Layer 4: Exact B_n = SO(2n+1) std-Sector QES, Intertwiner & Liouville (Thm 1.4)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3])
def test_bn_std_orbital_potential_exact(n):
    """Verify directly on SO(2n+1) that -L_0 v(U) = [sum_a 1/(4 sin^2(t_a/2))] v(U) for +1 eigenvector v(U)."""
    N = 2 * n + 1
    rng = np.random.default_rng(42 + n)
    thetas = rng.uniform(0.35, 2.45, size=n)
    D = np.eye(N)
    for a, t in enumerate(thetas):
        D[2 * a, 2 * a] = np.cos(t); D[2 * a, 2 * a + 1] = -np.sin(t)
        D[2 * a + 1, 2 * a] = np.sin(t); D[2 * a + 1, 2 * a + 1] = np.cos(t)
    b = basis_so(N)
    V = random_group_elem(b, seed=800 + n)
    U0 = V @ D @ V.T
    v0 = V[:, -1]

    def get_v(U):
        _, _, Vt = np.linalg.svd(U - np.eye(N))
        v = Vt[-1]
        return -v if np.dot(v, v0) < 0 else v

    eps = 1e-5
    lap_v = sum((get_v(U0 @ expm(eps * E)) - 2 * v0 + get_v(U0 @ expm(-eps * E))) / (eps * eps) for E in b)
    pred = sum(1.0 / (4.0 * np.sin(t / 2.0) ** 2) for t in thetas)
    ratios = -lap_v / v0
    assert np.max(np.abs(ratios - pred)) / pred < 2e-3


@pytest.mark.parametrize("n_val,lam", [(1, 0.0), (1, 1.0), (2, 0.0), (2, 1.0), (2, 2.0), (3, 0.5), (3, 2.0), (5, 1.0)])
def test_bn_std_jacobi_dual_isospectrality(n_val, lam):
    """Verify to 12+ digits that E_{n-1}(h_{2beta, 2n}^{std}) == 2*lambda_min(J_{n,beta}^{std}) + beta + 1/4."""
    beta = lam * n_val
    M = 55
    # 1. h^{std} in Jacobi(3/2, 1/2) basis
    xs1, ws1 = roots_jacobi(M + 20, 1.5, 0.5)
    Phi1 = np.zeros((M, len(xs1)))
    for k in range(M):
        p = eval_jacobi(k, 1.5, 0.5, xs1)
        Phi1[k] = p / np.sqrt(np.sum(ws1 * p * p))
    V1 = beta * beta * (1.0 - xs1 * xs1) - 2.0 * beta * n_val * xs1
    H1 = np.diag([(k + 1.5) ** 2 for k in range(M)]) + (Phi1 * (ws1 * V1)) @ Phi1.T
    ev1 = eigh(H1, eigvals_only=True)
    gap_from_h = 0.5 * (ev1[n_val - 1] - beta - 0.25)

    # 2. Jacobi dual J_{n,beta}^{std} in Jacobi(n+1/2, n-1/2) basis
    xs2, ws2 = roots_jacobi(M + 20, n_val + 0.5, n_val - 0.5)
    Phi2 = np.zeros((M, len(xs2)))
    for k in range(M):
        p = eval_jacobi(k, n_val + 0.5, n_val - 0.5, xs2)
        Phi2[k] = p / np.sqrt(np.sum(ws2 * p * p))
    V2 = 0.5 * n_val * (n_val + 1) + 0.5 * beta * beta * (1.0 - xs2 * xs2) - beta * (xs2 + 0.5)
    H2 = np.diag([0.5 * k * (k + 2 * n_val + 1) for k in range(M)]) + (Phi2 * (ws2 * V2)) @ Phi2.T
    ev2 = eigh(H2, eigvals_only=True)
    gap_from_J = ev2[0]

    assert abs(gap_from_h - gap_from_J) < 1e-11
    if lam == 0.0:
        assert abs(gap_from_J - 0.5 * n_val * (n_val + 1)) < 1e-12
    if n_val >= 2:
        assert gap_from_J >= 0.5 * n_val * (n_val - 1) + 0.25 - 1e-12
        assert gap_from_J > (2 * n_val - 1) / 4.0


def test_bn_std_liouville_exact_symbolic_identity():
    """Verify symbolically that Liouville transformation of J_{n,beta}^{std} yields exact U_{n,beta}^{std}(t)."""
    t, beta, n = sp.symbols("t beta n", real=True, positive=True)
    S = sp.sin(t / 2) ** (n + 1) * sp.cos(t / 2) ** n
    cent = sp.Rational(1, 2) * sp.diff(S, t, 2) / S
    V_orig = n * (n + 1) / sp.Integer(2) + beta ** 2 * sp.sin(t) ** 2 / sp.Integer(2) - beta * (sp.cos(t) + sp.Rational(1, 2))
    U_exact = (
        n * (n - 1) / (2 * sp.sin(t) ** 2)
        + beta ** 2 * sp.sin(t) ** 2 / sp.Integer(2)
        + n / (4 * sp.sin(t / 2) ** 2)
        - beta * (sp.cos(t) + sp.Rational(1, 2))
        - sp.Rational(1, 8)
    )
    assert sp.simplify(cent + V_orig - U_exact) == 0


# ---------------------------------------------------------------------------
# Layer 5: Zero-Float AST & Certificate Integrity
# ---------------------------------------------------------------------------

def test_verify_zero_float_ast_zero_floats():
    with open(VERIFY_SCRIPT, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=VERIFY_SCRIPT)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            assert not isinstance(node.value, (float, complex))
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                assert node.func.id != "float"


def test_certificates_json_present_and_valid():
    assert os.path.isfile(CERT_PATH), "Run scripts/verify_zero_float.py first"
    with open(CERT_PATH, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    assert data["ast_zero_float_counts"] == [0, 0, 0]
    assert data["precision_dps"] == 65
    assert data["theorem_1_1_cayley_resolvent"]["Sp_cayley_threshold_exact"] == "4/3"
    assert len(data["theorem_1_2_daleckii_krein"]["symbolic_cayley_chebyshev_k1_to_k8"]) == 8
    assert data["theorem_1_4_Bn_std_sector"]["exact_intertwiner_obstruction"] == "0"
    assert len(data["theorem_1_4_Bn_std_sector"]["certified_temple_enclosures"]) == 16
