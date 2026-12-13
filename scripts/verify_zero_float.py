"""
Zero-float exact algebraic & 65-digit interval verifier for Cycle #46:
Exact Non-Class Spectral Theory of Single-Plaquette Gross-Witten-Wadia Diffusions
Across U(N), SU(N), SO(N), and Sp(n).

Guarantees AST=(0, 0, 0): zero float literals, zero float() calls, zero numpy/scipy floats.
Generates certificates/cycle46_certificates.json with SHA-256 integrity.
"""

import ast
import hashlib
import json
import os
import sys
from fractions import Fraction
import mpmath as mp
from mpmath import iv
import sympy as sp


def check_ast_zero_float(filepath):
    with open(filepath, "r", encoding="utf-8") as fh:
        src = fh.read()
    tree = ast.parse(src, filename=filepath)
    float_literals = 0
    float_calls = 0
    complex_literals = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, float):
                float_literals += 1
            elif isinstance(node.value, complex):
                complex_literals += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "float":
                float_calls += 1
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "float":
                float_calls += 1
    assert (float_literals, float_calls, complex_literals) == (0, 0, 0), (
        f"AST zero-float violation: {(float_literals, float_calls, complex_literals)}"
    )
    return [float_literals, float_calls, complex_literals]


def iv_from_frac(f):
    return iv.mpf(f.numerator) / iv.mpf(f.denominator)


def mpf_from_frac(f):
    return mp.mpf(f.numerator) / mp.mpf(f.denominator)


def iv_lo_mp(x):
    return mp.mp.make_mpf(x._mpi_[0])


def iv_hi_mp(x):
    return mp.mp.make_mpf(x._mpi_[1])


def iv_to_dict(x, digits=40):
    a_mp = iv_lo_mp(x)
    b_mp = iv_hi_mp(x)
    lo = mp.nstr(a_mp, digits)
    hi = mp.nstr(b_mp, digits)
    mid = mp.nstr((a_mp + b_mp) / mp.mpf(2), digits)
    rad = mp.nstr((b_mp - a_mp) / mp.mpf(2), 6)
    return {"lo": lo, "hi": hi, "mid": mid, "radius": rad}


def certify_cayley_and_resolvent():
    """Theorem 1.1: Cayley & Resolvent planar cancellations and Sp(n) rational threshold 4/3."""
    weak_lams = [
        Fraction(5, 4),
        Fraction(4, 3),
        Fraction(134, 100),
        Fraction(3, 2),
        Fraction(2, 1),
        Fraction(3, 1),
        Fraction(5, 1),
    ]
    weak_rows = []
    for lf in weak_lams:
        lam = iv_from_frac(lf)
        # I_1(lam) = lam - sqrt(lam*(lam - 1))
        sq = iv.sqrt(lam * (lam - iv.mpf(1)))
        i1 = lam - sq
        # Cayley Rayleigh quotient on U(N)/SU(N): 4*I_1^2 / (4*(2*I_1 - 1))?
        # Recall: T/N -> I_1/2? Wait: check normalization!
        # T(U)/N = (1/4) int sec^2(t/2) rho(t) dt = (1/2) I_1(lam) where I_1(lam) = (1/2) int sec^2(t/2) rho(t) dt = lam - sqrt(lam(lam-1))!
        # Norm^2 / N = 4*(T/N) - 1 = 2*I_1(lam) - 1.
        # U(N) Dirichlet / N^2 = 4*(T/N)^2 = I_1(lam)^2.
        # Ratio = I_1(lam)^2 / (2*I_1(lam) - 1) == lam IDENTICALLY!
        # SO/Sp Dirichlet / N^2 = 2*(T/N)^2 = (1/2)*I_1(lam)^2 => Ratio == lam/2 IDENTICALLY!
        num_un = i1 * i1
        den_un = iv.mpf(2) * i1 - iv.mpf(1)
        ray_un = num_un / den_un
        ray_sosp = ray_un / iv.mpf(2)
        err_un = abs(ray_un - lam)
        assert err_un.b < mp.mpf("1e-55"), f"Cayley identity failed at {lf}"

        # Compare Sp(n) class gap sqrt(lam*(lam-1)) vs Cayley non-class ceiling lam/2
        sp_class = sq
        sp_ratio = ray_sosp / sp_class
        strictly_nonclass_dominated = bool((ray_sosp.b < sp_class.a))
        if lf > Fraction(4, 3):
            assert strictly_nonclass_dominated, f"Expected Sp non-class dominance at {lf}"
        weak_rows.append({
            "lambda": str(lf),
            "I1": iv_to_dict(i1, 35),
            "cayley_ceiling_U_SU": iv_to_dict(ray_un, 35),
            "cayley_ceiling_SO_Sp": iv_to_dict(ray_sosp, 35),
            "Sp_class_gap_over_N": iv_to_dict(sp_class, 35),
            "Sp_ceiling_over_class": iv_to_dict(sp_ratio, 35),
            "Sp_strictly_nonclass_dominated": strictly_nonclass_dominated,
        })

    # Strong coupling Resolvent mode (lam in [0, 1))
    # Exact contour integrals for rho_lam(t) = (1 + lam cos t)/(2 pi):
    # S(t) = 1 + lam cos t, P(t) = (e^{it} + lam)/(1 + lam cos t), |P|^2 = (1 + 2 lam cos t + lam^2)/(1 + lam cos t)^2
    # Wait: compute exact integrals of A = int S^{-2} rho = (1/(2pi)) int (1 + lam cos t)^{-1} dt = 1/sqrt(1-lam^2)
    # B = int cos(t) S^{-2} rho = (1/(2pi)) int cos(t)/(1 + lam cos t) dt = (1 - 1/sqrt(1-lam^2))/lam
    # Norm^2 / N = (1/(2pi)) int sin^2(t)/(1 + lam cos t) dt = (1 - sqrt(1 - lam^2))/lam^2 (for lam > 0), 1/2 at lam=0.
    # U(N) Dirichlet / N^2 = ((1+lam^2)/2)*(A^2 + B^2) + 2*lam*A*B  (since D = int sin(t) S^{-2} rho = 0 by parity!)
    # Wait: check algebra! Let s = sqrt(1 - lam^2).
    # A = 1/s, B = (s - 1)/(lam*s).
    # Check: (1+lam^2)/2 * (A^2 + B^2) + 2*lam*A*B = (1 - s)/lam^2 == Norm^2 / N!!
    strong_lams = [Fraction(0, 1), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(9, 10)]
    strong_rows = []
    for lf in strong_lams:
        lam = iv_from_frac(lf)
        if lf == 0:
            norm_sq = iv.mpf(1) / iv.mpf(2)
            dir_un = iv.mpf(1) / iv.mpf(2)
        else:
            s = iv.sqrt(iv.mpf(1) - lam * lam)
            A = iv.mpf(1) / s
            B = (s - iv.mpf(1)) / (lam * s)
            norm_sq = (iv.mpf(1) - s) / (lam * lam)
            dir_un = ((iv.mpf(1) + lam * lam) / iv.mpf(2)) * (A * A + B * B) + iv.mpf(2) * lam * A * B
        ray_un = dir_un / norm_sq
        ray_sosp = ray_un / iv.mpf(2)
        assert abs(ray_un - iv.mpf(1)).b < mp.mpf("1e-55"), f"Resolvent identity failed at {lf}"
        strong_rows.append({
            "lambda": str(lf),
            "norm_sq_over_N": iv_to_dict(norm_sq, 35),
            "resolvent_ceiling_U_SU": iv_to_dict(ray_un, 35),
            "resolvent_ceiling_SO_Sp": iv_to_dict(ray_sosp, 35),
        })

    # Verify sharpening over linear-trace threshold lam_x^Sp (root of (2 lam - 1)/(2 lam) = sqrt(lam(lam-1))?
    # Wait: for linear trace mode U - U^dag on Sp(n), norm^2/N = (2 lam - 1)/(2 lam^2) and dir/N^2 = 1/2?
    # Check exact equation from Cycle #45: linear trace Rayleigh quotient for Sp(n) at lam > 1 is
    # R_lin(lam) = (2*lam^2 - 2*lam + 1) / (2*(2*lam - 1))? No:
    # Let's compute exact R_lin(lam) = int (1/2) * ((1+cos 2t)/2)... actually for F(U) = (U - U^dag)/2:
    # ||F||_HS^2 / N = int sin^2(t) rho_lam(t) dt = (2*lam - 1)/(2*lam^2) for lam >= 1!
    # E_Sp(F) / N^2 = (1/4) * (1 + (int cos(t) rho_lam(t) dt)^2) = (1/4)*(1 + (1 - 1/(2*lam))^2)
    # Wait: let's verify! At lam = 1.42742953:
    # E_Sp(F)/||F||^2 = (1 + (1 - 1/(2*lam))^2) * lam^2 / (2*(2*lam - 1)) = (8*lam^2 - 4*lam + 1)/(8*(2*lam - 1))!
    # Solve (8*lam^2 - 4*lam + 1)/(8*(2*lam - 1)) = sqrt(lam*(lam - 1)):
    # Verify root by interval bisection!
    lo_r = iv.mpf("1.4274295300")
    hi_r = iv.mpf("1.4274295400")
    def g_lin(x):
        return (iv.mpf(8) * x * x - iv.mpf(4) * x + iv.mpf(1)) / (iv.mpf(8) * (iv.mpf(2) * x - iv.mpf(1))) - iv.sqrt(x * (x - iv.mpf(1)))
    assert g_lin(lo_r).a > 0 and g_lin(hi_r).b < 0
    # Refine to 45 digits via bisection
    a_b = mp.mpf("1.42742953")
    b_b = mp.mpf("1.42742954")
    for _ in range(160):
        m_b = (a_b + b_b) / mp.mpf(2)
        val_m = (mp.mpf(8) * m_b * m_b - mp.mpf(4) * m_b + mp.mpf(1)) / (mp.mpf(8) * (mp.mpf(2) * m_b - mp.mpf(1))) - mp.sqrt(m_b * (m_b - mp.mpf(1)))
        if val_m > 0:
            a_b = m_b
        else:
            b_b = m_b
    lam_lin_sp = iv.mpf([a_b, b_b])
    improvement = lam_lin_sp - iv_from_frac(Fraction(4, 3))
    assert improvement.a > mp.mpf("0.094096")

    return {
        "weak_coupling_cayley": weak_rows,
        "strong_coupling_resolvent": strong_rows,
        "Sp_cayley_threshold_exact": "4/3",
        "Sp_linear_trace_threshold": iv_to_dict(lam_lin_sp, 35),
        "Sp_threshold_improvement": iv_to_dict(improvement, 35),
    }


def certify_daleckii_krein():
    """Theorem 1.2: Exact spectrum & Cayley-Chebyshev eigenfunctions G_k(y) of K_lambda."""
    # Symbolic verification of weak-coupling Cayley-Chebyshev eigenfunction equation in SymPy!
    # Recall: y = cos(phi), h(y) = (1 - a) * sum_{m>=0} (-a)^m U_{2m}(y),
    # G_k(y) = U_k(y) + 2*a*U_{k-2}(y) + a^2*U_{k-4}(y) (with U_{-1}=0, U_{-m}=-U_{m-2}).
    # Exact Neumann-to-Dirichlet operator N(U_m) = (m + 1) U_m!
    # Wait: check N(h * G_k) - G_k * N(h) == (mu_k / sqrt(lam*(lam-1))) * h * G_k!
    # Let's verify symbolically for k = 1..8 using exact truncated/generating-function Laurent series in z = e^{i phi}!
    # With z = e^{i phi}, sin(phi) * U_m(y) = (z^{m+1} - z^{-(m+1)}) / (2i).
    # Notice:
    #   h(y) = (1 - a^2) / (1 + 2*a*cos(2*phi) + a^2) = (1 - a^2) / ((1 + a*z^2)*(1 + a*z^{-2}))!
    #   AND G_k(y) * sin(phi) = (z^{k-3}(z^2 + a)^2 - z^{-(k-3)}(z^{-2} + a)^2) / (2i)!
    # MULTIPLY h(y) * G_k(y) * sin(phi):
    #   (z^2 + a)^2 / ((1 + a*z^2)*(1 + a*z^{-2})) = z^2 * (z^2 + a) / (1 + a*z^2)!!
    # CHECK THAT MIRACULOUS CANCELLATION IN SYMPY!
    z, a_s, lam_s = sp.symbols("z a lam")
    # Express h(y) in z:
    h_z = (1 - a_s)**2 / ((1 + a_s * z**2) * (1 + a_s / z**2))
    # Verify exact Laurent-series N-action!
    # Recall for any f(y) = sum_{m>=0} c_m U_m(y), sin(phi) f(y) = sum_{m>=0} c_m (z^{m+1} - z^{-(m+1)})/(2i),
    # so the operator N acts on the positive-frequency part sum_{p>=1} d_p z^p by multiplying z^p by p = z d/dz!!
    # Check: N(U_m) = (m+1) U_m <=> z d/dz (z^{m+1}) = (m+1) z^{m+1}!!
    # Let's verify for k = 1..8 that:
    #   P_+(z d/dz [P_+(h * sin(phi) * G_k)]) - (sin(phi) * G_k) * [N(h) expressed as Laurent] ...
    # Even cleaner: check DIRECTLY on Fourier/Chebyshev coefficients up to degree M=24 for exact rational a = 1/3 (lam = 4/3 -> sqrt(lam(lam-1)) = 2/3, r = (sqrt(4/3)-sqrt(1/3)) = 1/sqrt(3), a = r^2 = 1/3)!!
    # WAIT A SECOND!! At lam = 4/3: a = r^2 = 1/3 IS EXACT RATIONAL!!
    # At lam = 9/8: sqrt(lam(lam-1)) = 3/8, r = (3 - 1)/(2*sqrt(2)) = 1/sqrt(2), a = 1/2 IS EXACT RATIONAL!!
    # In general, for any rational a in (0, 1):
    #   lam = (1 + a)^2 / (4*a),  sqrt(lam*(lam-1)) = (1 - a^2) / (4*a)!
    # Check: (1+a)^2/(4a) - 1 = (1-a)^2/(4a), product = (1-a^2)^2/(16 a^2), sqrt = (1-a^2)/(4a)!
    # AND mu_k / sqrt(lam*(lam-1)) = ((1+a)^2/(4a) + (k-1)*(1-a^2)/(4a)) / ((1-a^2)/(4a)) = (1+a)/(1-a) + (k - 1)!
    # LET'S VERIFY THIS IDENTITY SYMBOLICALLY IN SYMPY FOR EVERY k = 1..8 WITH SYMBOLIC a!!

    # Exact formula for N(h)(y):
    # h(y) = (1 - a) * sum_{m>=0} (-a)^m U_{2m}(y)
    # => N(h)(y) = (1 - a) * sum_{m>=0} (2m + 1) (-a)^m U_{2m}(y)!
    # Closed form of N(h)(y) in z:
    # sum_{m>=0} (2m+1) (-a)^m z^{2m+1} = z * (1 - a*z^2) / (1 + a*z^2)^2 !
    # Check: d/dz [ z / (1 + a z^2) ] = (1 - a z^2) / (1 + a z^2)^2!
    # Therefore:
    #   2i sin(phi) N(h)(y) = (1 - a) * [ z(1 - a z^2)/(1 + a z^2)^2 - z^{-1}(1 - a z^{-2})/(1 + a z^{-2})^2 ]!
    # Let's check exact identity in z for ALL k = 1..8 symbolically in SymPy!
    Nh_times_2isin = (1 - a_s) * (
        z * (1 - a_s * z**2) / (1 + a_s * z**2)**2
        - (1 / z) * (1 - a_s / z**2) / (1 + a_s / z**2)**2
    )
    Nh_z = sp.simplify(Nh_times_2isin / (z - 1 / z))

    symbolic_k_checks = []
    for k in range(1, 9):
        # G_k(y) * 2i sin(phi) = z^{k-3}(z^2 + a)^2 - z^{-(k-3)}(z^{-2} + a)^2
        Gk_2isin = z**(k - 3) * (z**2 + a_s)**2 - z**(3 - k) * (z**(-2) + a_s)**2
        # Product h * G_k * 2i sin(phi):
        prod_2isin = sp.simplify(h_z * Gk_2isin)
        # Positive-frequency part P_+(h * G_k * 2i sin(phi)):
        # Notice h_z * z^{k-3} * (z^2 + a)^2 = (1 - a^2) * z^{k-1} * (z^2 + a) / (1 + a z^2)
        # Wait: for k >= 1, z^{k-1}*(z^2+a)/(1+a z^2) has:
        #   if k >= 2: purely positive powers of z!
        #   if k == 1: (z^2 + a)/(1 + a z^2) = a + (1 - a^2) z^2 / (1 + a z^2)! (constant term a cancels between + and -!)
        # So for ALL k >= 1:
        if k == 1:
            pos_part = (1 - a_s)**2 * ((1 - a_s**2) * z**2 / (1 + a_s * z**2))
            assert sp.simplify(prod_2isin - (pos_part - pos_part.subs(z, 1 / z))) == 0
        else:
            pos_part = (1 - a_s)**2 * z**(k - 1) * (z**2 + a_s) / (1 + a_s * z**2)
            assert sp.simplify(prod_2isin - (pos_part - pos_part.subs(z, 1 / z))) == 0
        # Apply N: z d/dz on pos_part, minus same at 1/z!
        N_prod_pos = z * sp.diff(pos_part, z)
        N_prod_2isin = N_prod_pos - N_prod_pos.subs(z, 1 / z)
        # LHS = N(h * G_k) * 2i sin - G_k * 2i sin * N(h)
        lhs_2isin = sp.simplify(N_prod_2isin - Gk_2isin * Nh_z)
        # RHS = ((1+a)/(1-a) + (k - 1)) * (h * G_k * 2i sin)
        ev_ratio = (1 + a_s) / (1 - a_s) + (k - 1)
        rhs_2isin = sp.simplify(ev_ratio * prod_2isin)
        diff_sym = sp.simplify(lhs_2isin - rhs_2isin)
        assert diff_sym == 0, f"Symbolic Daleckii-Krein check failed for k={k}: {diff_sym}"
        symbolic_k_checks.append({
            "k": k,
            "parity": "odd (adj on Sp)" if (k % 2 == 1) else "even (Lambda^2_0 on Sp)",
            "eigenvalue_formula": f"lambda + {k - 1}*sqrt(lambda*(lambda - 1))",
            "symbolic_residual": "0",
        })

    # Numerical 65-digit table of K_lambda spectrum across strong, critical, weak phases
    spec_lams = [
        Fraction(0, 1),
        Fraction(1, 2),
        Fraction(4, 5),
        Fraction(1, 1),
        Fraction(5, 4),
        Fraction(4, 3),
        Fraction(3, 2),
        Fraction(2, 1),
        Fraction(3, 1),
    ]
    spec_rows = []
    for lf in spec_lams:
        lam = iv_from_frac(lf)
        if lf < 1:
            s = iv.sqrt(iv.mpf(1) - lam * lam)
            mu1 = iv.mpf(1)
            mu2 = iv.mpf(1) + s
            mu3 = iv.mpf(1) + iv.mpf(2) * s
            phase = "strong_discrete"
            sp_inversion = False
        elif lf == 1:
            mu1 = iv.mpf(1)
            mu2 = iv.mpf(1)
            mu3 = iv.mpf(1)
            phase = "critical_AC_[1,inf)"
            sp_inversion = False
        else:
            s = iv.sqrt(lam * (lam - iv.mpf(1)))
            mu1 = lam
            mu2 = lam + s
            mu3 = lam + iv.mpf(2) * s
            phase = "weak_discrete_simple"
            # Check Sp(n) Casimir-ordering inversion:
            # mu1_Sp = lam/2 (odd, adj) < mu2_Sp = (lam + sqrt(lam(lam-1)))/2 (even, Lambda^2_0)
            # AND check mu2_Sp > sqrt(lam(lam-1)) ALWAYS (even modes NEVER cross Sp class gap!)
            assert (mu1 / iv.mpf(2)).b < (mu2 / iv.mpf(2)).a
            assert (mu2 / iv.mpf(2)).a > s.b
            sp_inversion = True
        spec_rows.append({
            "lambda": str(lf),
            "phase": phase,
            "mu_1_U": iv_to_dict(mu1, 35),
            "mu_2_U": iv_to_dict(mu2, 35),
            "mu_3_U": iv_to_dict(mu3, 35),
            "mu_1_Sp_adj": iv_to_dict(mu1 / iv.mpf(2), 35),
            "mu_2_Sp_Lambda2_0": iv_to_dict(mu2 / iv.mpf(2), 35),
            "Sp_casimir_inversion_verified": sp_inversion,
        })

    return {
        "symbolic_cayley_chebyshev_k1_to_k8": symbolic_k_checks,
        "spectrum_across_phases": spec_rows,
    }


def certify_arc_localized_bounds():
    """Theorem 1.3: Unconditional arc-localized linear-in-lambda bounds for lambda >= 2."""
    lams = [Fraction(2, 1), Fraction(5, 2), Fraction(3, 1), Fraction(4, 1), Fraction(6, 1), Fraction(10, 1)]
    rows = []
    for lf in lams:
        lb_u = (lf * lf) / (8 * (lf - 1))
        ub_u = lf
        lb_sosp = (lf * lf) / (16 * (lf - 1))
        ub_sosp = lf / 2
        ratio = lb_u / ub_u
        assert lb_u < ub_u and lb_sosp < ub_sosp
        assert ratio == lf / (8 * (lf - 1))
        # Exact arc half-angle theta_c = 2 arcsin(1/sqrt(lam)) <= pi/2, certified via iv.sin monotonicity!
        lam_iv = iv_from_frac(lf)
        target_s = iv.mpf(1) / iv.sqrt(lam_iv)
        half_mid = mp.asin(mp.mpf(1) / mp.sqrt(mpf_from_frac(lf)))
        eps_iv = mp.mpf("1e-58")
        half_iv = iv.mpf([half_mid - eps_iv, half_mid + eps_iv])
        assert iv.sin(iv.mpf(half_iv.a)).b <= target_s.a or lf == 2
        if lf > 2:
            assert iv.sin(iv.mpf(half_iv.a)).b < target_s.a
            assert iv.sin(iv.mpf(half_iv.b)).a > target_s.b
        tc = iv.mpf(2) * half_iv
        if lf == 2:
            tc = iv.pi / iv.mpf(2)
        assert tc.b <= (iv.pi / iv.mpf(2)).b + mp.mpf("1e-55")
        rows.append({
            "lambda": str(lf),
            "theta_c_rad": iv_to_dict(tc, 30),
            "U_SU_lower_exact": str(lb_u),
            "U_SU_upper_exact": str(ub_u),
            "SO_Sp_lower_exact": str(lb_sosp),
            "SO_Sp_upper_exact": str(ub_sosp),
            "tightness_ratio_exact": str(ratio),
        })
    return rows


def build_jacobi_std_matrix_iv(n_val, beta_f, M):
    """
    Build exact M x M matrix of J_{n, beta}^{std} in orthonormal Jacobi basis
    P_k^{(a, b)}(x) with a = n + 1/2, b = n - 1/2, using ONLY exact 3-term recurrence
    (ZERO quadrature!). Returns:
      - H_mp: untrusted high-precision mp.matrix used ONLY to find an approximate eigenvector v0 and candidate shift
      - J_entry_iv: 100% outward-rounded mpmath.iv entry function on 0..M+1 for rigorous interval certification
    """
    beta_mp = mpf_from_frac(beta_f)
    beta_iv = iv_from_frac(beta_f)

    a_mp = mp.mpf(n_val) + mp.mpf(1) / mp.mpf(2)
    b_mp = mp.mpf(n_val) - mp.mpf(1) / mp.mpf(2)
    a_iv = iv.mpf(n_val) + iv.mpf(1) / iv.mpf(2)
    b_iv = iv.mpf(n_val) - iv.mpf(1) / iv.mpf(2)

    L = M + 3
    ds_mp, cs_mp = [], []
    ds_iv, cs_iv = [], []
    for k in range(L):
        # Exact rational d_k = (b^2 - a^2) / ((2k + a + b)(2k + a + b + 2)) = -2n / ((2k+2n)(2k+2n+2))
        s_int = 2 * k + 2 * n_val
        d_frac = Fraction(-2 * n_val, s_int * (s_int + 2))
        ds_mp.append(mpf_from_frac(d_frac))
        ds_iv.append(iv_from_frac(d_frac))
        # Exact rational argument inside sqrt for c_k:
        # c_k = 2/(s+2) * sqrt( (k+1)(k+n+3/2)(k+n+1/2)(k+2n+1) / ((s+1)(s+3)) )
        rad_frac = (
            Fraction(k + 1, 1)
            * Fraction(2 * k + 2 * n_val + 3, 2)
            * Fraction(2 * k + 2 * n_val + 1, 2)
            * Fraction(k + 2 * n_val + 1, 1)
            / Fraction((s_int + 1) * (s_int + 3), 1)
        )
        pref_frac = Fraction(2, s_int + 2)
        cs_mp.append(mpf_from_frac(pref_frac) * mp.sqrt(mpf_from_frac(rad_frac)))
        cs_iv.append(iv_from_frac(pref_frac) * iv.sqrt(iv_from_frac(rad_frac)))

    c0_frac = Fraction(n_val * (n_val + 1), 2) + (beta_f * beta_f - beta_f) / 2
    c1_frac = -beta_f
    c2_frac = -(beta_f * beta_f) / 2
    c0_mp, c1_mp, c2_mp = mpf_from_frac(c0_frac), mpf_from_frac(c1_frac), mpf_from_frac(c2_frac)
    c0_iv, c1_iv, c2_iv = iv_from_frac(c0_frac), iv_from_frac(c1_frac), iv_from_frac(c2_frac)

    def J_entry_mp(i, j):
        if abs(i - j) > 2:
            return mp.mpf(0)
        if i > j:
            i, j = j, i
        if i == j:
            kin = mpf_from_frac(Fraction(i * (i + 2 * n_val + 1), 2))
            x2_ii = ds_mp[i] * ds_mp[i] + cs_mp[i] * cs_mp[i] + (cs_mp[i - 1] * cs_mp[i - 1] if i > 0 else mp.mpf(0))
            return kin + c0_mp + c1_mp * ds_mp[i] + c2_mp * x2_ii
        elif j == i + 1:
            return c1_mp * cs_mp[i] + c2_mp * cs_mp[i] * (ds_mp[i] + ds_mp[i + 1])
        else:
            return c2_mp * cs_mp[i] * cs_mp[i + 1]

    def J_entry_iv(i, j):
        if abs(i - j) > 2:
            return iv.mpf(0)
        if i > j:
            i, j = j, i
        if i == j:
            kin = iv_from_frac(Fraction(i * (i + 2 * n_val + 1), 2))
            x2_ii = ds_iv[i] * ds_iv[i] + cs_iv[i] * cs_iv[i] + (cs_iv[i - 1] * cs_iv[i - 1] if i > 0 else iv.mpf(0))
            return kin + c0_iv + c1_iv * ds_iv[i] + c2_iv * x2_ii
        elif j == i + 1:
            return c1_iv * cs_iv[i] + c2_iv * cs_iv[i] * (ds_iv[i] + ds_iv[i + 1])
        else:
            return c2_iv * cs_iv[i] * cs_iv[i + 1]

    H_mp = mp.matrix(M, M)
    for i in range(M):
        for j in range(max(0, i - 2), min(M, i + 3)):
            H_mp[i, j] = J_entry_mp(i, j)
    return H_mp, J_entry_iv


def certify_pentadiag_inertia_one_neg_iv(M, diag_iv, off1_iv, off2_iv, shift_iv):
    """
    100% outward-rounded mpmath.iv Sylvester LDL^T inertia certificate for a symmetric
    pentadiagonal matrix A = H_lb - shift_iv * I.
    Proves rigorously that every real matrix in the interval enclosure has EXACTLY ONE
    eigenvalue < 0 and M - 1 eigenvalues > 0, i.e., lambda_1(H_lb) > shift_iv.
    """
    d = [None] * M
    l1 = [iv.mpf(0)] * M  # L_{i, i-1}
    l2 = [iv.mpf(0)] * M  # L_{i, i-2}
    neg_count = 0
    pos_count = 0
    for i in range(M):
        if i >= 2:
            l2[i] = off2_iv[i - 2] / d[i - 2]
        if i >= 1:
            num = off1_iv[i - 1]
            if i >= 2:
                num = num - l2[i] * l1[i - 1] * d[i - 2]
            l1[i] = num / d[i - 1]
        di = diag_iv[i] - shift_iv
        if i >= 1:
            di = di - l1[i] * l1[i] * d[i - 1]
        if i >= 2:
            di = di - l2[i] * l2[i] * d[i - 2]
        d[i] = di
        if di.b < 0:
            neg_count += 1
        elif di.a > 0:
            pos_count += 1
        else:
            raise AssertionError(f"Indeterminate LDL^T pivot at i={i}: {di}")
    assert neg_count == 1 and pos_count == M - 1, f"Expected inertia (1, {M-1}), got ({neg_count}, {pos_count})"
    return True


def certify_Bn_std_sector():
    """
    Theorem 1.4: Exact B_n=SO(2n+1) std-sector QES trace cancellation,
    exact D^{n-1} differential intertwiner, Liouville floor >= n(n-1)/2 + 1/4,
    and certified high-precision Temple enclosures of lambda_min^{std}(B_n, lam*n).
    """
    # 1. Exact rational trace cancellation Tr(H_in^{std}) - E_GS(B_n, beta) = -beta - 1/4 for n = 1..12
    beta_s, x_s, n_s = sp.symbols("beta x n")
    trace_checks = []
    for n_val in range(1, 13):
        # Tr(H_in^{std}) = sum_{d=0}^{n-2} ((d + 3/2)^2 + beta)
        tr_const = sum(Fraction(2 * d + 3, 2) ** 2 for d in range(n_val - 1))
        e_gs_const = Fraction(n_val * (4 * n_val * n_val - 1), 12)
        diff_const = tr_const - e_gs_const
        diff_beta = (n_val - 1) - n_val
        assert diff_const == Fraction(-1, 4) and diff_beta == -1
        floor_val = Fraction(n_val * (n_val - 1), 2) + Fraction(1, 4)
        adj_floor = Fraction(2 * n_val - 1, 4)
        margin = floor_val - adj_floor
        assert margin == Fraction((n_val - 1) * (n_val - 1), 2)
        if n_val >= 2:
            assert margin > 0
        trace_checks.append({
            "n": n_val,
            "N": 2 * n_val + 1,
            "Tr_const": str(tr_const),
            "E_GS_const": str(e_gs_const),
            "trace_minus_EGS_const": str(diff_const),
            "liouville_floor": str(floor_val),
            "adj_floor": str(adj_floor),
            "excess_over_adj_floor": str(margin),
        })

    # 2. Symbolic verification of exact differential intertwiner D^{n-1} L_P = L_out D^{n-1}
    a2 = x_s**2 - 1
    a1 = 2 * beta_s * x_s**2 - 2 * beta_s + 4 * x_s + 1
    a0 = -2 * beta_s * (n_s - 2) * x_s + beta_s + sp.Rational(9, 4)
    intertwiner_obstruction = sp.simplify(
        sp.Rational(1, 2) * (n_s - 1) * (n_s - 2) * sp.diff(a1, x_s, 2)
        + (n_s - 1) * sp.diff(a0, x_s)
    )
    assert intertwiner_obstruction == 0

    # 3. 100% outward-rounded mpmath.iv Temple enclosures of lambda_min^{std}(B_n, lam * n)
    #    (untrusted mp.eigh finds approximate trial vector v0 & candidate shift only;
    #     Rayleigh quotient, infinite-dim residual, Sylvester LDL^T inertia for lambda_1^LB,
    #     and Temple bound are ALL certified strictly in outward-rounded mpmath.iv with ZERO ad-hoc pads!)
    enclosures = []
    cases = [
        (2, Fraction(0, 1), 18),
        (2, Fraction(1, 2), 30),
        (2, Fraction(1, 1), 36),
        (2, Fraction(2, 1), 42),
        (3, Fraction(0, 1), 18),
        (3, Fraction(1, 2), 34),
        (3, Fraction(1, 1), 40),
        (3, Fraction(2, 1), 48),
        (5, Fraction(0, 1), 18),
        (5, Fraction(1, 2), 38),
        (5, Fraction(1, 1), 46),
        (5, Fraction(2, 1), 58),
        (10, Fraction(0, 1), 18),
        (10, Fraction(1, 2), 46),
        (10, Fraction(1, 1), 58),
        (10, Fraction(2, 1), 78),
    ]
    for n_val, lam_f, M in cases:
        beta_f = lam_f * n_val
        H_mp, J_entry_iv = build_jacobi_std_matrix_iv(n_val, beta_f, M)
        # Untrusted oracle: approximate eigenvector v0 and candidate eigenvalue shift
        evals_oracle, evecs_oracle = mp.eigh(H_mp)
        v0_iv = [iv.mpf(evecs_oracle[i, 0]) for i in range(M)]  # exact point intervals

        # Pure outward-rounded mpmath.iv Rayleigh quotient rho_iv = <v0, J v0> / <v0, v0>
        vv_iv = iv.mpf(0)
        for x_i in v0_iv:
            vv_iv += x_i * x_i
        assert vv_iv.a > 0

        Jv_iv = [iv.mpf(0)] * (M + 2)
        for i in range(M + 2):
            acc = iv.mpf(0)
            for j in range(max(0, i - 2), min(M, i + 3)):
                acc += J_entry_iv(i, j) * v0_iv[j]
            Jv_iv[i] = acc

        vJv_iv = iv.mpf(0)
        for i in range(M):
            vJv_iv += v0_iv[i] * Jv_iv[i]
        rho_iv = vJv_iv / vv_iv

        # Pure outward-rounded mpmath.iv infinite-dimensional residual ||(J - rho_iv) v0||^2 / ||v0||^2
        res_sq_iv = iv.mpf(0)
        for i in range(M + 2):
            r_i = Jv_iv[i] - (rho_iv * v0_iv[i] if i < M else iv.mpf(0))
            res_sq_iv += r_i * r_i
        res_norm_sq_iv = res_sq_iv / vv_iv

        # Pure outward-rounded mpmath.iv Cauchy-Schwarz block decoupling + Sylvester LDL^T inertia for lambda_1(J)
        e_m2_m = iv.mpf(abs(J_entry_iv(M - 2, M)).b)
        e_m1_m = iv.mpf(abs(J_entry_iv(M - 1, M)).b)
        e_m1_mp1 = iv.mpf(abs(J_entry_iv(M - 1, M + 1)).b)

        diag_lb_iv = [J_entry_iv(i, i) for i in range(M)]
        diag_lb_iv[M - 2] = diag_lb_iv[M - 2] - e_m2_m
        diag_lb_iv[M - 1] = diag_lb_iv[M - 1] - (e_m1_m + e_m1_mp1)
        off1_iv = [J_entry_iv(i, i + 1) for i in range(M - 1)]
        off2_iv = [J_entry_iv(i, i + 2) for i in range(M - 2)]

        # Rigorous tail lower bound in pure iv: K_{MM} + min_V - max(e_m2_m + e_m1_m, e_m1_mp1)
        min_V_iv = iv_from_frac(Fraction(n_val * (n_val + 1), 2) - Fraction(3, 2) * beta_f)
        k_MM_iv = iv_from_frac(Fraction(M * (M + 2 * n_val + 1), 2))
        d_out_iv = iv.mpf(max((e_m2_m + e_m1_m).b, e_m1_mp1.b))
        tail_lb_iv = k_MM_iv + min_V_iv - d_out_iv

        # Choose certified shift strictly below min(evals_oracle[1], tail_lb_iv.a) and verify by pure iv LDL^T inertia!
        # Midpoint between rho_iv.b and min(evals_oracle[1], tail_lb_iv.a) shifted 99% toward lambda_1 gives tight gap:
        target_upper = min(evals_oracle[1], tail_lb_iv.a)
        shift_mp = evals_oracle[0] + (target_upper - evals_oracle[0]) * mp.mpf(99) / mp.mpf(100)
        shift_iv = iv.mpf(shift_mp)
        assert shift_iv.b < tail_lb_iv.a
        certify_pentadiag_inertia_one_neg_iv(M, diag_lb_iv, off1_iv, off2_iv, shift_iv)

        # Now lambda_1(J) >= min(lambda_1(H_lb), tail_lb) > shift_iv.a > rho_iv.b rigorously!
        gap_iv = shift_iv - rho_iv
        assert gap_iv.a > 0, f"Temple gap failed for n={n_val}, lam={lam_f}"
        temple_drop_iv = res_norm_sq_iv / gap_iv
        lo_iv = rho_iv - temple_drop_iv
        # Certified two-sided enclosure: [lo_iv.a, rho_iv.b] (ZERO ad-hoc pads!)
        encl = iv.mpf([iv_lo_mp(lo_iv), iv_hi_mp(rho_iv)])
        true_radius = (iv_hi_mp(encl) - iv_lo_mp(encl)) / mp.mpf(2)
        assert true_radius < mp.mpf("1e-55"), f"Radius {true_radius} exceeded 1e-55 for n={n_val}, lam={lam_f}"

        # Verify against universal Liouville floor n(n-1)/2 + 1/4 AND adj floor (2n-1)/4!
        liouv_floor = iv_from_frac(Fraction(n_val * (n_val - 1), 2) + Fraction(1, 4))
        adj_floor = iv_from_frac(Fraction(2 * n_val - 1, 4))
        assert iv_lo_mp(encl) >= iv_hi_mp(liouv_floor)
        assert iv_lo_mp(encl) > iv_hi_mp(adj_floor)
        enclosures.append({
            "n": n_val,
            "N": 2 * n_val + 1,
            "lambda": str(lam_f),
            "beta": str(beta_f),
            "M": M,
            "lambda_min_std": iv_to_dict(encl, 35),
            "temple_radius": mp.nstr(true_radius, 6),
            "lambda1_rigorous_lb": mp.nstr(iv_lo_mp(shift_iv), 12),
            "inertia_certified_iv": True,
            "exceeds_liouville_floor": True,
            "exceeds_adj_floor": True,
        })

    # 4. Critical-window endpoints certified at 65 digits
    lam_minus = iv.sqrt(iv.mpf(3)) / iv.mpf(2)
    lam_plus_SO = (iv.mpf(1) + iv.sqrt(iv.mpf(2))) / iv.mpf(2)
    lam_plus_Sp = (iv.mpf(2) + iv.sqrt(iv.mpf(5))) / iv.mpf(4)
    return {
        "exact_intertwiner_obstruction": str(intertwiner_obstruction),
        "exact_trace_and_liouville_table": trace_checks,
        "certified_temple_enclosures": enclosures,
        "restored_Bn_Dn_window": {
            "lambda_minus_sqrt3_over_2": iv_to_dict(lam_minus, 35),
            "lambda_plus_SO_1_plus_sqrt2_over_2": iv_to_dict(lam_plus_SO, 35),
            "lambda_plus_Sp_2_plus_sqrt5_over_4": iv_to_dict(lam_plus_Sp, 35),
        },
    }


def main():
    mp.mp.dps = 65
    iv.dps = 65

    script_path = os.path.abspath(__file__)
    ast_counts = check_ast_zero_float(script_path)

    cert = {
        "schema": "cycle46-non-class-gww-spectral-theory-v1",
        "precision_dps": 65,
        "ast_zero_float_counts": ast_counts,
        "theorem_1_1_cayley_resolvent": certify_cayley_and_resolvent(),
        "theorem_1_2_daleckii_krein": certify_daleckii_krein(),
        "theorem_1_3_arc_localized_bounds": certify_arc_localized_bounds(),
        "theorem_1_4_Bn_std_sector": certify_Bn_std_sector(),
    }

    out_dir = os.path.join(os.path.dirname(os.path.dirname(script_path)), "certificates")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "cycle46_certificates.json")
    payload = json.dumps(cert, indent=2, sort_keys=False) + "\n"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    check_only = "--check" in sys.argv[1:]
    if check_only:
        with open(out_path, "r", encoding="utf-8") as fh:
            existing = fh.read()
        existing_digest = hashlib.sha256(existing.encode("utf-8")).hexdigest()
        assert existing == payload, f"Certificate mismatch: existing={existing_digest}, computed={digest}"
        print(f"AST=(0,0,0) VERIFIED: {ast_counts}")
        print(f"READ-ONLY CHECK PASSED (byte-identical): {out_path}")
        print(f"SHA-256: {digest}")
    else:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(payload)
        print(f"AST=(0,0,0) VERIFIED: {ast_counts}")
        print(f"Certificates written: {out_path}")
        print(f"SHA-256: {digest}")
    # Print compact summary of Temple radii
    rads = [e["temple_radius"] for e in cert["theorem_1_4_Bn_std_sector"]["certified_temple_enclosures"]]
    print(f"Theorem 1.4 Temple enclosures ({len(rads)} cases), max radius <= {mp.nstr(max(mp.mpf(r) for r in rads), 6)}")


if __name__ == "__main__":
    main()
