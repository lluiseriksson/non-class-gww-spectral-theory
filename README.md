# Exact Non-Class Spectral Theory of Single-Plaquette Gross--Witten--Wadia Diffusions Across $\mathrm{U}(N)$, $\mathrm{SU}(N)$, $\mathrm{SO}(N)$, and $\mathrm{Sp}(n)$

**Author:** Lluis Eriksson (Independent Researcher, Östersund, Sweden — `editor@airr.science`)  
**Licenses:** Code & Lean 4 formalization under MIT (`LICENSE`); manuscript under CC-BY-4.0.

## Summary of Main Results

This repository contains the manuscript (self-contained modulo the standard compact-support log-gas empirical weak convergence $\nu_N \to \rho_\lambda$) and three-layer verification suite (zero-float 65-digit outward-rounded `mpmath.iv` interval certificates with Sylvester $LDL^T$ inertia, Lean 4.36.0 formalization of the 20 underlying integer/natural algebraic identities and inequalities, and 53 `pytest -W error` matrix/spectral tests) establishing the non-class spectral theory of the reversible single-plaquette Gross–Witten–Wadia (GWW) Langevin diffusion $-\mathcal{L}_{G,\beta}$ across $\mathrm{U}(N), \mathrm{SU}(N), \mathrm{SO}(2n), \mathrm{SO}(2n+1)$, and $\mathrm{Sp}(n)$:

1. **Proposition 2.1 & Theorem 1.1 (Exact Finite-$N$ Class-Gap $\mathrm{U}(N)\leftrightarrow\mathrm{SO}(N+1)$ Identity, Cayley & Resolvent Identities, and Sharp $\mathrm{Sp}(n)$ Crossing):** Exact zero-WKB class-gap proof across both phases ($\lambda<1$ and $\lambda>1$) via tridiagonal inner blocks $T_{\mathrm{in}}^G$ + $D^n$-intertwined Liouville potentials $U_{\mathrm{out}}^G$ (including the exact finite-$N$ identity $\lambda_1^{\mathrm{class}}(\mathrm{U}(N);2\beta)\equiv 2\lambda_1^{\mathrm{class}}(\mathrm{SO}(N+1);\beta)$); exact finite-$N$ Cayley/Resolvent Dirichlet energy identities exhibiting negative-dimension duality $\mathrm{SO}(N)\leftrightarrow\mathrm{Sp}(n)$ ($N\mapsto -N$) and continuous finite-$N$ interpolation across $\lambda=1$, proving universal non-class ceilings $\max(1,\lambda)$ ($\mathrm{U}/\mathrm{SU}$) and $\frac{1}{2}\max(1,\lambda)$ ($\mathrm{SO}/\mathrm{Sp}$), and unconditional weak-coupling non-class dominance on $\mathrm{Sp}(n)$ for every $\lambda > \frac{4}{3}$ (sharpening the linear-trace threshold $\lambda_\times^{\mathrm{Sp}} \approx 1.42743$).
2. **Theorem 1.2 (Complete Spectrum of the Nonlocal GWW Daleckii–Krein Adjoint Operator $\mathcal{K}_\lambda$):** Exact closed-form solution across strong ($\lambda<1$, Blaschke eigenfunctions, $\mu_k=1+(k-1)\sqrt{1-\lambda^2}$), critical ($\lambda=1$, simple embedded threshold eigenvalue $\mu=1$ with normalized odd eigenfunction $\tan\frac{\theta}{2}$ plus multiplicity-$2$ pure AC spectrum $[1,\infty)$ on its orthogonal complement, retaining positive mass gap $1$), and weak ($\lambda>1$, simple discrete $\mu_k=\lambda+(k-1)\sqrt{\lambda(\lambda-1)}$ with exact Cayley–Chebyshev polynomials $G_k(y)=U_k+2a U_{k-2}+a^2 U_{k-4}$), proving planar matrix-functional Casimir-ordering inversion on $\mathrm{Sp}(n)$ ($\mathbf{adj}$ below $\Lambda^2_0$).
3. **Theorem 1.3 (Unconditional Arc-Localized Linear-in-$\lambda$ Lower Bounds):** Proves $\lambda_1^{\mathrm{non\text{-}class}}=\Theta(\lambda N)$ unconditionally for every $\lambda\ge 2$ across $\mathrm{U}(N), \mathrm{SO}(2n), \mathrm{SO}(2n+1), \mathrm{Sp}(n)$ ($\frac{\lambda^2}{8(\lambda-1)}\le \cdot \le \lambda$ and $\frac{\lambda^2}{16(\lambda-1)}\le \cdot \le \frac{\lambda}{2}$), plus the exact Schur-positivity covering transfer $Z_{\mathrm{SU}(N)}(\beta)\ge Z_{\mathrm{U}(N)}(\beta)$.
4. **Theorem 1.4 (Exact $B_n=\mathrm{SO}(2n+1)$ $\mathbf{std}$-Sector QES Solution, $D^{n-1}$ Jacobi Dual, and $\Theta(N^2)$ Super-Gap):** Exact free-fermion decoupling, $(n-1)$-dim QES trace cancellation $\operatorname{Tr}(H_{\mathrm{in}}^{\mathbf{std}})-E_{\mathrm{GS}}=-\beta-\frac{1}{4}$, exact $D^{n-1}$ Jacobi dual $\mathcal{J}_{n,\beta}^{\mathbf{std}}$, non-asymptotic Liouville lower bound $\ge \frac{n(n-1)}{2}+\frac{1}{4}>\frac{N-2}{4}$ for all $n\ge 2, \beta\ge 0$, and exact $\Theta(n^2)$ asymptotic law $\frac{1+\lambda^2}{2}$ vs. $\lambda$, doubling the $\mathrm{SO}(2n+1)$ non-class floor and restoring the universal $B_n/D_n$ critical window $(\frac{\sqrt{3}}{2}, \frac{1+\sqrt{2}}{2})$.

## Verification Reproduction

```bash
# 1. Zero-float 65-digit outward-rounded interval certificate (AST=(0,0,0), Sylvester LDL^T inertia, Temple half-widths <= 2.42e-62)
#    Use `--check` for read-only byte-identical verification without modifying certificates/cycle46_certificates.json:
python scripts/verify_zero_float.py --check
#    Or regenerate certificates/cycle46_certificates.json in place:
python scripts/verify_zero_float.py

# 2. Lean 4.36.0 formalization (20 pure-Init algebraic/inequality helper theorems, 0 sorry, standard core axioms only, -DwarningAsError=true)
cd lean && lake build && lake env lean AuditAxioms.lean && cd ..

# 3. Matrix and spectral unit tests (53 tests, pytest -W error)
pytest -W error -v tests/test_cycle46.py
```
