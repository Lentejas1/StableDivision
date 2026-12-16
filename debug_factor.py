import numpy as np
import sys

np.set_printoptions(precision=16, suppress=False, linewidth=200)

from tensor import SymmetricTensor
from polynomial import Polynomial
from factorization import FactorizedPolynomial

# ------------------------------------------------------------
# Monkey-patch _try_factor to add instrumentation
# ------------------------------------------------------------
_orig_try_factor = FactorizedPolynomial._try_factor

def _instrumented_try_factor(self, poly):
    ndim = poly.dimension
    deg = poly.degree
    print(f"\n{'='*80}")
    print(f"  _try_factor called on poly degree={deg}, dim={ndim}")
    
    if deg < 2:
        print("  deg<2, returning None")
        return None

    n, loss = Polynomial._find_best_normal(
        poly, n_runs=self.n_runs, **self.sgd_kw)

    print(f"\n  >>> Normal from optimizer (BEFORE sparsification):")
    print(f"      n = {n}")
    print(f"      loss = {loss}")

    abs_n = np.abs(n)
    factor_threshold = self.factor_threshold
    non_zero = abs_n > factor_threshold * max(abs_n.max(), 1e-12)
    
    if not np.any(non_zero):
        print("  no non-zero entries, returning None")
        return None

    sparsified = np.where(non_zero, n, 0.0)
    n_norm = np.linalg.norm(sparsified)
    if n_norm > 0:
        sparsified /= n_norm

    print(f"  >>> Normal AFTER sparsification: {sparsified}")

    poly_h = poly.homogenize()
    Q, R = Polynomial._linear_division(poly_h, sparsified)

    r_norm = np.linalg.norm(R.coeffs)
    poly_norm = np.linalg.norm(poly.coeffs)
    
    print(f"\n  >>> _linear_division result:")
    print(f"      Q coeffs:\n{Q.coeffs}")
    print(f"      Q degree={Q.degree}, shape={Q.coeffs.shape}")
    print(f"      R coeffs:\n{R.coeffs}")
    print(f"      |R| = {r_norm}")
    print(f"      |poly| = {poly_norm}")
    if poly_norm > 0:
        print(f"      r_norm / poly_norm = {r_norm / poly_norm}")
    
    # If first division, compare Q with expected degree-2 product
    if deg == 3:
        print(f"\n  >>> Expected Q = (3*x1 - x2 - 2*x0) * (2*x1 - 5*x2 + 4*x0):")
        f2 = Polynomial('3*x_1 - x_2 - 2*x_0')
        f3 = Polynomial('2*x_1 - 5*x_2 + 4*x_0')
        from polynomial import _sparse_mul, _sparse_to_dense
        s2 = {idx: c for idx, c in np.ndenumerate(f2.coeffs) if c != 0}
        s3 = {idx: c for idx, c in np.ndenumerate(f3.coeffs) if c != 0}
        prod = _sparse_mul(s2, s3)
        expected_Q = Polynomial.from_coeffs(_sparse_to_dense(prod))
        print(f"      Expected Q coeffs:\n{expected_Q.coeffs}")
        diff = np.max(np.abs(Q.coeffs - expected_Q.coeffs))
        print(f"      max|diff| = {diff}")

    if r_norm < self.remainder_threshold:
        print(f"  >>> Accepting: r_norm < threshold")
        return Q, Polynomial('0'), sparsified

    if poly_norm > 0 and r_norm / poly_norm < self.accept_ratio:
        print(f"  >>> Accepting: ratio < accept_ratio")
        return Q, R, sparsified

    print(f"  >>> REJECTING: remainder too large")
    return None

FactorizedPolynomial._try_factor = _instrumented_try_factor

# ------------------------------------------------------------
# Also instrument _linear_division for the second call
# ------------------------------------------------------------
_orig_linear_division = Polynomial._linear_division

_call_count = [0]

def _instrumented_linear_division(poly, normal):
    _call_count[0] += 1
    call_n = _call_count[0]
    
    print(f"\n  --- _linear_division call #{call_n} ---")
    print(f"  input poly degree={poly.degree}, shape={poly.coeffs.shape}")
    print(f"  normal = {normal}")
    
    Q, R = _orig_linear_division(poly, normal)
    
    print(f"  quotient Q coeffs:\n{Q.coeffs}")
    print(f"  Q degree={Q.degree}, shape={Q.coeffs.shape}")
    
    if Q.degree == 1:
        expected_f3 = Polynomial('2*x_1 - 5*x_2 + 4*x_0')
        print(f"  Expected final factor coeffs:\n{expected_f3.coeffs}")
        try:
            diff = np.max(np.abs(Q.coeffs - expected_f3.coeffs))
            print(f"  max|diff| from expected = {diff}")
        except:
            print("  (shape mismatch for comparison)")
    
    print(f"  remainder R coeffs (nonzero):", {idx: c for idx, c in np.ndenumerate(R.coeffs) if abs(c) > 1e-12})
    print(f"  |R| = {np.linalg.norm(R.coeffs)}")
    
    return Q, R

Polynomial._linear_division = staticmethod(_instrumented_linear_division)

if __name__ == '__main__':
    # ------------------------------------------------------------
    # Main debug
    # ------------------------------------------------------------
    print("="*80)
    print("  DEBUG: FACTORIZATION OF Tfact")
    print("="*80)

    t = SymmetricTensor.from_mat("mostres_pol2vars.mat", "Tfact")
    poly = t.to_polynomial()

    print(f"\n  Tfact polynomial: {poly.to_expression()}")
    print(f"  degree = {poly.degree}, dimension = {poly.dimension}")

    print(f"\n{'='*80}")
    print(f"  RUNNING FACTORIZATION...")
    print(f"{'='*80}")

    fp = FactorizedPolynomial(
        poly, n_runs=15,
        factor_threshold=0.01,
        remainder_threshold=1e-3,
        optimizer='adam', n_iter=200, lr=0.05, grid=True
    )

    print(f"\n{'='*80}")
    print(f"  FACTORIZATION COMPLETE")
    print(f"  Found {len(fp.normal_vectors)} normal vectors")
    for i, nv in enumerate(fp.normal_vectors):
        print(f"    Factor {i}: n = {nv}")

    print(f"\n  Final factors list:")
    for i, f in enumerate(fp.factors):
        print(f"    Factor {i}: degree={f.degree}, expr={f.to_expression()}")
        print(f"      coeffs=\n{f.coeffs}")

    print(f"\n  _log entries:")
    for i, (a, b, n, depth) in enumerate(fp._log):
        print(f"    Log[{i}]: depth={depth}, n={n}")
        print(f"      Q degree={a.degree}, |R|={np.linalg.norm(b.coeffs)}")
        print(f"      Q coeffs=\n{a.coeffs}")
