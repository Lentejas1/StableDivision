import numpy as np
import matplotlib.pyplot as plt
from tensor import Tensor
from polynomial import Polynomial, Hyperplane
from factorized_polynomial import FactorizedPolynomial


def _sig3(x):
    """Format a number to 3 significant figures."""
    if x == 0:
        return "0"
    return f"{x:.3g}"


def _poly_str_sig3(poly):
    """Polynomial expression with coefficients rounded to 3 sig fig."""
    terms = []
    for idx, c in np.ndenumerate(poly.coeffs):
        if c == 0:
            continue
        c_str = _sig3(c.real) if np.isreal(c) else f"{_sig3(c.real)}+{_sig3(c.imag)}j"
        vars_ = []
        for v, e in enumerate(idx):
            if e == 0:
                continue
            vars_.append(f"x_{v}" if e == 1 else f"x_{v}^{e}")
        var_part = "*".join(vars_)
        if var_part:
            if c_str == "1":
                terms.append(var_part)
            elif c_str == "-1":
                terms.append(f"-{var_part}")
            else:
                terms.append(f"{c_str}*{var_part}")
        else:
            terms.append(c_str)
    if not terms:
        return "0"
    result = terms[0]
    for t in terms[1:]:
        if t.startswith("-"):
            result += " - " + t[1:]
        else:
            result += " + " + t
    return result


def _poly_normal(poly):
    """Extract normal vector from degree-1 homogeneous polynomial in 3 vars."""
    return [float(poly.coeffs[1, 0, 0].real),
            float(poly.coeffs[0, 1, 0].real),
            float(poly.coeffs[0, 0, 1].real)]


def _fmt_poly(poly):
    """Format a polynomial for display: degree-1 → factor str, else 3 sig fig."""
    if poly.degree == 1 and poly.dimension == 3:
        return normal_to_factor_str(_poly_normal(poly))
    return _poly_str_sig3(poly)


def _poly_subtract(p1, p2):
    """Return p1 - p2 as a Polynomial."""
    s1 = {idx: c for idx, c in np.ndenumerate(p1.coeffs) if c != 0}
    s2 = {idx: c for idx, c in np.ndenumerate(p2.coeffs) if c != 0}
    from polynomial import _sparse_sub, _sparse_to_dense
    s = _sparse_sub(s1, s2)
    return Polynomial.from_coeffs(_sparse_to_dense(s))


def _poly_from_normal(n):
    """Create a degree-1 Polynomial from a normal vector n (c0, c1, c2)."""
    n = np.asarray(n, dtype=float)
    nvars = len(n)
    coeffs = np.zeros([2] * nvars, dtype=np.complex128)
    for i, v in enumerate(n):
        idx = tuple(1 if j == i else 0 for j in range(nvars))
        coeffs[idx] = complex(v)
    return Polynomial.from_coeffs(coeffs)


def _multiply_polys(polys):
    """Multiply a list of Polynomials, return the product."""
    def _to_sparse(p):
        return {idx: c for idx, c in np.ndenumerate(p.coeffs) if c != 0}
    def _from_sparse(sp, nvars):
        deg = max(sum(k) for k in sp) if sp else 0
        shape = tuple([deg + 1] * nvars)
        d = np.zeros(shape, dtype=np.complex128)
        for k, v in sp.items():
            d[k] = v
        return Polynomial.from_coeffs(d)
    if not polys:
        return None
    s = _to_sparse(polys[0])
    for p in polys[1:]:
        s2 = _to_sparse(p)
        ns = {}
        for e1, v1 in s.items():
            for e2, v2 in s2.items():
                ec = tuple(e1[i] + e2[i] for i in range(len(e1)))
                ns[ec] = ns.get(ec, 0.0) + v1 * v2
        s = ns
    return _from_sparse(s, polys[0].dimension)



def normal_to_factor_str(n, min_abs=0.1):
    """Normal vector → homogeneous linear polynomial like 'x_1 - 2x_2 - x_0'."""
    a = np.asarray(n, dtype=float)
    abs_vals = np.abs(a)
    mask = abs_vals > min_abs
    scale = np.min(abs_vals[mask]) if np.any(mask) else 1.0
    c0, c1, c2 = np.round(a / scale).astype(int)
    # sign convention: first non-zero among (c1, c2, c0) positive
    if c1 != 0 and c1 < 0:
        c0, c1, c2 = -c0, -c1, -c2
    elif c1 == 0 and c2 != 0 and c2 < 0:
        c0, c1, c2 = -c0, -c1, -c2
    elif c1 == 0 and c2 == 0 and c0 < 0:
        c0, c1, c2 = -c0, -c1, -c2
    parts = []
    if c1 != 0:
        parts.append(f"{'x_1' if c1 == 1 else ('-x_1' if c1 == -1 else str(c1)+'x_1')}")
    if c2 != 0:
        sgn = '+' if c2 > 0 else '-'
        parts.append(f"{sgn}{'' if abs(c2) == 1 else str(abs(c2))}x_2")
    if c0 != 0:
        sgn = '+' if c0 > 0 else '-'
        parts.append(f"{sgn}{'' if abs(c0) == 1 else str(abs(c0))}x_0")
    if not parts:
        return "0"
    result = "".join(parts)
    return result if result.startswith('-') else result.lstrip('+')


def normal_to_affine_str(n, min_abs=0.1):
    """Normal → affine linear polynomial 'x_1 - 2x_2 - 1' (x_0 set to 1)."""
    a = np.asarray(n, dtype=float)
    abs_vals = np.abs(a)
    mask = abs_vals > min_abs
    scale = np.min(abs_vals[mask]) if np.any(mask) else 1.0
    c0, c1, c2 = np.round(a / scale).astype(int)
    if c1 != 0 and c1 < 0:
        c0, c1, c2 = -c0, -c1, -c2
    elif c1 == 0 and c2 != 0 and c2 < 0:
        c0, c1, c2 = -c0, -c1, -c2
    elif c1 == 0 and c2 == 0 and c0 < 0:
        c0, c1, c2 = -c0, -c1, -c2
    parts = []
    if c1 != 0:
        parts.append(f"{'x_1' if c1 == 1 else ('-x_1' if c1 == -1 else str(c1)+'x_1')}")
    if c2 != 0:
        sgn = '+' if c2 > 0 else '-'
        parts.append(f"{sgn}{'' if abs(c2) == 1 else str(abs(c2))}x_2")
    if c0 != 0:
        sgn = '+' if c0 > 0 else '-'
        parts.append(f"{sgn}{abs(c0)}")
    if not parts:
        return "0"
    result = "".join(parts)
    return result if result.startswith('-') else result.lstrip('+')


def _affine_str_sig3(poly):
    """Dehomogenized (x_0=1) polynomial in x_1, x_2 with 3 sig fig."""
    coeffs = poly.coeffs
    max_j, max_k = coeffs.shape[1] - 1, coeffs.shape[2] - 1
    affine = np.zeros((max_j + 1, max_k + 1), dtype=np.complex128)
    for i in range(coeffs.shape[0]):
        for j in range(max_j + 1):
            for k in range(max_k + 1):
                val = coeffs[i, j, k]
                if val != 0:
                    affine[j, k] += val
    terms = []
    for j in range(affine.shape[0]):
        for k in range(affine.shape[1]):
            c = affine[j, k]
            if c == 0:
                continue
            c_str = _sig3(c.real) if np.isreal(c) else f"{_sig3(c.real)}+{_sig3(c.imag)}j"
            vars_ = []
            if j > 0:
                vars_.append("x_1" if j == 1 else f"x_1^{j}")
            if k > 0:
                vars_.append("x_2" if k == 1 else f"x_2^{k}")
            var_part = "*".join(vars_)
            if var_part:
                if c_str == "1":
                    terms.append(var_part)
                elif c_str == "-1":
                    terms.append(f"-{var_part}")
                else:
                    terms.append(f"{c_str}*{var_part}")
            else:
                terms.append(c_str)
    if not terms:
        return "0"
    result = terms[0]
    for t in terms[1:]:
        if t.startswith("-"):
            result += " - " + t[1:]
        else:
            result += " + " + t
    return result


def main():
    np.set_printoptions(precision=4, suppress=True)

    mat_file = "mostres_pol2vars.mat"

    for key in ("Tdesc", "Tfact", "Tind"):
        t = Tensor.from_mat(mat_file, key)
        poly = t.to_polynomial()

        fp = FactorizedPolynomial(
            poly, n_runs=5,
            factor_threshold=0.01,
            remainder_threshold=1e-3,
            optimizer='adam', n_iter=100, lr=0.05, n_samples=30)

        bar = "=" * 55
        print(f"\n{bar}")
        print(f"  {key}  (L2={t.l2_norm:.2f}, {len(fp.normal_vectors)} factors)")
        print(f"{bar}")

        print(f"  Input polynomial: {_poly_str_sig3(poly)}\n")
        print(f"  Decomposition tree:")

        # Recursively print _log entries as a tree
        def _print_log(start, depth):
            i = start
            while i < len(fp._log) and fp._log[i][3] == depth:
                a, b, n, _ = fp._log[i]
                indent = "  " * depth
                rn = np.linalg.norm(b.coeffs)
                fstr = normal_to_factor_str(n)

                print(f"{indent}  Linear factor: {fstr}")
                if a.degree == 1 and a.dimension == 3:
                    print(f"{indent}    Linear factor: {_fmt_poly(a)}")
                    child = i + 1
                else:
                    print(f"{indent}  Quotient: {_fmt_poly(a)}")
                    child = i + 1
                    if child < len(fp._log) and fp._log[child][3] == depth + 1:
                        print(f"{indent}    Su descomposición:")
                        child = _print_log(child, depth + 1)
                    else:
                        print(f"{indent}    (irreducible)")

                print(f"{indent}  Remainder: {_fmt_poly(b)}  (|R| = {rn:.4e})")

                if child < len(fp._log) and fp._log[child][3] == depth + 1:
                    print(f"{indent}    Su descomposición:")
                    child = _print_log(child, depth + 1)
                else:
                    if np.any(b.coeffs != 0):
                        print(f"{indent}    (irreducible)")

                i = child
            return i

        _print_log(0, 0)

        # Recursively collect factor normals and final quotient
        def _collect(start, depth):
            """Return (list_of_float_normals, final_quotient, next_index)."""
            i = start
            norms = []
            fq = None
            while i < len(fp._log) and fp._log[i][3] == depth:
                a, b, n, _ = fp._log[i]
                child = i + 1
                norms.append(n)

                q_has_decomp = (child < len(fp._log)
                                and fp._log[child][3] == depth + 1)

                if a.degree == 1 and a.dimension == 3:
                    n2 = np.array(_poly_normal(a), dtype=float)
                    norms.append(n2)
                    fq = Polynomial('1')
                elif q_has_decomp:
                    inner_n, fq, child = _collect(child, depth + 1)
                    norms.extend(inner_n)
                else:
                    fq = a

                i = child
            return norms, fq, i

        float_normals, final_q, _ = _collect(0, 0)

        if float_normals:
            # Display strings from ROUNDED integer normals
            factor_strs = " * ".join(
                f"({normal_to_affine_str(n)})" for n in float_normals
            )

            # Build product from FLOATING-POINT normals (the actual factors used)
            factor_polys = [_poly_from_normal(n) for n in float_normals]
            if final_q is not None and final_q.degree > 0:
                factor_polys.append(final_q)
            product = _multiply_polys(factor_polys)

            # Remainder = original - product
            remainder = _poly_subtract(poly, product)
            r_norm = np.linalg.norm(remainder.coeffs)
            poly_norm = np.linalg.norm(poly.coeffs)
            show_rem = poly_norm > 0 and r_norm / poly_norm >= 0.005

            # Append final quotient to string if irreducible (degree >= 2)
            if final_q is not None and final_q.degree > 0 and not (
                final_q.degree == 1 and final_q.dimension == 3
            ):
                factor_strs += f" * ({_affine_str_sig3(final_q)})"

            print(f"\n  Factorization (affine, x0=1):")
            if show_rem:
                r_str = _affine_str_sig3(remainder)
                print(f"    {factor_strs} + ({r_str})")
            else:
                print(f"    {factor_strs}")

    # ---- loss curve comparison (one curve per tensor) ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key in zip(axes, ("Tdesc", "Tfact", "Tind")):
        t = Tensor.from_mat(mat_file, key)
        poly = t.to_polynomial()
        _, hist = poly.find_minimizing_hyperplane(
            seed=0, return_history=True, optimizer='adam',
            n_iter=100, lr=0.05, n_samples=30)
        ax.plot(hist, lw=1.5)
        ax.set_title(f'{key}')
        ax.set_xlabel('iteration')
        ax.set_ylabel('loss')
        ax.set_yscale('log')
    plt.tight_layout()
    plt.savefig('loss_curves.png', dpi=150)
    plt.close()

    print()


if __name__ == '__main__':
    main()
