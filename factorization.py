r"""
Recursive polynomial factorisation via hyperplane optimisation.

The algorithm incrementally finds linear factors :math:`n \cdot x = 0` of a
homogeneous polynomial :math:`p(x)` by minimising

.. math::

    \mathcal{L}(n) = \mathbb{E}_{x \perp n}\big[|p(x)|^2\big]

using :class:`Polynomial.find_minimizing_hyperplane`.  Once a normal
:math:`n` is found, :meth:`Polynomial._linear_division` computes the
quotient and remainder in the factorisation

.. math::

    p(x) = (n \cdot x) \, q(x) + r(x).

The quotient and remainder are recursively processed, producing a
binary decomposition tree whose leaves are irreducible (or low-norm
remainder) polynomials.
"""

import numpy as np
from polynomial import Polynomial
from tensor import SymmetricTensor


class _DecompNode:
    """Internal node of the binary division tree built during decomposition.

    Attributes
    ----------
    a : Polynomial
        Quotient produced by the division ``p = (n.x) a + b``.
    b : Polynomial
        Remainder produced by the division.
    n : ndarray
        Normal vector of the extracted linear form.
    q_child : _DecompNode or None
        Node holding the further decomposition of the quotient ``a``.
    r_child : _DecompNode or None
        Node holding the further decomposition of the remainder ``b``.
    """

    __slots__ = ("a", "b", "n", "depth", "q_child", "r_child")

    def __init__(self, a, b, n, depth):
        self.a = a
        self.b = b
        self.n = n
        self.depth = depth
        self.q_child = None
        self.r_child = None


class FactorizedPolynomial:
    """A polynomial factored into irreducibles via hyperplane division.

    Attributes
    ----------
    original : Polynomial
        Input polynomial.
    factors : list[Polynomial]
        Accumulated irreducible factors.
    normal_vectors : list[ndarray]
        Normals of each extracted linear factor.
    product : Polynomial
        Product of all factors extracted so far.
    """

    def __init__(self, poly: Polynomial,
                 n_runs=5,
                 factor_threshold=0.01,
                 remainder_threshold=1e-10,
                 accept_ratio=0.005,
                 **sgd_kw):
        """Factorise *poly* by repeatedly extracting linear factors.

        Parameters
        ----------
        poly : Polynomial
            The polynomial to factor.
        n_runs : int
            Number of random restarts in :meth:`Polynomial._find_best_normal`.
        factor_threshold : float
            Relative threshold for zeroing out small normal components.
        remainder_threshold : float
            Absolute remainder norm below which the remainder is considered zero.
        accept_ratio : float
            Maximum ratio ``|r| / |p|`` for an inexact division to be accepted.
        sgd_kw
            Extra keyword arguments forwarded to
            :meth:`Polynomial.find_minimizing_hyperplane`.
        """
        self.n_runs = n_runs
        self.factor_threshold = factor_threshold
        self.remainder_threshold = remainder_threshold
        self.accept_ratio = accept_ratio
        self.sgd_kw = sgd_kw

        self.original = poly
        self.factors: list[Polynomial] = []
        self.normal_vectors: list[np.ndarray] = []
        self.product: Polynomial = Polynomial('1')
        self._log: list = []
        self._n_decompose_steps = 0
        self._n_gcd_factors = 0
        self._root: _DecompNode | None = None

        self._decompose(poly)

    def _decompose(self, poly: Polynomial):
        """Recursive depth-first decomposition.

        The working list holds ``(polynomial, depth, parent, is_quotient)``
        tuples.  Each polynomial is passed to :meth:`_try_factor`.  If a
        linear factor is found, the quotient and remainder are pushed back
        onto the stack for further decomposition, and a :class:`_DecompNode`
        is attached to the parent so the full binary division tree is
        preserved.
        """
        work: list = [(poly, 0, None, None)]
        while work:
            p, depth, parent, is_q = work.pop()
            res = self._try_factor(p)
            if res is None:
                if p.degree > 0 and any(c != 0 for c in p.coeffs.flat):
                    self.factors.append(p)
                    self.product = self._multiply_all()
            else:
                a, b, n = res
                node = _DecompNode(a, b, n, depth)
                if parent is None:
                    self._root = node
                elif is_q:
                    parent.q_child = node
                else:
                    parent.r_child = node
                self._log.append((a, b, n, depth))
                self.normal_vectors.append(n)
                self._n_decompose_steps += 1
                work.append((b, depth + 1, node, False))
                work.append((a, depth + 1, node, True))

    def _try_factor(self, poly: Polynomial):
        """Attempt to extract a single linear factor from *poly*.

        The pipeline:

        1. Bail out if :math:`\\deg < 2` (no linear factor possible).
        2. Run :meth:`Polynomial._find_best_normal` to get a candidate normal.
        3. Sparsify :math:`n` by zeroing entries below ``factor_threshold``.
        4. Homogenise *poly* and perform :meth:`Polynomial._linear_division`.
        5. Accept the division if the remainder norm is below
           ``remainder_threshold`` or the relative ratio ``|r|/|p|`` is
           below ``accept_ratio``.

        Returns
        -------
        tuple or None
            ``(quotient, remainder, sparsified_normal)`` if a factor is found.
        """
        ndim = poly.dimension
        deg = poly.degree
        if deg < 1:
            return None
        if deg == 1:
            c = poly.coeffs
            n = np.array([float(c[tuple(1 if j == i else 0 for j in range(ndim))].real)
                          for i in range(ndim)])
            if np.linalg.norm(n) > 0:
                return Polynomial('1'), Polynomial('0'), n
            return None

        n, loss = Polynomial._find_best_normal(
            poly, n_runs=self.n_runs, **self.sgd_kw)

        abs_n = np.abs(n)
        non_zero = abs_n > self.factor_threshold * max(abs_n.max(), 1e-12)
        if not np.any(non_zero):
            return None

        sparsified = np.where(non_zero, n, 0.0)
        n_norm = np.linalg.norm(sparsified)
        if n_norm > 0:
            sparsified /= n_norm

        poly_h = poly.homogenize()
        Q, R = Polynomial._linear_division(poly_h, sparsified)

        r_norm = np.linalg.norm(R.coeffs)
        if r_norm < self.remainder_threshold:
            return Q, Polynomial('0'), sparsified

        poly_norm = np.linalg.norm(poly.coeffs)
        if poly_norm > 0 and r_norm / poly_norm < self.accept_ratio:
            return Q, R, sparsified

        return None

    @staticmethod
    def _embed(coeffs, target_dim, target_size):
        """Embed a coefficient array into a larger dimension by padding trailing axes."""
        arr = np.zeros([target_size] * target_dim, dtype=np.complex128)
        for idx, v in np.ndenumerate(coeffs):
            if v == 0:
                continue
            arr[tuple(list(idx) + [0] * (target_dim - len(idx)))] = v
        return arr

    def _multiply_all(self):
        """Multiply all current :attr:`factors` together via convolution in the coefficient algebra."""
        poly = Polynomial('1')
        for f in self.factors:
            dim = max(poly.dimension, f.dimension)
            out_deg = poly.degree + f.degree
            out_size = out_deg + 1
            p_ext = self._embed(poly.coeffs, dim, out_size)
            f_ext = self._embed(f.coeffs, dim, out_size)
            prod = np.zeros([out_size] * dim, dtype=np.complex128)
            for i1, c1 in np.ndenumerate(p_ext):
                if c1 == 0:
                    continue
                for i2, c2 in np.ndenumerate(f_ext):
                    if c2 == 0:
                        continue
                    idx = tuple(i1[k] + i2[k] for k in range(dim))
                    if sum(idx) > out_deg:
                        continue
                    prod[idx] += c1 * c2
            poly = Polynomial.from_coeffs(prod)
        return poly

    @staticmethod
    def _poly_from_normal(n):
        n = np.asarray(n, dtype=float)
        coeffs = np.zeros([2] * len(n), dtype=np.complex128)
        for i, v in enumerate(n):
            idx = tuple(1 if j == i else 0 for j in range(len(n)))
            coeffs[idx] = complex(v)
        return Polynomial.from_coeffs(coeffs)

    def _mul(self, a, b):
        dim = max(a.dimension, b.dimension)
        out_deg = a.degree + b.degree
        out_size = out_deg + 1
        a_ext = self._embed(a.coeffs, dim, out_size)
        b_ext = self._embed(b.coeffs, dim, out_size)
        prod = np.zeros([out_size] * dim, dtype=np.complex128)
        for i1, c1 in np.ndenumerate(a_ext):
            if c1 == 0:
                continue
            for i2, c2 in np.ndenumerate(b_ext):
                if c2 == 0:
                    continue
                idx = tuple(i1[k] + i2[k] for k in range(dim))
                if sum(idx) > out_deg:
                    continue
                prod[idx] += c1 * c2
        return Polynomial.from_coeffs(prod)

    def reconstruct(self) -> Polynomial:
        """Reconstruct the original polynomial from the extracted linear factors
        and irreducible quotient.

        Returns
        -------
        Polynomial
            The product :math:`(\\prod_i (n_i \\cdot x)) \\cdot (\\prod_j f_j)`.
        """
        poly = Polynomial('1')
        for n in self.normal_vectors:
            poly = self._mul(poly, self._poly_from_normal(n))
        for f in self.factors:
            poly = self._mul(poly, f)
        return poly

    def reconstruct_tensor(self):
        """Convert the reconstructed product polynomial to a symmetric tensor.

        Returns
        -------
        SymmetricTensor
            Symmetric tensor obtained via :meth:`Polynomial.to_tensor`
            on the reconstructed polynomial.
        """
        return self.reconstruct().to_tensor()

    def factor_tensors(self):
        """Return the symmetric tensor of each irreducible factor individually.

        Each factor in :attr:`factors` is a :class:`Polynomial` of some degree
        :math:`d_i`.  Its symmetric tensor has order :math:`d_i`, *not* the
        order of the original polynomial.  Linear factors (order 1) return as
        the corresponding normal vector.

        Returns
        -------
        list[SymmetricTensor]
            Tensors :math:`T_i` where :math:`T_i` is the symmetric tensor of
            factor :math:`f_i`.
        """
        return [f.to_tensor() for f in self.factors]

    def decomposition_summands(self):
        """Return the additive expansion of the division tree.

        Each element is ``(linears, tail)`` where ``linears`` is the list of
        normal vectors of the linear forms making up the term and ``tail`` is
        the irreducible leaf (or the constant polynomial ``1``).  Expanding

        .. math::

            \\sum_j \\Big(\\prod_i \\mathbf n_{ji} \\cdot \\mathbf x\\Big)
            \\cdot f_j(\\mathbf x)

        over all returned terms reproduces the original polynomial whenever
        every remainder accepted by :meth:`_try_factor` is kept.  In
        particular, a genuinely non-factorisable polynomial whose remainder
        branches decompose further produces several terms, one per surviving
        branch.
        """
        def _is_zero(p):
            return p is None or not np.any(p.coeffs)

        def _walk(node, path):
            a, b = node.a, node.b
            out = []
            if node.q_child is not None:
                out.extend(_walk(node.q_child, path + [node.n]))
            elif not _is_zero(a):
                out.append((path + [node.n], a))
            if node.r_child is not None:
                out.extend(_walk(node.r_child, path))
            elif not _is_zero(b):
                out.append((path, b))
            return out

        if self._root is None:
            return [([], self.original)] if not _is_zero(self.original) else []
        return _walk(self._root, [])

    def expanded_form(self) -> str:
        """Return the expanded product as a string expression."""
        return self.reconstruct().to_expression()

    def __str__(self):
        return self.expanded_form()

    def __repr__(self):
        return f"FactorizedPolynomial('{self.expanded_form()}')"
