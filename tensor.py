r"""
Tensor and symmetric tensor classes for :math:`(\mathbb{C}^n)^{\otimes d}`.

:class:`Tensor` is a general :math:`d`-order tensor.  :class:`SymmetricTensor`
adds the isomorphism :math:`\operatorname{Sym}^d(\mathbb{C}^n) \cong
\mathbb{C}[x_0,\dots,x_{n-1}]_d` used throughout the package.
:class:`AntisymmetricTensor` is a fully antisymmetric tensor stored
sparsely and supports the exterior product.
"""

import itertools
import numpy as np
from polynomial import Polynomial


class Tensor:
    r"""A general :math:`d`-order tensor in :math:`(\mathbb{C}^n)^{\otimes d}`.

    Parameters
    ----------
    tensor : array-like
        The tensor coefficients.  Its number of dimensions is the
        tensor order :math:`d`, and the size of the first dimension is
        the number of variables :math:`n`.
    """

    def __init__(self, tensor):
        self.tensor = np.asarray(tensor, dtype=np.complex128)
        self.order = 0 if self.tensor.ndim == 0 else self.tensor.ndim
        self.nvars = self.tensor.shape[0] if self.order > 0 else 0

    @property
    def dimension(self):
        r"""Number of variables :math:`n`."""
        return self.nvars

    def evaluate(self, point):
        r"""Contract the tensor with a point (or multiple points).

        For a tensor :math:`T` of order :math:`d`, returns

        .. math::

            \sum_{i_1,\dots,i_d} T_{i_1,\dots,i_d} \,
            x_{i_1}\cdots x_{i_d}.

        Parameters
        ----------
        point : ndarray of shape (n,) or (m, n)
            Point(s) in :math:`\mathbb{C}^n`.

        Returns
        -------
        complex or ndarray
            Contraction value(s).
        """
        point = np.asarray(point, dtype=np.complex128)
        single = point.ndim == 1
        if single:
            point = point.reshape(1, -1)
        result = np.zeros(point.shape[0], dtype=np.complex128)
        t = self.tensor
        for i, pt in enumerate(point):
            val = complex(t.item()) if self.order == 0 else 0j
            if self.order > 0:
                for idx in np.ndindex(t.shape):
                    c = t[idx]
                    if c == 0.0:
                        continue
                    m = 1+0j
                    for k in range(self.order):
                        m *= pt[idx[k]]
                    val += c * m
            result[i] = val
        return result[0] if single else result

    @property
    def l2_norm(self):
        r"""Frobenius norm :math:`\sqrt{\sum |T_{i_1\dots i_d}|^2}`."""
        return np.sqrt(np.sum(np.abs(self.tensor) ** 2))

    def __repr__(self):
        return f"{type(self).__name__}({self.tensor})"


class SymmetricTensor(Tensor):
    r"""A symmetric tensor in :math:`\operatorname{Sym}^d(\mathbb{C}^n)`,
    linearly isomorphic to :math:`\mathbb{C}[x_0,\dots,x_{n-1}]_d`.

    Given :math:`\mathcal{T} \in \operatorname{Sym}^d(\mathbb{C}^n)`,
    the corresponding polynomial is obtained by full contraction:

    .. math::

        p(x) = \sum_{i_1,\dots,i_d=0}^{n-1}
               T_{i_1,i_2,\dots,i_d} \,
               x_{i_1} x_{i_2} \cdots x_{i_d}

    Conversely, given :math:`p \in \mathbb{C}[x_0,\dots,x_{n-1}]_d`,
    the tensor entries are determined by the multinomial formula

    .. math::

        T_{i_1,\dots,i_d}
        = \frac{c_{(e_0,\dots,e_{n-1})}}{\binom{d}{e_0,\dots,e_{n-1}}},

    where :math:`d` = ``self.order``, :math:`n` = ``self.nvars``,
    :math:`c_{(e_0,\dots,e_{n-1})}` is the monomial coefficient of
    :math:`x_0^{e_0}\cdots x_{n-1}^{e_{n-1}}` in :math:`p`, and
    :math:`(e_0,\dots,e_{n-1})` is the exponent multi-index of
    :math:`x_{i_1}\cdots x_{i_d}`.

    Because the tensor entries are indexed by ordered tuples while the
    polynomial coefficients are indexed by exponent multi-sets, the tensor
    is necessarily *symmetric*: any two entries whose index tuples are
    permutations of each other are equal.  For example,
    :math:`T_{1,1,0} = T_{1,0,1} = T_{0,1,1}`.

    Example
    -------
    Load ``Tfact`` and verify the isomorphism :math:`\cong`:

    >>> from tensor import SymmetricTensor
    >>> from polynomial import Polynomial
    >>> import numpy as np
    >>> t = SymmetricTensor.from_mat('mostres_pol2vars.mat', 'Tfact')
    >>> p = t.to_polynomial()

    The term :math:`-2\,x_0 x_1^2` in :math:`p` corresponds to the
    exponent multi-index :math:`(e_0,e_1,e_2) = (1,2,0)`.  The
    multinomial coefficient is
    :math:`\binom{3}{1,2,0} = \frac{3!}{1!\,2!\,0!} = 3`,
    so each symmetric tensor entry equals :math:`-2/3`:

    >>> float(p.coeffs[1,2,0].real)
    -2.0
    >>> float(t.tensor[1,1,0].real)
    -0.6666666666666666
    >>> float(t.tensor[1,0,1].real)
    -0.6666666666666666
    >>> float(t.tensor[0,1,1].real)
    -0.6666666666666666

    The roundtrip :math:`\mathcal{T} \to p \to \mathcal{T}` is exact:

    >>> t2 = p.to_tensor()
    >>> bool(np.max(np.abs(t.tensor - t2.tensor)) < 1e-14)
    True
    """

    def to_polynomial(self):
        r"""Convert to a :class:`Polynomial` in monomial basis.

        The tensor contraction

        .. math::

            \sum_{i_1,\dots,i_d} T_{i_1,\dots,i_d} \,
            x_{i_1}\cdots x_{i_d}

        is rewritten by grouping equal monomials via their exponent
        multi-index :math:`(e_0,\dots,e_{n-1})` with :math:`\sum e_k = d`.
        Each tensor entry :math:`T_{i_1,\dots,i_d}` contributes to the
        coefficient of :math:`x_{i_1}\cdots x_{i_d}`, and permutations
        of the same multi-set of indices are summed.
        """
        nvars = self.nvars
        order = self.order
        t = self.tensor

        deg = order
        shape = tuple([deg + 1] * nvars)
        coeffs = np.zeros(shape, dtype=np.complex128)

        if order == 0:
            coeffs[tuple([0] * nvars)] = complex(t.item())
            return Polynomial.from_coeffs(coeffs)

        for idx in np.ndindex(t.shape):
            c = t[idx]
            if c == 0.0:
                continue
            exponents = [0] * nvars
            for var_idx in idx:
                exponents[var_idx] += 1
            coeffs[tuple(exponents)] += complex(c)

        return Polynomial.from_coeffs(coeffs)

    @classmethod
    def from_mat(cls, filename, key):
        """Load a SymmetricTensor from a .mat file.

        Parameters
        ----------
        filename : str
            Path to the .mat file.
        key : str
            Variable name inside the .mat file.
        """
        import scipy.io
        data = scipy.io.loadmat(filename)
        return cls(data[key])

    def __str__(self):
        if self.order == 0:
            return str(self.tensor.item())
        t = self.tensor
        terms = []
        for idx in np.ndindex(t.shape):
            c = t[idx]
            if c == 0.0:
                continue
            monom = ''
            for k in range(self.order):
                monom += f'x{idx[k]}'
            if c == 1.0 and monom:
                term = monom
            elif c == -1.0 and monom:
                term = '-' + monom
            else:
                term = f'{c}*{monom}' if monom else str(c)
            terms.append(term)
        return ' + '.join(terms).replace(' + -', ' - ') if terms else '0'



class AntisymmetricTensor(Tensor):
    r"""A fully antisymmetric tensor stored sparsely.

    Only entries with strictly increasing indices are stored; all other
    entries are determined up to sign by the antisymmetry condition
    :math:`T_{i_1,\dots,i_d} = \operatorname{sign}(\sigma)\,
    T_{\sigma(i_1),\dots,\sigma(i_d)}`, and entries with repeated indices
    are zero.

    Parameters
    ----------
    data : dict or ndarray
        If dict, maps ``(i_1,...,i_d)`` with :math:`i_1<\dots<i_d` to
        the corresponding tensor entry.  If ndarray, the dense
        representation is used and then antisymmetrised.
    """

    def __init__(self, data):
        if isinstance(data, dict):
            self._sparse = {k: complex(v) for k, v in data.items()}
            keys = list(self._sparse.keys())
            if not keys:
                self.order = 0
                self.nvars = 0
            else:
                self.order = len(keys[0])
                self.nvars = max(max(k) for k in keys) + 1 if self.order > 0 else 0
        elif isinstance(data, np.ndarray):
            from math import factorial
            arr = np.asarray(data, dtype=np.complex128)
            self.order = arr.ndim
            self.nvars = arr.shape[0] if self.order > 0 else 0
            if self.order == 0:
                self._sparse = {(): complex(arr.item())}
            else:
                accum = {}
                for idx in np.ndindex(arr.shape):
                    if arr[idx] == 0.0:
                        continue
                    if len(set(idx)) < self.order:
                        continue
                    canon = tuple(sorted(idx))
                    perm_sign = self._perm_parity(idx, canon)
                    accum[canon] = accum.get(canon, 0j) + perm_sign * arr[idx]
                # Full antisymmetrisation: average over d! permutations
                self._sparse = {k: v / factorial(self.order)
                                for k, v in accum.items()}
        else:
            raise TypeError("data must be dict or ndarray")

    @staticmethod
    def _perm_parity(src, tgt):
        """Sign of permutation mapping *src* to *tgt* (both tuples of same length)."""
        n = len(src)
        perm = [tgt.index(x) for x in src]
        visited = [False] * n
        parity = 0
        for i in range(n):
            if not visited[i]:
                cycle_len = 0
                j = i
                while not visited[j]:
                    visited[j] = True
                    j = perm[j]
                    cycle_len += 1
                if cycle_len > 1:
                    parity += cycle_len - 1
        return 1 if parity % 2 == 0 else -1

    def _get_entry(self, idx):
        """Return T[idx] for any index tuple *idx*."""
        if self.order == 0:
            return next(iter(self._sparse.values()), 0j)
        if len(set(idx)) < self.order:
            return 0j
        canon = tuple(sorted(idx))
        val = self._sparse.get(canon, 0j)
        return self._perm_parity(idx, canon) * val

    def to_dense(self):
        """Return the full dense ndarray representation."""
        if self.order == 0:
            return np.array([next(iter(self._sparse.values()), 0j)], dtype=np.complex128)
        shape = tuple([self.nvars] * self.order)
        arr = np.zeros(shape, dtype=np.complex128)
        for idx in np.ndindex(shape):
            arr[idx] = self._get_entry(idx)
        return arr

    @property
    def tensor(self):
        """Dense ndarray (computed on demand from sparse storage)."""
        return self.to_dense()

    def evaluate(self, point):
        r"""Contract the tensor with a point using the sparse representation.

        For scalars :math:`x_i` the result is identically zero when
        :math:`d \ge 2` due to antisymmetry.
        """
        point = np.asarray(point, dtype=np.complex128)
        single = point.ndim == 1
        if single:
            point = point.reshape(1, -1)
        result = np.zeros(point.shape[0], dtype=np.complex128)
        for i, pt in enumerate(point):
            if self.order == 0:
                val = next(iter(self._sparse.values()), 0j)
                result[i] = val
            elif self.order == 1:
                for (j,), v in self._sparse.items():
                    result[i] += v * pt[j]
            else:
                total = 0j
                for canon, v in self._sparse.items():
                    for perm in itertools.permutations(canon):
                        sign = self._perm_parity(canon, perm)
                        prod = 1+0j
                        for k in range(self.order):
                            prod *= pt[perm[k]]
                        total += sign * v * prod
                result[i] = total
        return result[0] if single else result

    @property
    def l2_norm(self):
        r"""Frobenius norm computed from the sparse representation.

        .. math::

            \|T\|^2 = d! \sum_{i_1<\dots<i_d} |T_{i_1,\dots,i_d}|^2
        """
        from math import factorial
        norm_sq = sum(abs(v) ** 2 for v in self._sparse.values())
        if self.order > 0:
            norm_sq *= factorial(self.order)
        return np.sqrt(norm_sq)

    def __repr__(self):
        n = len(self._sparse)
        return (f"AntisymmetricTensor(order={self.order}, nvars={self.nvars}, "
                f"stored_entries={n})")

    def exterior_product(self, other):
        r"""Return the wedge product ``self ∧ other``.

        Both tensors must be :class:`AntisymmetricTensor`.  The result is
        again an :class:`AntisymmetricTensor` whose order is the sum of
        the orders of ``self`` and ``other``.

        Parameters
        ----------
        other : AntisymmetricTensor
            The right-hand factor.

        Returns
        -------
        AntisymmetricTensor
        """
        p, q = self.order, other.order
        sv = self._sparse
        ov = other._sparse
        result = {}

        if p == 0:
            scalar = next(iter(sv.values()), 0j)
            if scalar == 0j:
                return AntisymmetricTensor({})
            for k, v in ov.items():
                result[k] = scalar * v
            return AntisymmetricTensor(result)

        if q == 0:
            scalar = next(iter(ov.values()), 0j)
            if scalar == 0j:
                return AntisymmetricTensor({})
            for j, v in sv.items():
                result[j] = v * scalar
            return AntisymmetricTensor(result)

        for j, vj in sv.items():
            for k, vk in ov.items():
                merged = tuple(sorted(j + k))
                if len(set(merged)) < p + q:
                    continue
                sign = self._perm_parity(j + k, merged)
                canon = merged
                result[canon] = result.get(canon, 0j) + vj * vk * sign

        return AntisymmetricTensor(result)

    def interior_product(self, form):
        r"""Return the interior product :math:`\iota_{\mathbf{v}}\omega`.

        For a 1‑form ``self`` (order 1) and ``form`` of order :math:`k`,
        the result is of order :math:`k-1` with components

        .. math::

            (\iota_{\mathbf{v}}\omega)_{i_1,\dots,i_{k-1}}
            = v^{j}\,\omega_{j,i_1,\dots,i_{k-1}}.

        Parameters
        ----------
        form : AntisymmetricTensor
            A :math:`k`-form  (order :math:`k`).

        Returns
        -------
        AntisymmetricTensor
        """
        if self.order != 1:
            raise ValueError("self must be an AntisymmetricTensor of order 1")
        if form.order == 0:
            return AntisymmetricTensor({})
        result = {}
        for (j,), vj in self._sparse.items():
            for canon, w in form._sparse.items():
                if j not in canon:
                    continue
                pos = canon.index(j)
                remaining = canon[:pos] + canon[pos + 1:]
                result[remaining] = result.get(remaining, 0j) + vj * w * ((-1) ** pos)
        return AntisymmetricTensor(result)

    def __add__(self, other):
        r"""Sparse addition ``self + other``."""
        if not isinstance(other, AntisymmetricTensor):
            return NotImplemented
        keys = set(self._sparse) | set(other._sparse)
        result = {}
        for k in keys:
            s = self._sparse.get(k, 0j) + other._sparse.get(k, 0j)
            if s != 0j:
                result[k] = s
        return AntisymmetricTensor(result)

    def __sub__(self, other):
        r"""Sparse subtraction ``self - other``."""
        if not isinstance(other, AntisymmetricTensor):
            return NotImplemented
        keys = set(self._sparse) | set(other._sparse)
        result = {}
        for k in keys:
            s = self._sparse.get(k, 0j) - other._sparse.get(k, 0j)
            if s != 0j:
                result[k] = s
        return AntisymmetricTensor(result)

    def decompose(self, omega):
        r"""Divide ``self`` by a rank‑1 form returning ``(Q, R)``.

        For an :math:`r`-form :math:`T` and a 1‑form :math:`\omega`,
        returns the unique decomposition

        .. math::

            T = \omega \wedge Q + R, \qquad
            \iota_\omega R = 0,

        where :math:`Q = \iota_\omega T / \|\omega\|^2` and
        :math:`R = T - \omega \wedge Q`.

        Parameters
        ----------
        omega : AntisymmetricTensor
            A 1‑form (order 1).

        Returns
        -------
        (Q, R) : tuple of AntisymmetricTensor

        Raises
        ------
        ValueError
            If ``omega`` has order ≠ 1 or is the zero form.
        """
        if omega.order != 1:
            raise ValueError("omega must be an AntisymmetricTensor of order 1")
        n2 = omega.squared_norm()
        if n2 == 0:
            raise ValueError("omega must be a non-zero 1-form")
        Q = AntisymmetricTensor({k: v / n2 for k, v in
                                 omega.interior_product(self)._sparse.items()})
        R = self - omega.exterior_product(Q)
        return Q, R

    def squared_norm(self):
        r"""Squared Hodge norm :math:`\|T\|^2 = \sum |T_{i_1<\dots<i_d}|^2`."""
        return sum(abs(v) ** 2 for v in self._sparse.values())

    @classmethod
    def basis(cls, i, n=None):
        r"""Basis 1‑form :math:`e_i` with component ``i`` = 1.

        Parameters
        ----------
        i : int
            Index of the non‑zero component.
        n : int, optional
            Number of variables (defaults to ``i + 1``).
        """
        if n is None:
            n = i + 1
        return cls({(i,): 1.0})
