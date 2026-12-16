r"""
Multivariate polynomial arithmetic and hyperplane optimization.

Provides a full polynomial algebra over :math:`\mathbb{C}[x_0, \dots, x_{n-1}]`
with parsing, evaluation, homogenization, linear division, and SGD/Adam-based
minimization to find a hyperplane :math:`n \cdot x = 0` that approximately
vanishes on the polynomial's zero set.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

def _tokenize(expr: str):
    """Tokenize a polynomial expression string.

    Recognises numbers (integer, float, complex with ``j`` suffix),
    variables of the form ``x_i`` or ``xi``, operators ``+`` ``-`` ``*``
    ``/`` ``^`` ``**``, and parentheses.
    """
    tokens = []
    i = 0
    while i < len(expr):
        c = expr[i]
        if c.isspace():
            i += 1
        elif c.isdigit() or c == '.':
            j = i
            while j < len(expr) and (expr[j].isdigit() or expr[j] == '.'):
                j += 1
            if j < len(expr) and expr[j] == 'j':
                tokens.append(('NUMBER', complex(expr[i:j+1])))
                i = j + 1
            else:
                tokens.append(('NUMBER', float(expr[i:j])))
                i = j
        elif c == 'j':
            tokens.append(('NUMBER', 1j))
            i += 1
        elif c.isalpha():
            j = i + 1
            if (j < len(expr) and expr[j] == '_' and j + 1 < len(expr)
                    and expr[j + 1].isdigit()):
                k = j + 1
                while k < len(expr) and expr[k].isdigit():
                    k += 1
                tokens.append(('VARIABLE', expr[i:k]))
                i = k
            elif c == 'x' and j < len(expr) and expr[j].isdigit():
                k = j
                while k < len(expr) and expr[k].isdigit():
                    k += 1
                tokens.append(('VARIABLE', expr[i:k]))
                i = k
            else:
                raise ValueError(
                    "Only variables of the form x_i or xi are supported, "
                    f"got unexpected character '{c}'"
                )
        elif c == '+':
            tokens.append(('PLUS', None))
            i += 1
        elif c == '-':
            tokens.append(('MINUS', None))
            i += 1
        elif c == '*':
            if i + 1 < len(expr) and expr[i + 1] == '*':
                tokens.append(('POW', None))
                i += 2
            else:
                tokens.append(('STAR', None))
                i += 1
        elif c == '/':
            tokens.append(('SLASH', None))
            i += 1
        elif c == '^':
            tokens.append(('CARET', None))
            i += 1
        elif c == '(':
            tokens.append(('LPAREN', None))
            i += 1
        elif c == ')':
            tokens.append(('RPAREN', None))
            i += 1
        else:
            raise ValueError(f"Unexpected character: {c!r}")
    tokens.append(('EOF', None))
    return tokens


# ---------------------------------------------------------------------------
# Sparse polynomial arithmetic  {exponent_tuple: coefficient}
# ---------------------------------------------------------------------------

def _sparse_constant(val, dim):
    """Return the constant polynomial :math:`p(x) = \\text{val}` in ``dim`` variables."""
    return {tuple([0] * dim): complex(val)}


def _sparse_variable(dim, idx):
    """Return the monomial :math:`p(x) = x_{\\text{idx}}`."""
    exp = [0] * dim
    exp[idx] = 1
    return {tuple(exp): 1.0}


def _sparse_add(a, b):
    """Return the sum of two sparse polynomials ``a+b``."""
    result = a.copy()
    for key, val in b.items():
        new_val = result.get(key, 0.0) + val
        if new_val == 0.0:
            result.pop(key, None)
        else:
            result[key] = new_val
    return result


def _sparse_sub(a, b):
    """Return the difference of two sparse polynomials ``a-b``."""
    result = a.copy()
    for key, val in b.items():
        new_val = result.get(key, 0.0) - val
        if new_val == 0.0:
            result.pop(key, None)
        else:
            result[key] = new_val
    return result


def _sparse_neg(a):
    """Return the negation of a sparse polynomial ``-a``."""
    return {k: -v for k, v in a.items()}


def _sparse_mul(a, b):
    """Return the product of two sparse polynomials ``a*b``.

    For exponent tuples :math:`e_a, e_b`, the product has exponents
    :math:`e_c = e_a + e_b` (component-wise addition) with coefficient
    :math:`c_{e_c} = \\sum_{e_a+e_b=e_c} a_{e_a} b_{e_b}`.
    """
    result = {}
    for ea, va in a.items():
        for eb, vb in b.items():
            ec = tuple(ea[i] + eb[i] for i in range(len(ea)))
            new_val = result.get(ec, 0.0) + va * vb
            if new_val == 0.0:
                result.pop(ec, None)
            else:
                result[ec] = new_val
    return result


def _sparse_pow(base, exp_val):
    """Raise a sparse polynomial to a non-negative integer power.

    :math:`(\\sum c_e x^e)^k = \\underbrace{p \\cdot p \\cdots p}_{k\\text{ times}}`
    """
    if isinstance(exp_val, complex):
        exp_val = exp_val.real
    if not isinstance(exp_val, (int, float)) or exp_val != int(exp_val) or exp_val < 0:
        raise ValueError(f"Exponent must be a non-negative integer, got {exp_val}")
    exp_val = int(exp_val)
    if exp_val == 0:
        dim = len(next(iter(base)))
        return {tuple([0] * dim): 1.0}
    if exp_val == 1:
        return base.copy()
    result = base.copy()
    for _ in range(exp_val - 1):
        result = _sparse_mul(result, base)
    return result


def _sparse_to_dense(sparse):
    """Convert a sparse representation to a dense numpy coefficient array.

    The array shape is :math:`(\\deg+1) \\times \\cdots \\times (\\deg+1)`
    (``dim`` times) where :math:`\\deg = \\max \\sum e_i` over all monomials
    and :math:`\\dim` is the number of variables.
    """
    if not sparse:
        return np.array([0.0], dtype=np.complex128)
    dim = len(next(iter(sparse)))
    deg = max(sum(k) for k in sparse)
    shape = tuple([deg + 1] * dim)
    dense = np.zeros(shape, dtype=np.complex128)
    for key, val in sparse.items():
        dense[key] = val
    return dense


def _parser(expression: str) -> np.ndarray:
    """Recursive-descent parser for multivariate polynomial expressions.

    Grammar (precedence high to low):

    - primary: ``NUMBER``, ``VARIABLE``, ``( expr )``, unary ``+`` / ``-``
    - power: primary (``**`` | ``^`` primary)
    - term: power (``*`` power | ``/`` constant)*
    - expression: term (``+`` term | ``-`` term)*

    Returns a dense coefficient array.
    """
    tokens = _tokenize(expression)
    pos = 0

    var_set = set(t[1] for t in tokens if t[0] == 'VARIABLE')

    def _var_idx(name: str) -> int:
        if name.startswith('x_') and name[2:].isdigit():
            return int(name[2:])
        if name.startswith('x') and name[1:].isdigit():
            return int(name[1:])
        raise ValueError(f"Only x_i or xi variables are supported, got '{name}'")

    if var_set:
        dim = max(_var_idx(name) for name in var_set) + 1
    else:
        dim = 1

    var_map = {name: _var_idx(name) for name in var_set}

    def peek():
        return tokens[pos]

    def consume(expected=None):
        nonlocal pos
        tok = tokens[pos]
        if expected is not None and tok[0] != expected:
            raise ValueError(f"Expected {expected}, got {tok[0]}")
        pos += 1
        return tok

    def is_constant(sp):
        """Check if a sparse polynomial is a constant (only the zero-exponent term is non-zero)."""
        origin = tuple([0] * dim)
        for key in sp:
            if key != origin:
                return False
        return True

    def get_constant(sp):
        """Extract the constant term from a sparse polynomial."""
        return sp.get(tuple([0] * dim), 0.0)

    def parse_expression():
        result = parse_term()
        while peek()[0] in ('PLUS', 'MINUS'):
            op = consume()[0]
            rhs = parse_term()
            result = _sparse_add(result, rhs) if op == 'PLUS' else _sparse_sub(result, rhs)
        return result

    def parse_term():
        result = parse_power()
        while True:
            tok = peek()
            if tok[0] == 'STAR':
                consume()
                result = _sparse_mul(result, parse_power())
            elif tok[0] == 'SLASH':
                consume()
                rhs = parse_power()
                if not is_constant(rhs):
                    raise ValueError("Division only supported by constant divisor")
                const = get_constant(rhs)
                if const == 0:
                    raise ValueError("Division by zero")
                result = {k: v / const for k, v in result.items()}
            elif tok[0] in ('NUMBER', 'VARIABLE', 'LPAREN'):
                result = _sparse_mul(result, parse_power())
            else:
                break
        return result

    def parse_power():
        result = parse_primary()
        if peek()[0] in ('POW', 'CARET'):
            consume()
            exp_coeffs = parse_power()
            if not is_constant(exp_coeffs):
                raise ValueError("Exponent must be a constant integer")
            exp_val = get_constant(exp_coeffs)
            if isinstance(exp_val, complex):
                exp_val = exp_val.real
            result = _sparse_pow(result, int(exp_val))
        return result

    def parse_primary():
        tok = consume()
        if tok[0] == 'MINUS':
            return _sparse_neg(parse_power())
        elif tok[0] == 'PLUS':
            return parse_power()
        elif tok[0] == 'NUMBER':
            return _sparse_constant(tok[1], dim)
        elif tok[0] == 'VARIABLE':
            name = tok[1]
            idx = var_map.get(name)
            if idx is None:
                raise ValueError(f"Unexpected variable '{name}'")
            return _sparse_variable(dim, idx)
        elif tok[0] == 'LPAREN':
            result = parse_expression()
            consume('RPAREN')
            return result
        else:
            raise ValueError(f"Unexpected token: {tok}")

    result = parse_expression()
    if peek()[0] != 'EOF':
        raise ValueError("Unexpected tokens after expression")
    return _sparse_to_dense(result)


class Variety:
    """Base class for algebraic varieties.

    Tracks the ambient space (affine or projective) and the intrinsic
    dimension of the variety.
    """

    def __init__(self, ambient_dimension, is_projective=True):
        self.ambient_dimension = ambient_dimension
        self.is_projective = is_projective

    @property
    def is_affine(self):
        """``True`` if this is an affine variety, i.e. ``is_projective == False``."""
        return not self.is_projective


class Polynomial(Variety):
    r"""A multivariate polynomial :math:`p \in \mathbb{C}[x_0,\dots,x_{n-1}]`.

    The polynomial is stored as a dense :math:`(d+1)\times\cdots\times(d+1)`
    coefficient array where entry ``coeffs[i0,...,i_{n-1}]`` holds the
    coefficient of :math:`x_0^{i_0}\cdots x_{n-1}^{i_{n-1}}`.

    As a :class:`Variety`, a non-zero polynomial defines a hypersurface:

    - ambient dimension = ``nvars - 1`` (projective space :math:`\mathbb{P}^{n-1}`)
    - intrinsic dimension = ``ambient - 1`` (codimension 1)
    """

    def __init__(self, expression: str):
        self.coeffs = _parser(expression)
        self.degree = self.coeffs.shape[0] - 1
        self.dimension = self.coeffs.ndim
        super().__init__(ambient_dimension=self.dimension - 1,
                         is_projective=True)

    @classmethod
    def from_coeffs(cls, coeffs):
        """Create a polynomial from a dense coefficient array.

        Parameters
        ----------
        coeffs : ndarray
            Shape :math:`(d+1) \\times \\cdots \\times (d+1)` (``nvars`` times).
        """
        p = object.__new__(cls)
        p.coeffs = np.asarray(coeffs, dtype=np.complex128)
        p.degree = p.coeffs.shape[0] - 1
        p.dimension = p.coeffs.ndim
        Variety.__init__(p, ambient_dimension=p.dimension - 1,
                         is_projective=True)
        return p

    @classmethod
    def from_tensor(cls, tensor):
        """Convert a symmetric tensor to monomial (dense) basis.

        The tensor contraction

        .. math::

            p(x) = \\sum_{i_1,\\dots,i_d} T_{i_1,\\dots,i_d} \\, x_{i_1}\\cdots x_{i_d}

        is rewritten in the monomial basis by grouping equal monomials.
        The multinomial coefficient

        .. math::

            \\binom{d}{e_0,\\dots,e_{n-1}} = \\frac{d!}{e_0!\\cdots e_{n-1}!}

        accounts for all permutations of indices giving the same monomial.
        """
        t = np.asarray(tensor, dtype=np.complex128)
        deg = t.ndim
        dim = t.shape[0]
        out = np.zeros([deg + 1] * dim, dtype=np.complex128)
        for idx in np.ndindex(*([deg + 1] * dim)):
            if sum(idx) != deg:
                continue
            pos = []
            for var, cnt in enumerate(idx):
                pos.extend([var] * cnt)
            from math import factorial
            mult = factorial(deg)
            for c in idx:
                mult //= factorial(c)
            out[idx] = mult * t[tuple(pos)]
        return cls.from_coeffs(out)

    def to_tensor(self):
        r"""Convert the polynomial to a symmetric tensor (inverse of :meth:`SymmetricTensor.to_polynomial`).

        For a homogeneous polynomial :math:`p(x)` of degree :math:`d` with
        monomial coefficients :math:`c_{e_0,\dots,e_{n-1}}`, returns a
        symmetric tensor :math:`T` of order :math:`d` such that

        .. math::

            p(x) = \sum_{i_1,\dots,i_d} T_{i_1,\dots,i_d} \, x_{i_1}\cdots x_{i_d}

        The entries are

        .. math::

            T_{i_1,\dots,i_d} = \frac{c_e}{\binom{d}{e_0,\dots,e_{n-1}}},

        where :math:`e` is the exponent multi-index of the monomial
        :math:`x_{i_1}\cdots x_{i_d}`.
        """
        from math import factorial
        dim = self.dimension
        deg = self.degree
        if deg == 0:
            from tensor import SymmetricTensor
            return SymmetricTensor(np.array([self.coeffs[0]], dtype=np.complex128))
        shape = tuple([dim] * deg)
        t = np.zeros(shape, dtype=np.complex128)
        for idx in np.ndindex(shape):
            exponents = [0] * dim
            for var in idx:
                exponents[var] += 1
            exp_tuple = tuple(exponents)
            coeff = self.coeffs[exp_tuple]
            if coeff == 0.0:
                continue
            mult = factorial(deg)
            for c in exponents:
                mult //= factorial(c)
            t[idx] = coeff / mult
        from tensor import SymmetricTensor
        return SymmetricTensor(t)

    def evaluate(self, point):
        """Evaluate :math:`p(x)` at one or more points.

        The evaluation is the sum over all monomials:

        .. math::

            p(x) = \\sum_{e_0,\\dots,e_{n-1}} c_{e_0,\\dots,e_{n-1}} \\,
                x_0^{e_0} \\cdots x_{n-1}^{e_{n-1}}
        """
        point = np.asarray(point, dtype=np.complex128)
        single = point.ndim == 1
        if single:
            point = point.reshape(1, -1)
        if point.ndim != 2 or point.shape[1] != self.dimension:
            raise ValueError(
                f"Expected shape ({self.dimension},) or (n, {self.dimension}), "
                f"got {point.shape}"
            )
        result = np.zeros(point.shape[0], dtype=np.complex128)
        for idx, coeff in np.ndenumerate(self.coeffs):
            if coeff == 0.0:
                continue
            result += coeff * np.prod(point ** np.array(idx), axis=1)
        return result.item() if single else result

    def homogenize(self):
        """Return the homogenised polynomial by adding :math:`x_0` powers.

        For a polynomial of degree :math:`d`, each monomial
        :math:`c \\, x_0^{i_0}\\cdots x_{n-1}^{i_{n-1}}` is replaced by

        .. math::

            c \\, x_0^{i_0 + (d - \\sum i_k)} \\, x_1^{i_1} \\cdots x_{n-1}^{i_{n-1}}

        so that every term has total degree :math:`d`.
        """
        deg = self.degree
        nvars = self.dimension
        new = np.zeros_like(self.coeffs)
        for idx, c in np.ndenumerate(self.coeffs):
            if c == 0.0:
                continue
            missing = deg - sum(idx)
            new_idx = list(idx)
            new_idx[0] += missing
            new[tuple(new_idx)] += c
        return Polynomial.from_coeffs(new)

    def l2_norm(self, points):
        """Compute the :math:`\\ell^2` norm of evaluations at a set of points.

        :math:`\\|p\\|_2 = \\sqrt{\\sum_{i} |p(\\text{pt}_i)|^2}`.
        """
        w = self.evaluate(points)
        return np.real(np.vdot(w, w))

    def find_minimizing_hyperplane(self, n_iter=500, lr=0.05, n_samples=50,
                                   seed=None, tol=1e-3, return_history=False,
                                   optimizer='sgd',
                                   grid=False, n_grid=None, L=None,
                                   grid_mode='pivot'):
        r"""Find a unit normal :math:`n \in S^{n-1}` minimising
        :math:`\mathbb{E}_{x \perp n}[|p(x)|^2]`.

        Two sampling modes are available:

        **Random mode** (default):
        At each iteration, sample ``n_samples`` points on the sphere,
        project them onto the hyperplane :math:`n \cdot x = 0`, and
        estimate the loss as the mean squared evaluation.

        **Grid mode** (``grid=True``):
        Construct a fixed set of :math:`(d+1)^{n-1}` points with coefficients
        in :math:`[-1, 1]` on a basis of the hyperplane :math:`n \cdot x = 0`.

        Two grid basis constructions are available via ``grid_mode``:

        - ``'pivot'`` (original): pick the largest component of *n* as pivot,
          build exact basis vectors :math:`b_i` with :math:`b_i[\text{pivot}] = -n_i/n_\text{pivot}`,
          :math:`b_i[i] = 1`.  This gives points exactly on the plane but has a
          discontinuity when the pivot index changes.
        - ``'svd'``: uses SVD of :math:`I - nn^T` to obtain a smooth
          orthonormal basis.  Avoids pivot jumps.

        The loss is always evaluated on the **homogenised** polynomial
        :math:`p_h = \text{homogenize}(p)` so that projective factors
        (e.g. :math:`x_1 - 1` becoming :math:`x_1 - x_0`) are correctly
        scored.

        Parameters
        ----------
        n_iter : int
            Number of optimisation iterations.
        lr : float
            Learning rate.
        n_samples : int
            Number of Monte-Carlo samples per iteration (random mode only).
        seed : int or None
            Random seed.
        tol : float
            Tolerance for zeroing out small components of the final normal.
        return_history : bool
            If True, return ``(n, loss_history)``.
        optimizer : str
            ``'sgd'`` or ``'adam'``.
        grid : bool
            Use grid-based evaluation instead of random sampling.
        grid_mode : str
            ``'pivot'`` (default) or ``'svd'``.  Only used when ``grid=True``.

        Returns
        -------
        n : ndarray
            Unit normal vector.
        history : list, optional
            List of loss values per iteration (only if ``return_history=True``).
        """
        dim = self.dimension
        rng = np.random.default_rng(seed)
        n = rng.standard_normal(dim)
        n /= np.linalg.norm(n)
        eps = 1e-6
        history = []

        best_n = n.copy()
        best_loss = float('inf')

        poly_h = self.homogenize()

        if grid:
            ndim = dim - 1
            n_vals = self.degree + 1
            axes = [np.linspace(-1, 1, n_vals) for _ in range(ndim)]
            mesh = np.meshgrid(*axes, indexing='ij')
            coeffs = np.stack([m.ravel() for m in mesh], axis=1)

            if grid_mode == 'pivot':
                def _grid_pts(norm):
                    n = norm / np.linalg.norm(norm)
                    pivot = np.argmax(np.abs(n))
                    basis = []
                    for i in range(dim):
                        if i == pivot:
                            continue
                        v = np.zeros(dim)
                        v[pivot] = -n[i] / n[pivot]
                        v[i] = 1.0
                        basis.append(v)
                    basis = np.array(basis)
                    return coeffs @ basis
            else:
                def _grid_pts(norm):
                    n = norm / np.linalg.norm(norm)
                    eye = np.eye(dim)
                    P = eye - np.outer(n, n)
                    U, _, _ = np.linalg.svd(P)
                    basis = U[:, :ndim].T
                    return coeffs @ basis

            def make_loss(norm):
                return np.mean(np.abs(poly_h.evaluate(_grid_pts(norm))) ** 2)

        if optimizer == 'adam':
            m = np.zeros(dim)
            v = np.zeros(dim)
            beta1, beta2 = 0.9, 0.999

        for it in range(n_iter):
            if grid:
                loss = make_loss(n)
            else:
                pts = rng.standard_normal((n_samples, dim))
                pts -= np.outer(pts @ n, n)
                loss = np.mean(np.abs(poly_h.evaluate(pts)) ** 2)
            history.append(loss)

            if loss < best_loss:
                best_loss = loss
                best_n = n.copy()

            grad = np.zeros(dim)
            for i in range(dim):
                np_ = n.copy()
                np_[i] += eps
                np_ /= np.linalg.norm(np_)
                if grid:
                    loss_ = make_loss(np_)
                else:
                    pts_ = pts - np.outer(pts @ np_, np_) + np.outer(pts @ n, n)
                    loss_ = np.mean(np.abs(poly_h.evaluate(pts_)) ** 2)
                grad[i] = (loss_ - loss) / eps

            if optimizer == 'adam':
                m = beta1 * m + (1 - beta1) * grad
                v = beta2 * v + (1 - beta2) * (grad ** 2)
                m_hat = m / (1 - beta1 ** (it + 1))
                v_hat = v / (1 - beta2 ** (it + 1))
                n -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            else:
                gnorm = np.linalg.norm(grad)
                if gnorm > 0:
                    n -= lr * grad / gnorm
            n /= np.linalg.norm(n)

        n = best_n
        abs_n = np.abs(n)
        n[abs_n < tol * abs_n.max()] = 0.0
        n_norm = np.linalg.norm(n)
        if n_norm > 0:
            n /= n_norm

        if return_history:
            return n, history
        return n

    @staticmethod
    def _clean_coeffs(coeffs, tol=1e-10):
        """Zero out coefficients with :math:`|c| < \\text{tol}` and all
        entries whose exponent sum exceeds the array degree (safety)."""
        c = coeffs.copy()
        c[np.abs(c) < tol] = 0.0
        deg_max = c.shape[0] - 1
        for idx in np.ndindex(c.shape):
            if sum(idx) > deg_max:
                c[idx] = 0.0
        return c

    @staticmethod
    def _linear_division(poly, normal):
        """Divide a homogeneous polynomial by a linear factor :math:`n \\cdot x = 0`.

        Given :math:`p(x)` homogeneous of degree :math:`d` and a normal
        :math:`n \\in \\mathbb{C}^n`, find the quotient :math:`q(x)`
        (homogeneous degree :math:`d-1`) and remainder :math:`r(x)`
        such that

        .. math::

            p(x) = (n \\cdot x)\\, q(x) + r(x)

        where :math:`r(x)` is the projection of :math:`p` onto the subspace
        orthogonal to the ideal generated by :math:`n \\cdot x`.

        The quotient coefficients are obtained by solving the least-squares
        system:

        .. math::

            p_e = \\sum_{k: e_k > 0} n_k \\, q_{e - e_k}
        """
        nvars = poly.dimension
        deg = poly.degree
        P = poly.coeffs

        if deg < 1:
            return Polynomial.from_coeffs(np.zeros([1] * nvars)), poly

        q_deg = deg - 1
        q_shape = tuple([q_deg + 1] * nvars)
        Q = np.zeros(q_shape, dtype=np.complex128)

        p_indices = [idx for idx in np.ndindex(P.shape)
                     if 1 <= sum(idx) <= deg]
        q_indices = [idx for idx in np.ndindex(q_shape)
                     if sum(idx) <= q_deg]
        if not p_indices or not q_indices:
            return Polynomial.from_coeffs(Q), poly

        q_map = {idx: j for j, idx in enumerate(q_indices)}
        n_eqs, n_vars = len(p_indices), len(q_indices)
        M = np.zeros((n_eqs, n_vars), dtype=np.complex128)
        b = np.zeros(n_eqs, dtype=np.complex128)

        for i, f in enumerate(p_indices):
            b[i] = P[f]
            for k in range(nvars):
                if f[k] > 0:
                    e = tuple(f[j] - (1 if j == k else 0) for j in range(nvars))
                    if e in q_map:
                        M[i, q_map[e]] = normal[k]

        q_flat, *_ = np.linalg.lstsq(M, b, rcond=None)

        for j, idx in enumerate(q_indices):
            Q[idx] = q_flat[j]
        Q = Polynomial._clean_coeffs(Q)

        R = P.copy()
        for i, f in enumerate(p_indices):
            val = 0.0
            for k in range(nvars):
                if f[k] > 0:
                    e = tuple(f[j] - (1 if j == k else 0) for j in range(nvars))
                    if e in q_map:
                        val += normal[k] * Q[e]
            R[f] = P[f] - val
        R = Polynomial._clean_coeffs(R)

        return Polynomial.from_coeffs(Q), Polynomial.from_coeffs(R)

    def to_expression(self) -> str:
        """Return a string representation in the form
        ``c0*x_0^{e0}*x_1^{e1} + ...``."""
        def _fmt(c):
            if np.isreal(c):
                r = c.real
                if r == int(r):
                    return str(int(r))
                return f"{r:g}"
            return str(c)

        terms = []
        for idx, c in np.ndenumerate(self.coeffs):
            if c == 0.0:
                continue
            var_str = "*".join(
                f"x_{v}" if e == 1 else f"x_{v}^{e}"
                for v, e in enumerate(idx) if e > 0
            )
            if not var_str:
                terms.append(_fmt(c))
            elif c == 1.0:
                terms.append(var_str)
            elif c == -1.0:
                terms.append(f"-{var_str}")
            else:
                terms.append(f"{_fmt(c)}*{var_str}")

        if not terms:
            return "0"

        result = terms[0]
        for t in terms[1:]:
            result += " - " + t[1:] if t.startswith("-") else " + " + t
        return result

    def __str__(self):
        return self.to_expression()

    def __repr__(self):
        return f"Polynomial('{self.to_expression()}')"

    @staticmethod
    def _find_best_normal(poly, n_runs=30, **sgd_kw):
        """Run :meth:`find_minimizing_hyperplane` ``n_runs`` times with
        different seeds and return the normal achieving minimum loss."""
        best_n, best_loss = None, float('inf')
        for seed in range(n_runs):
            n, hist = poly.find_minimizing_hyperplane(
                seed=seed, return_history=True, **sgd_kw)
            loss = min(hist)
            if loss < best_loss:
                best_loss = loss
                best_n = n
        return best_n, best_loss


class Hyperplane(Polynomial):
    """A hyperplane (degree-1 homogeneous polynomial) in projective space.

    Defined by its normal vector :math:`n \\cdot x = 0`.
    """

    def __init__(self, normal, ambient_dimension=None):
        normal = np.asarray(normal, dtype=float)
        nvars = len(normal)
        coeffs = np.zeros([2] * nvars, dtype=np.complex128)
        for i, v in enumerate(normal):
            idx = tuple(1 if j == i else 0 for j in range(nvars))
            coeffs[idx] = complex(v)
        self.coeffs = coeffs
        self.degree = 1
        self.dimension = nvars
        Variety.__init__(self, ambient_dimension=nvars - 1, is_projective=True)
        self.normal = normal / np.linalg.norm(normal)
        self.nonzero = np.where(np.abs(normal) > 1e-10)[0]
        self._setup_basis()

    def _setup_basis(self):
        """Build a basis for the hyperplane :math:`n \\cdot x = 0` spanning
        its orthogonal complement."""
        n = len(self.normal)
        ndim = n - 1
        basis = np.zeros((ndim, n))
        row = 0
        nonzero = sorted(self.nonzero)
        for k in nonzero:
            for i in nonzero:
                if i == k:
                    continue
                p = np.zeros(n)
                p[k] = -1.0
                p[i] = self.normal[i] / self.normal[k]
                basis[row] = p
                row += 1
                if row >= ndim:
                    break
            if row >= ndim:
                break
        self.basis = basis[:ndim]

    def points(self):
        """Return a set of points lying on the hyperplane (one per non-zero entry pair)."""
        pts = []
        for k in self.nonzero:
            for i in self.nonzero:
                if i == k:
                    continue
                p = np.zeros(len(self.normal))
                p[k] = -1.0
                p[i] = self.normal[i] / self.normal[k]
                pts.append(p)
        return np.array(pts)

    @classmethod
    def from_normal(cls, normal):
        """Create a Hyperplane directly from a normal vector."""
        return cls(normal)

    @property
    def intrinsic_dimension(self):
        """The intrinsic dimension of the hyperplane is ``ambient - 1``."""
        return self.ambient_dimension - 1
