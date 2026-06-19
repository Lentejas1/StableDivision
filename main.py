import itertools
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

def _tokenize(expr: str):
    """Convert an expression string into a list of tokens."""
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
            # x_n  (e.g. x_0, x_15)
            if (j < len(expr) and expr[j] == '_' and j + 1 < len(expr)
                    and expr[j + 1].isdigit()):
                k = j + 1
                while k < len(expr) and expr[k].isdigit():
                    k += 1
                tokens.append(('VARIABLE', expr[i:k]))
                i = k
            # xi  (e.g. x0, x15) — no underscore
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
    return {tuple([0] * dim): complex(val)}


def _sparse_variable(dim, idx):
    exp = [0] * dim
    exp[idx] = 1
    return {tuple(exp): 1.0}


def _sparse_add(a, b):
    result = a.copy()
    for key, val in b.items():
        new_val = result.get(key, 0.0) + val
        if new_val == 0.0:
            result.pop(key, None)
        else:
            result[key] = new_val
    return result


def _sparse_sub(a, b):
    result = a.copy()
    for key, val in b.items():
        new_val = result.get(key, 0.0) - val
        if new_val == 0.0:
            result.pop(key, None)
        else:
            result[key] = new_val
    return result


def _sparse_neg(a):
    return {k: -v for k, v in a.items()}


def _sparse_mul(a, b):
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
    """Parse an algebraic expression into a coefficient tensor."""
    tokens = _tokenize(expression)
    pos = 0

    var_set = set(t[1] for t in tokens if t[0] == 'VARIABLE')

    def _var_idx(name: str) -> int:
        if name.startswith('x_') and name[2:].isdigit():
            return int(name[2:])
        if name.startswith('x') and name[1:].isdigit():
            return int(name[1:])
        raise ValueError(f"Only x_i or xi variables are supported, got '{name}'")

    # Fix: Ensure x_0 is implicitly accounted for by mapping max index.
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
        origin = tuple([0] * dim)
        for key in sp:
            if key != origin: return False
        return True

    def get_constant(sp):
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
                if not is_constant(rhs): raise ValueError("Division only supported by constant divisor")
                const = get_constant(rhs)
                if const == 0: raise ValueError("Division by zero")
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
            if not is_constant(exp_coeffs): raise ValueError("Exponent must be a constant integer")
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
            if idx is None: raise ValueError(f"Unexpected variable '{name}'")
            return _sparse_variable(dim, idx)
        elif tok[0] == 'LPAREN':
            result = parse_expression()
            consume('RPAREN')
            return result
        else:
            raise ValueError(f"Unexpected token: {tok}")

    result = parse_expression()
    if peek()[0] != 'EOF': raise ValueError("Unexpected tokens after expression")
    return _sparse_to_dense(result)


class Tensor:
    def __init__(self, tensor):
        self.tensor = np.asarray(tensor, dtype=np.complex128)
        self.order = 0 if self.tensor.ndim == 0 else self.tensor.ndim
        self.nvars = self.tensor.shape[0] if self.order > 0 else 0

    @property
    def dimension(self):
        return self.nvars

    @property
    def space_dimension(self):
        return self.nvars ** max(self.order, 1)

    def evaluate(self, point):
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
        return np.sqrt(np.sum(np.abs(self.tensor) ** 2))

    def to_polynomial(self):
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

    def __add__(self, other):
        if not isinstance(other, Tensor):
            raise TypeError("Can only add another Tensor")
        if self.tensor.shape != other.tensor.shape:
            raise ValueError("Tensors must have the same shape to be added")
        return Tensor(self.tensor + other.tensor)

    def __sub__(self, other):
        if not isinstance(other, Tensor):
            raise TypeError("Can only subtract another Tensor")
        if self.tensor.shape != other.tensor.shape:
            raise ValueError("Tensors must have the same shape to be subtracted")
        return Tensor(self.tensor - other.tensor)

    @classmethod
    def from_mat(cls, filename, key):
        """Load a Tensor from a .mat file.

        Parameters
        ----------
        filename : str
            Path to the .mat file.
        key : str
            Variable name inside the .mat file (e.g. 'Tdesc', 'Tfact', 'Tind').
        """
        import scipy.io
        data = scipy.io.loadmat(filename)
        return cls(data[key])

    def __mul__(self, other):
        if isinstance(other, Hyperplane):
            t = self.tensor
            n = other.normal.astype(np.complex128)

            if self.order == 0:
                return Tensor(t * n)

            new_order = self.order + 1
            p_unsym = np.tensordot(t, n, axes=0)

            p_sym = np.zeros([self.nvars] * new_order, dtype=np.complex128)
            for p in set(itertools.permutations(range(new_order))):
                p_sym += np.transpose(p_unsym, p)

            return Tensor(p_sym)
        return NotImplemented

class Polynomial:
    r"""A multivariate polynomial represented as a coefficient tensor."""

    def __init__(self, expression: str):
        self.coeffs = _parser(expression)
        self.degree = self.coeffs.shape[0] - 1
        self.dimension = self.coeffs.ndim

    @classmethod
    def from_coeffs(cls, coeffs):
        """Create a Polynomial from a coefficient tensor directly.

        The tensor shape must be (deg+1,)*nvars where entry [e0,e1,...]
        gives the coefficient of x_0^e0 * x_1^e1 * ...
        """
        p = object.__new__(cls)
        p.coeffs = np.asarray(coeffs, dtype=np.complex128)
        p.degree = p.coeffs.shape[0] - 1
        p.dimension = p.coeffs.ndim
        return p

    def evaluate(self, point):
        """Evaluate at one point (1D) or multiple points (2D)."""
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

    def l2_norm(self, points):
        w = self.evaluate(points)
        return np.real(np.vdot(w, w))

    def find_minimizing_hyperplane(self, n_iter=500, lr=0.05, n_samples=50,
                                   seed=None, tol=1e-3, return_history=False):
        """SGD to find the hyperplane normal that minimises self.l2_norm().

        If return_history=True, returns (normal, loss_history) where loss_history
        is a list of loss values per iteration.
        """
        dim = self.dimension
        rng = np.random.default_rng(seed)
        n = rng.standard_normal(dim)
        n /= np.linalg.norm(n)
        eps = 1e-6
        history = []

        best_n = n.copy()
        best_loss = float('inf')

        for it in range(n_iter):
            v = rng.standard_normal((n_samples, dim))
            pts = v - np.outer(v @ n, n)

            loss = np.mean(np.abs(self.evaluate(pts)) ** 2)
            history.append(loss)

            if loss < best_loss:
                best_loss = loss
                best_n = n.copy()

            grad = np.zeros(dim)
            for i in range(dim):
                np_ = n.copy()
                np_[i] += eps
                np_ /= np.linalg.norm(np_)
                pts_ = v - np.outer(v @ np_, np_)
                loss_ = np.mean(np.abs(self.evaluate(pts_)) ** 2)
                grad[i] = (loss_ - loss) / eps

            gnorm = np.linalg.norm(grad)
            if gnorm > 0:
                n -= lr * grad / gnorm
            n /= np.linalg.norm(n)

        n = best_n

        # zero out negligible components (near-zero due to convergence noise)
        abs_n = np.abs(n)
        n[abs_n < tol * abs_n.max()] = 0.0
        n_norm = np.linalg.norm(n)
        if n_norm > 0:
            n /= n_norm

        if return_history:
            return n, history
        return n

    @classmethod
    def from_sparse(cls, sparse, degree, dimension):
        """
        Crea una instancia de Polynomial a partir de un
        diccionario de monomios activos {tupla_exponentes: coeficiente}.
        """
        shape = tuple([degree + 1] * dimension)
        dense_coeffs = np.zeros(shape, dtype=np.complex128)
        for key, val in sparse.items():
            dense_coeffs[key] = val
        return cls.from_coeffs(dense_coeffs)

    def generate_F_basis(self, s_hyperplane):
        """
        Genera la base del subespacio vectorial F (múltiplos de grado d de s)
        usando un enfoque sparse (diccionario).
        """
        d = self.degree  # 'p' ahora es 'self'
        n = self.dimension
        basis_F = []

        # El grado de los monomios que multiplican a 's' debe ser d - 1
        deg_monomial = d - 1

        # Iteramos solo sobre las combinaciones homogéneas válidas
        for combo in itertools.combinations_with_replacement(range(n), deg_monomial):
            # 1. Construir la tupla de exponentes alpha para el monomio
            alpha = [0] * n
            for var_idx in combo:
                alpha[var_idx] += 1

            # 2. Diccionario sparse para este vector de la base: {tupla_exponentes: coeff}
            sparse_coeffs = {}

            # 3. Multiplicar s (hiperplano) por el monomio x^alpha
            # Asumimos que s_hyperplane tiene un atributo (.normal o .coeffs) con sus n coeficientes
            for i in range(n):
                c_i = s_hyperplane.normal[i]
                if c_i == 0.0:
                    continue

                # Desplazar el exponente de la variable x_i en +1
                new_alpha = list(alpha)
                new_alpha[i] += 1

                # Guardar en nuestro mapa sparse
                sparse_coeffs[tuple(new_alpha)] = c_i

            # 4. Instanciar el elemento de la base usando tu constructor sparse
            # Cambia 'from_sparse' por el nombre exacto de tu método constructor
            basis_element = Polynomial.from_sparse(sparse_coeffs, degree=d, dimension=n)
            basis_F.append(basis_element)

        return basis_F

    def orthogonal_projection(self, s_hyperplane):
        """
        Calcula la proyección ortogonal (p_tilde) de self sobre el subespacio F,
        retornando el cociente (w) y el residuo usando operaciones de polinomios puros.
        """
        import math
        d = self.degree
        n = self.dimension
        deg_monomial = d - 1

        # 1. Mapear la lista ordenada de monomios generadores de grado d-1
        monomial_exponents = []
        for combo in itertools.combinations_with_replacement(range(n), deg_monomial):
            alpha = [0] * n
            for var_idx in combo:
                alpha[var_idx] += 1
            monomial_exponents.append(tuple(alpha))

        # 2. Obtener la base de F (que ya devuelve objetos Polynomial gracias a tu generate_F_basis)
        basis_F = self.generate_F_basis(s_hyperplane)
        K = len(basis_F)

        # 3. Producto apolar puro de polinomios (Intersección de monomios activos)
        def apolar_inner_product(p1, p2):
            val = 0.0 + 0j
            deg = p1.degree

            # Extraemos únicamente las coordenadas de los monomios reales de cada polinomio
            nz1 = set(zip(*np.nonzero(p1.coeffs)))
            nz2 = set(zip(*np.nonzero(p2.coeffs)))

            # Intersección algebraica: solo operamos con los monomios que existen en ambos
            common_monomials = nz1.intersection(nz2)

            for idx in common_monomials:
                c_p = p1.coeffs[idx]
                c_q = p2.coeffs[idx]

                # Peso combinatorio del monomio (alpha! / d!)
                fact_prod = math.prod(math.factorial(e) for e in idx)
                weight = fact_prod / math.factorial(deg)
                val += weight * c_p * np.conjugate(c_q)
            return val

        # 4. Construir el sistema lineal de coeficientes polinómicos
        G = np.zeros((K, K), dtype=np.complex128)
        b = np.zeros(K, dtype=np.complex128)

        for i in range(K):
            b[i] = apolar_inner_product(self, basis_F[i])
            for j in range(K):
                G[i, j] = apolar_inner_product(basis_F[j], basis_F[i])

        # 5. Resolver la combinación lineal c
        c = np.linalg.solve(G, b)

        # 6. Reconstruir el polinomio cociente 'w' (grado d-1) monomio a monomio
        w_sparse = {}
        for j in range(K):
            if np.abs(c[j]) > 1e-12:  # Tolerancia para descartar residuos numéricos
                w_sparse[monomial_exponents[j]] = c[j]
        w = Polynomial.from_sparse(w_sparse, degree=deg_monomial, dimension=n)

        # 7. Reconstruir el polinomio proyección p_tilde (grado d)
        p_tilde_coeffs = np.zeros_like(self.coeffs)
        for j in range(K):
            p_tilde_coeffs += c[j] * basis_F[j].coeffs
        p_tilde = Polynomial.from_coeffs(p_tilde_coeffs)

        # 8. Obtener el polinomio residuo restando coeficientes directamente
        residuo = Polynomial.from_coeffs(self.coeffs - p_tilde_coeffs)

        return w, p_tilde, residuo

    @staticmethod
    def _clean_coeffs(coeffs, tol=1e-10):
        """Zero out coefficients with |·| < tol and trim total-degree violating entries."""
        c = coeffs.copy()
        c[np.abs(c) < tol] = 0.0
        deg_max = c.shape[0] - 1
        for idx in np.ndindex(c.shape):
            if sum(idx) > deg_max:
                c[idx] = 0.0
        return c

    @staticmethod
    def _linear_division(poly, normal):
        """Divide polynomial P by linear form L = normal·x via least squares.

        Returns (Q, R) where Q is the quotient (degree deg-1) and R = P - L*Q.
        """
        nvars = poly.dimension
        deg = poly.degree
        P = poly.coeffs

        if deg < 1:
            return Polynomial.from_coeffs(np.zeros([1] * nvars)), poly

        q_deg = deg - 1
        q_shape = tuple([q_deg + 1] * nvars)
        Q = np.zeros(q_shape, dtype=np.complex128)

        # Only use P monomials of total degree <= q_deg+1 that L*Q can produce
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
        """Reconstruct the polynomial expression string from the coefficient tensor."""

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


class Hyperplane(Polynomial):
    r"""A degree-1 polynomial (hyperplane)."""

    def __init__(self, expression_or_normal, bias=0.0):
        self._is_projective = False
        if isinstance(expression_or_normal, str):
            super().__init__(expression_or_normal)
            if self.degree != 1:
                raise ValueError(f"Hyperplane must have degree 1, got {self.degree}")
            # The normal vector is now explicitly complex
            self.normal = np.array(
                [self.coeffs[tuple(1 if i == j else 0 for j in range(self.dimension))] for i in range(self.dimension)],
                dtype=np.complex128)
        else:
            normal_list = np.asarray(expression_or_normal, dtype=np.complex128)
            # bias = x_0 coefficient, normal_list = coefficients of x_1..x_n
            self.normal = np.concatenate([[complex(bias)], normal_list])
            self.dimension = len(self.normal)
            self.degree = 1
            shape = tuple([2] * self.dimension)
            self.coeffs = np.zeros(shape, dtype=np.complex128)
            for i in range(self.dimension):
                idx = tuple([1 if j == i else 0 for j in range(self.dimension)])
                self.coeffs[idx] = self.normal[i]

    @property
    def point_space_dimension(self):
        """Dimension of the Point Space where the geometric object lives (C^N)."""
        return self.dimension

    @property
    def variety_dimension(self):
        """Geometric dimension of the hyperplane itself (always N-1)."""
        return self.dimension - 1

    @property
    def parameter_space(self):
        """
        Returns the Parameter Space (where the normal vector lives).
        Before projectivizing, we have N free coefficients -> C^N
        Upon projectivizing, we fix one, leaving N-1 degrees of freedom in the projective space -> P^{N-1}(C).
        """
        if self._is_projective:
            return f"P^{self.dimension - 1}(C)"
        return f"C^{self.dimension}"

    def projectivize(self, tol=1e-8):
        """Normalizes by dividing by the first coefficient with |·| > tol.
        This removes the scale redundancy in the parameter space (Gauge Fixing).
        """
        abs_n = np.abs(self.normal)
        nz = np.flatnonzero(abs_n > tol * abs_n.max() if abs_n.max() > 0 else abs_n > tol)
        if len(nz) == 0:
            raise ValueError("Cannot projectivize: all coefficients are zero.")
        norm_factor = self.normal[nz[0]]
        self.coeffs = self.coeffs / norm_factor
        self.normal = self.normal / norm_factor
        self._is_projective = True

    def points(self, tol=1e-10):
        """Return one point on the hyperplane per non-zero normal entry,
        each with that variable set to -1 and x₀=0 when normal[0]=0."""
        n = self.dimension
        nz = np.flatnonzero(np.abs(self.normal) > tol)
        if len(nz) < 2:
            return []                     # degenerate hyperplane
        pts = []
        for i in nz:
            p = np.zeros(n, dtype=np.complex128)
            p[i] = -1
            # pick a second non-zero index to solve the equation
            k = nz[0] if nz[0] != i else nz[1]
            p[k] = self.normal[i] / self.normal[k]
            pts.append(p)
        return pts



# ---------------------------------------------------------------------------
# Main: Factor search via SGD for .mat tensors
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from mpl_toolkits.mplot3d import Axes3D

    mat_file = "mostres_pol2vars.mat"

    # Tensor key → list of known factors (label, vector)
    tensor_factors = {
        "Tdesc": [("x0 - x1 + 2x2", [1, -1, 2])],
        "Tfact": [("-x+2y+1",  [1, -1, 2]),
                  ("3x-y-2",   [-2, 3, -1]),
                  ("2x-5y+4",  [4, 2, -5])],
        "Tind":  [("~ -x+2y+1", [1, -1, 2])],
    }
    # Factors for 3D plot markers
    plot_factors = {
        "Tdesc": [[1, -1, 2]],
        "Tfact": [[1, -1, 2], [-2, 3, -1], [4, 2, -5]],
        "Tind":  [[1, -1, 2]],
    }

    eps_deg = 15
    eps_cos = np.cos(np.radians(eps_deg))
    n_runs = 100
    sgd_kw = dict(n_iter=100, lr=0.05, n_samples=30)

    fig = plt.figure(figsize=(15, 10))

    for idx, key in enumerate(["Tdesc", "Tfact", "Tind"]):
        t = Tensor.from_mat(mat_file, key)
        poly = t.to_polynomial()
        factors = tensor_factors[key]
        fvecs = plot_factors[key]

        # ---- SGD ----
        normals = []
        histories = []
        for seed in range(n_runs):
            n, hist = poly.find_minimizing_hyperplane(seed=seed, return_history=True, **sgd_kw)
            normals.append(n)
            histories.append(hist)
        normals = np.array(normals)

        # ---- classify each run ----
        min_loss_by_factor = {label: float("inf") for label, _ in factors}
        best_n_by_factor = {label: None for label, _ in factors}
        counts = {label: 0 for label, _ in factors}
        other_losses = []
        other_normals = []
        for n, hist in zip(normals, histories):
            loss = min(hist)
            matched = False
            for label, f in factors:
                f_unit = np.array(f, dtype=float)
                f_unit /= np.linalg.norm(f_unit)
                if np.abs(np.dot(n, f_unit)) >= eps_cos:
                    counts[label] += 1
                    if loss < min_loss_by_factor[label]:
                        min_loss_by_factor[label] = loss
                        best_n_by_factor[label] = n
                    matched = True
                    break
            if not matched:
                other_losses.append(loss)
                other_normals.append(n)

        # cluster "other" normals by angular proximity
        def _cluster_normals(items, eps_cos):
            """Cluster (loss, normal) pairs by angular proximity. Returns list of
            (center, losses, normals) for clusters sorted by size descending."""
            clusters = []  # each: { 'center': ndarray, 'losses': [...], 'normals': [...] }
            for loss, n in items:
                n_u = np.asarray(n, dtype=float)
                n_u /= np.linalg.norm(n_u)
                best_cos = -1.0
                best_c = None
                for c in clusters:
                    cos = np.abs(np.dot(n_u, c['center']))
                    if cos > best_cos:
                        best_cos = cos
                        best_c = c
                if best_c is not None and best_cos >= eps_cos:
                    best_c['losses'].append(loss)
                    best_c['normals'].append(n_u)
                    # update center as mean direction
                    best_c['center'] = np.mean(best_c['normals'], axis=0)
                    best_c['center'] /= np.linalg.norm(best_c['center'])
                else:
                    clusters.append({
                        'center': n_u.copy(),
                        'losses': [loss],
                        'normals': [n_u.copy()],
                    })
            clusters.sort(key=lambda c: -len(c['losses']))
            return clusters

        other_lo_items = [(l, n) for l, n in zip(other_losses, other_normals) if l < 1.0]
        other_hi_items = [(l, n) for l, n in zip(other_losses, other_normals) if l >= 1.0]
        lo_clusters = _cluster_normals(other_lo_items, eps_cos)
        hi_clusters = _cluster_normals(other_hi_items, eps_cos)

        # ---- terminal table ----
        print(f"\n{'=' * 55}")
        print(f"  {key}  (L2={t.l2_norm:.2f}, {n_runs} runs, eps={eps_deg} deg)")
        print(f"{'=' * 55}")
        print(f"  {'Factor':<30s} {'%':>6s}  {'Min loss':>10s}")
        print(f"  {'-' * 50}")
        for label, _ in factors:
            pct = 100 * counts[label] / n_runs
            ml = min_loss_by_factor[label]
            print(f"  {label:<30s} {pct:5.1f}%  {ml:10.3e}")
        def _fmt_hplane(v):
            """Format normal [n0,n1,n2] as n0 + n1*x_1 + n2*x_2."""
            terms = []
            if abs(v[0]) >= 1e-10:
                terms.append(f"{v[0]:+.3f}")
            if abs(v[1]) >= 1e-10:
                c = v[1]
                terms.append(f"{c:+.3f}*x_1" if abs(c) >= 1e-10 else "")
            if abs(v[2]) >= 1e-10:
                c = v[2]
                terms.append(f"{c:+.3f}*x_2" if abs(c) >= 1e-10 else "")
            s = "".join(terms)
            return s if s else "0"
        # low-loss clusters
        for ci, c in enumerate(lo_clusters):
            n_c = len(c['losses'])
            pct = 100 * n_c / n_runs
            if pct < 5:
                continue
            ctr = c['center']
            ml = min(c['losses'])
            print(f"  {_fmt_hplane(ctr):<35s} {pct:5.1f}%  {ml:10.3e}")
        # high-loss clusters
        for ci, c in enumerate(hi_clusters):
            n_c = len(c['losses'])
            pct = 100 * n_c / n_runs
            if pct < 5:
                continue
            ctr = c['center']
            ml = min(c['losses'])
            print(f"  {_fmt_hplane(ctr):<35s} {pct:5.1f}%  {ml:10.3e}")

        # ---- quotient & residue for best run per factor ----
        for label, fvec in factors:
            n = best_n_by_factor[label]
            if n is None:
                continue
            L = np.array(n, dtype=float)
            L /= np.linalg.norm(L)
            Q, R = Polynomial._linear_division(poly, L)
            norm_r = np.sqrt(np.sum(np.abs(R.coeffs) ** 2))
            # scale so smallest |coeff| > 0.25 becomes 1
            def _scale(p):
                c = p.coeffs
                nz = np.abs(c[(c != 0) & (np.abs(c) > 1e-12)])
                if len(nz) == 0:
                    return p
                min_c = nz.min()
                if min_c > 0.25:
                    return Polynomial.from_coeffs(c / min_c)
                return p
            Qs, Rs = _scale(Q), _scale(R)
            print(f"\n  Best '{label}'  (normal ~ [{L[0]:.4f}, {L[1]:.4f}, {L[2]:.4f}]):")
            print(f"    Quotient Q:  {Qs}")
            print(f"    Residue  R:  {Rs}    (|R| = {norm_r:.4e})")

        # ---- 3D scatter ----
        ax = fig.add_subplot(2, 3, idx + 1, projection='3d')
        ax.scatter(normals[:, 0], normals[:, 1], normals[:, 2],
                   s=5, alpha=0.4, c='blue', edgecolors='none')

        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, np.pi, 20)
        xs = np.outer(np.cos(u), np.sin(v))
        ys = np.outer(np.sin(u), np.sin(v))
        zs = np.outer(np.ones_like(u), np.cos(v))
        ax.plot_wireframe(xs, ys, zs, alpha=0.08, color='gray', rstride=2, cstride=2)

        for f in fvecs:
            fn = np.array(f, dtype=float)
            fn /= np.linalg.norm(fn)
            ax.scatter(*fn, s=80, c='red', marker='*', edgecolors='black', linewidths=0.5)
            ax.plot([0, fn[0]], [0, fn[1]], [0, fn[2]], 'r-', lw=1, alpha=0.6)

        ax.set_title(f'{key} (runs={n_runs})')
        ax.set_xlabel('n0')
        ax.set_ylabel('n1')
        ax.set_zlabel('n2')
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)
        ax.set_zlim(-1.1, 1.1)

        # ---- loss curves ----
        ax2 = fig.add_subplot(2, 3, idx + 4)
        h = np.array(histories)
        ax2.plot(np.arange(h.shape[1]), h.T, color='blue', lw=0.1, alpha=0.2)
        ax2.plot(np.arange(h.shape[1]), h.mean(axis=0), color='red', lw=2, label='mean')
        ax2.set_yscale('log')
        ax2.set_xlabel('iteration')
        ax2.set_ylabel('loss (mean|p|²)')
        ax2.set_title(f'{key} loss curves')
        ax2.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig('sgd_scatter_3d.png', dpi=150)
    plt.close()
    print(f"\n  Saved sgd_scatter_3d.png")