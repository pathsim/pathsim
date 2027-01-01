########################################################################################
##
##                               ANDERSON ACCELERATION 
##                                (optim/anderson.py)
##
########################################################################################

# IMPORTS ==============================================================================

import numpy as np
import warnings

from collections import deque

import scipy.sparse as sp

from scipy.linalg import lu_factor, lu_solve, LinAlgWarning
from scipy.sparse.linalg import splu

from .numerical import num_jac
from .jacobian import NewtonOperator

from .._constants import (
    TOLERANCE,
    OPT_RESTART,
    OPT_HISTORY,
    SOL_TOLERANCE_FPI,
    SOL_TOLERANCE_FPI_REL,
    SOL_ITERATIONS_MAX
    )


# HELPERS ==============================================================================

def _factorize(A):
    """LU factorization of the Newton matrix, or 'None' if it is singular.

    The Newton matrix is structurally singular whenever a state's derivative
    does not depend on that state. A 'PID' is the canonical case: its integrator
    state has ``dx/dt = u``, so the corresponding row of the Jacobian is zero.
    The same holds for any block whose dynamics are a pure quadrature.

    'scipy.linalg.lu_factor' does not raise on a singular matrix, it emits a
    'LinAlgWarning' and leaves a zero pivot behind, after which 'lu_solve'
    returns 'inf'/'nan'. Those propagate silently into the block state and only
    surface many iterations later, in a different place, as an SVD failure
    inside the anderson least squares. Detecting it here keeps the failure where
    its cause is.

    Parameters
    ----------
    A : np.ndarray
        Newton matrix

    Returns
    -------
    lu : tuple, None
        factorization for 'lu_solve', or 'None' if 'A' is singular
    """
    if A.size == 0:
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LinAlgWarning)
        _lu, _piv = lu_factor(A)

    #a zero pivot on the diagonal of 'U' means singular, scaled to the matrix
    _scale = np.max(np.abs(A))
    if _scale == 0.0:
        return None
    if np.min(np.abs(np.diag(_lu))) <= np.finfo(float).eps * _scale * len(A):
        return None

    return _lu, _piv


def _factorize_sparse(A):
    """Sparse LU factorization of the Newton matrix, or 'None' if it is singular.

    Sparse counterpart of '_factorize', with the same singularity criterion
    (a vanishing pivot on the diagonal of 'U' relative to the matrix scale).

    Parameters
    ----------
    A : scipy.sparse.csc_array
        Newton matrix

    Returns
    -------
    lu : scipy.sparse.linalg.SuperLU, None
        factorization with a 'solve' method, or 'None' if 'A' is singular
    """
    n = A.shape[0]
    if n == 0 or A.nnz == 0:
        return None

    try:
        _lu = splu(A)
    except RuntimeError:
        #SuperLU raises on an exactly singular matrix
        return None

    _scale = np.max(np.abs(A.data))
    _piv = np.abs(_lu.U.diagonal())
    if not np.all(np.isfinite(_piv)) or np.min(_piv) <= np.finfo(float).eps * _scale * n:
        return None

    return _lu


def _singular_step(A, res):
    """Newton correction for a singular Newton matrix.

    Newton is only defined on the range of 'A'. There the pseudo-inverse gives
    the usual correction; on the null space the residual carries no information
    about the state, so there is no correction to make and the entry is left to
    the outer iteration.

    Substituting a plain fixed-point step 'x <- g' on the null space was tried
    and is worse: on a closed loop it injects the full residual every sweep and
    the iteration diverges rather than stalling.

    Parameters
    ----------
    A : np.ndarray
        singular Newton matrix
    res : np.ndarray
        fixed-point residual 'g - x'

    Returns
    -------
    dx : np.ndarray
        correction, subtracted from the current iterate
    rest : np.ndarray
        part of the residual outside the range of 'A', which the correction
        does not reduce
    """
    _U, _s, _Vt = np.linalg.svd(A)
    _tol = np.finfo(float).eps * (_s[0] if _s.size else 0.0) * len(A)
    _ok = _s > _tol

    #pseudo-inverse on the range of 'A'
    _inv = np.where(_ok, 1.0 / np.where(_ok, _s, 1.0), 0.0)
    _r = _U.T @ res
    _dx = _Vt.T @ (_inv * _r)

    return _dx, _U @ np.where(_ok, 0.0, _r)


# CLASS ================================================================================

class Anderson:
    """Anderson acceleration for fixed-point iteration.

    Solves nonlinear equations in fixed-point form :math:`x = g(x)` by
    computing the next iterate as a linear combination of previous iterates
    whose coefficients minimise the least-squares residual.

    .. math::

        x_{k+1} = \\sum_{i=0}^{m_k} \\alpha_i^{(k)}\\, g(x_{k-m_k+i})
        \\quad\\text{with}\\quad
        \\alpha^{(k)} = \\arg\\min \\bigl\\|\\sum_i \\alpha_i\\, r_{k-m_k+i}\\bigr\\|

    where :math:`r_k = g(x_k) - x_k` and :math:`m_k \\le m` is the current
    buffer depth.

    In PathSim this class is the inner fixed-point solver used by the
    simulation engine to resolve algebraic loops (cycles in the block
    diagram). Each loop-closing ``ConnectionBooster`` owns an ``Anderson``
    instance that accelerates convergence of the fixed-point iteration
    over the loop. The buffer depth ``m`` controls how many previous
    iterates are retained; larger values improve convergence on difficult
    loops at the cost of a small least-squares solve per iteration.

    Parameters
    ----------
    m : int
        buffer depth (number of stored iterates)
    restart : bool
        if True, clear the buffer once it reaches depth ``m``
    tolerance_abs : float
        absolute tolerance on the fixed-point residual
    tolerance_rel : float
        tolerance on the fixed-point residual relative to the iterate

    Note
    ----
    The residual :math:`r = g(x) - x` is returned relative to its tolerance,
    :math:`\\max_i |r_i| / (\\epsilon_{abs} + \\epsilon_{rel} |x_i|)`, in the
    same form as the step size control of the adaptive solvers. The
    iteration has converged when this error is at most 1.

    References
    ----------
    .. [1] Anderson, D. G. (1965). "Iterative Procedures for Nonlinear
           Integral Equations". Journal of the ACM, 12(4), 547--560.
           :doi:`10.1145/321296.321305`
    .. [2] Walker, H. F., & Ni, P. (2011). "Anderson Acceleration for
           Fixed-Point Iterations". SIAM Journal on Numerical Analysis,
           49(4), 1715--1735. :doi:`10.1137/10078356X`
    """

    def __init__(self, m=OPT_HISTORY, restart=OPT_RESTART,
                 tolerance_abs=SOL_TOLERANCE_FPI, tolerance_rel=SOL_TOLERANCE_FPI_REL):

        #length of buffer for next estimate
        self.m = m

        #tolerances on the fixed-point residual
        self.tolerance_abs = tolerance_abs
        self.tolerance_rel = tolerance_rel

        #restart after buffer length is reached?
        self.restart = restart

        #rolling difference buffers
        self.dx_buffer = deque(maxlen=self.m)
        self.dr_buffer = deque(maxlen=self.m)

        #prvious values
        self.x_prev = None
        self.r_prev = None


    def __bool__(self):
        return True


    def __len__(self):
        return len(self.dx_buffer[0]) if self.dx_buffer else 0


    def error(self, x, res):
        """Deviation 'res' of the iterate 'x' from the fixed point relative
        to its tolerance, converged at 1 or less.

        Parameters
        ----------
        x : array
            iterate
        res : array
            fixed-point residual at 'x', or the Newton correction of 'x'
            (see 'NewtonAnderson')

        Returns
        -------
        err : float
            largest deviation relative to its tolerance
        """
        scale = self.tolerance_abs + self.tolerance_rel * np.abs(x)
        return float(np.max(np.abs(res) / scale))


    def solve(self, func, x0, iterations_max=100):
        """Solve the function 'func' with initial 
        value 'x0' up to the tolerances of the accelerator.

        Note
        ----
        This method is for testing purposes only and 
        not used in the simulation loop.
        
        Parameters
        ----------
        func : callable
            function to solve
        x0 : numeric
            starting value for solution
        iterations_max : int
            maximum number of solver iterations

        Returns
        -------
        x : numeric
            solution
        res : float
            residual relative to its tolerance
        i : int
            iteration count
        """

        _x = x0.copy()
        for i in range(iterations_max):
            _x, _res = self.step(_x, func(_x)+_x)
            if _res <= 1.0:
                return _x, _res, i

        raise RuntimeError(f"did not converge in {iterations_max} steps")


    def reset(self):
        """reset the anderson accelerator"""

        #clear difference buffers
        self.dx_buffer.clear()
        self.dr_buffer.clear()

        #clear previous values
        self.x_prev = None
        self.r_prev = None


    def step(self, x, g, beta=1.0):
        """Perform one iteration on the fixed-point solution.

        The update mixes the iterates and, weighted with 'beta', the residual
        directions outside the history (Walker--Ni). With 'beta=1' this is the
        type II update on the function values, 'beta=0' only mixes the iterates.

        Parameters
        ----------
        x : float, array
            current solution
        g : float, array
            current evaluation of g(x)
        beta : float
            mixing of the residual into the update

        Returns
        -------
        x : float, array
            new solution
        res : float
            fixed-point residual relative to its tolerance, see 'error'
        """

        #make numeric if value
        _x = np.asarray(x).flatten()
        _g = np.asarray(g).flatten()

        #residual (this gets minimized)
        _res = _g - _x

        #update without history, the regular fixed-point update for 'beta=1'
        #and the iterate itself for 'beta=0'
        _plain = _x + beta * _res

        #fallback to regular fpi if 'm == 0'
        if self.m == 0:
            return _plain, self.error(_x, _res)
    
        #if no buffer, update without history
        if self.x_prev is None:

            #save values for next iteration
            self.x_prev = _x
            self.r_prev = _res

            return _plain, self.error(_x, _res)

        #append to difference buffer
        self.dx_buffer.append(_x - self.x_prev)
        self.dr_buffer.append(_res - self.r_prev)
        
        #save values for next iteration
        self.x_prev = _x
        self.r_prev = _res

        #if buffer size 'm' reached, restart
        if self.restart and len(self.dx_buffer) >= self.m:
            self.reset()
            return _plain, self.error(_x, _res)

        #get difference matrices 
        dX = np.vstack(self.dx_buffer)
        dR = np.vstack(self.dr_buffer)

        #exit for scalar values (size-1 arrays after flatten)
        if _res.size == 1:

            #flatten to 1D for dot products
            dR_flat = dR.flatten()
            dX_flat = dX.flatten()

            #delta squared norm
            dR2 = np.dot(dR_flat, dR_flat)

            #catch division by zero
            if dR2 <= TOLERANCE:
                return _plain, self.error(_x, _res)

            #new solution and residual
            return _x - _res[0] * np.dot(dR_flat, dX_flat) / dR2, self.error(_x, _res)

        #compute coefficients from least squares problem
        C, *_ = np.linalg.lstsq(dR.T, _res, rcond=None)

        #mix the iterates and the residual directions outside the history
        return _x - C @ dX + beta * (_res - C @ dR), self.error(_x, _res)



class NewtonAnderson(Anderson):
    """Hybrid Newton--Anderson fixed-point solver.

    Extends :class:`Anderson` by prepending a Newton step when a Jacobian
    of :math:`g` is available.  The Newton step

    .. math::

        \\tilde{x} = x - (J_g - I)^{-1}\\,(g(x) - x)

    provides a quadratically convergent initial correction; the subsequent
    Anderson mixing step then stabilises the iteration and damps
    oscillations.

    In PathSim this solver is used inside every implicit ODE integration
    engine (BDF, DIRK, ESDIRK).  When a block provides a local Jacobian
    (e.g. ``ODE`` or ``LTI`` blocks), the Newton pre-step yields much
    faster convergence of the implicit update equation, reducing the
    number of fixed-point iterations per timestep.  Without a Jacobian the
    solver falls back to pure Anderson acceleration.

    The Jacobian can be a dense array, a ``scipy.sparse`` array or matrix (the Newton
    matrix then stays sparse and is factorized with a cached sparse LU) or a
    :class:`.NewtonOperator`, a matrix-free Jacobian that solves its own Newton
    system, which is meant for blocks whose Jacobian is dense but cheap to
    apply, such as the Schur complement of a large sparse system.

    Note
    ----
    With a Jacobian, the error of an iteration is the Newton correction
    :math:`(J_g - I)^{-1} (g(x) - x)` relative to the tolerance, see 'error'.
    It is the deviation of the iterate from the solution of the linearized
    equation, in the units of the state. The residual :math:`g(x) - x` is this
    deviation times the Newton matrix, and its rounding error is of the order
    of the machine precision times the terms that form 'g'. For a stiff
    equation, for example a state that is the small difference of two large
    opposing flows, this rounding error can exceed the tolerance at an iterate
    that is converged to machine precision, while the Newton correction does
    not. Where the Newton matrix is singular there is no correction, and the
    residual is measured there.

    References
    ----------
    .. [1] Anderson, D. G. (1965). "Iterative Procedures for Nonlinear
           Integral Equations". Journal of the ACM, 12(4), 547--560.
           :doi:`10.1145/321296.321305`
    .. [2] Walker, H. F., & Ni, P. (2011). "Anderson Acceleration for
           Fixed-Point Iterations". SIAM Journal on Numerical Analysis,
           49(4), 1715--1735. :doi:`10.1137/10078356X`
    """

    def __init__(self, m=OPT_HISTORY, restart=OPT_RESTART,
                 tolerance_abs=SOL_TOLERANCE_FPI, tolerance_rel=SOL_TOLERANCE_FPI_REL):
        super().__init__(m, restart, tolerance_abs, tolerance_rel)

        #cached LU factorization of the Newton matrix and the matrix it
        #factorizes, reused across iterations / stages while it is unchanged
        self._lu = None
        self._A = None


    def reset(self):
        """Reset the anderson accelerator and the cached Newton factorization"""
        super().reset()
        self._lu = None
        self._A = None


    def solve(self, func, x0, jac=None, iterations_max=100):
        """Solve the function 'func' with initial value 
        'x0' up to the tolerances of the accelerator.

        Parameters
        ----------
        func : callable
            function to solve
        x0 : numeric
            starting value for solution
        jac : callable
            jacobian of 'func'
        iterations_max : int
            maximum number of solver iterations

        Note
        ----
        This method is for testing purposes only and 
        not used in the simulation loop.

        Returns
        -------
        x : numeric
            solution
        res : float
            residual relative to its tolerance
        i : int
            iteration count
        """

        _x = x0.copy()
        for i in range(iterations_max):
            _x, _res = self.step(_x, func(_x)+_x, None if jac is None else jac(_x))
            if _res <= 1.0:
                return _x, _res, i

        raise RuntimeError(f"did not converge in {iterations_max} steps")


    def _newton(self, x, g, jac):
        """Newton step on solution, where 'f=g-x' is the 
        residual and 'jac' is the jacobian of 'g'.

        Parameters
        ----------
        x : float, array
            current solution
        g : float, array
            current evaluation of g(x)
        jac : array
            evaluation of jacobian of 'g'

        Returns
        -------
        x : float, array
            new solution
        res : float
            Newton correction relative to its tolerance, see 'NewtonAnderson'
        """

        #preprocess formats
        _x = np.asarray(x).flatten()
        _g = np.asarray(g).flatten()

        #compute residual
        _res = _g - _x

        #matrix-free jacobian that solves its own newton system
        if isinstance(jac, NewtonOperator):
            _dx = jac.newton_solve(_res)
            return _x - _dx, self.error(_x, _dx)

        #sparse jacobian, sparse newton matrix with cached sparse factorization
        if sp.issparse(jac):
            return self._newton_sparse(_x, _res, jac)

        _jac = np.asarray(jac)

        #early exit for scalar or purely vectorial values
        if _res.size == 1 or np.ndim(_jac) == 1:

            _den = np.broadcast_to(
                np.atleast_1d(np.asarray(_jac, dtype=float).flatten() - 1.0),
                _res.shape
                )

            #a vanishing denominator is the scalar face of a singular Newton
            #matrix: the residual does not depend on the state in that
            #direction, so there is no Newton correction to make. An 'Integrator'
            #hits this exactly ('dx/dt = u', Jacobian 0), and so does any block
            #whose Jacobian passes through zero, e.g. 'dx/dt = -x**2 + u' at
            #'x = 0'. Dividing anyway yields inf/nan which propagates through the
            #connections into other blocks and only surfaces much later as an SVD
            #failure inside the anderson least squares. Leave those entries to
            #the anderson step, which is what drives them through the system,
            #and measure the residual there, see '_singular_step'.
            _ok = np.abs(_den) > np.finfo(float).eps
            _dx = np.where(_ok, _res / np.where(_ok, _den, 1.0), 0.0)

            return _x - _dx, self.error(_x, np.where(_ok, _dx, _res))

        #vectorial values (newton raphson), Newton matrix 'jac - I'
        _A = _jac - np.eye(len(_res))

        #reuse the cached factorization while the Newton matrix is unchanged
        #(constant jacobian across iterations / stages), refactor otherwise
        if self._A is None or sp.issparse(self._A) or _A.shape != self._A.shape \
            or not np.array_equal(_A, self._A):
            self._A, self._lu = _A.copy(), _factorize(_A)

        #singular Newton matrix -> pseudo-inverse where Newton is defined,
        #the residual is measured where it is not
        if self._lu is None:
            _dx, _rest = _singular_step(_A, _res)
            return _x - _dx, max(self.error(_x, _dx), self.error(_x, _rest))

        _dx = lu_solve(self._lu, _res)
        return _x - _dx, self.error(_x, _dx)


    def _newton_sparse(self, _x, _res, jac):
        """Newton step with a sparse jacobian. The Newton matrix 'jac - I'
        stays sparse and is factorized with a sparse LU, which is cached
        while the matrix is unchanged, like in the dense case.

        Parameters
        ----------
        _x : np.ndarray
            current solution (flat)
        _res : np.ndarray
            fixed-point residual 'g - x' (flat)
        jac : scipy.sparse array or matrix
            evaluation of jacobian of 'g'

        Returns
        -------
        x : np.ndarray
            new solution
        res : float
            Newton correction relative to its tolerance, see 'NewtonAnderson'
        """
        _n = len(_res)
        _I = sp.dia_array((np.ones((1, _n)), [0]), shape=(_n, _n))
        _A = (sp.csc_array(jac) - _I).tocsc()

        #reuse the cached factorization while the Newton matrix is unchanged
        if self._A is None or not sp.issparse(self._A) or _A.shape != self._A.shape \
            or (self._A != _A).nnz:
            self._A, self._lu = _A.copy(), _factorize_sparse(_A)

        #singular Newton matrix -> dense pseudo-inverse fallback (small systems only)
        if self._lu is None:
            _dx, _rest = _singular_step(_A.toarray(), _res)
            return _x - _dx, max(self.error(_x, _dx), self.error(_x, _rest))

        _dx = self._lu.solve(_res)
        return _x - _dx, self.error(_x, _dx)


    def step(self, x, g, jac=None):
        """Perform one iteration on the fixed-point solution. 
        
        If the jacobian of g 'jac' is provided, a newton step 
        is performed previous to anderson acceleration.
            
        Parameters
        ----------
        x : float, array
            current solution
        g : float, array
            current evaluation of g(x)
        jac : array
            evaluation of jacobian of 'g'

        Returns
        -------
        x : float, array
            new solution
        res : float
            Newton correction relative to its tolerance, or the fixed-point
            residual without 'jac', see 'NewtonAnderson'
        """

        #newton step if jacobian available
        if jac is None: 

            #regular anderson step with residual
            return super().step(x, g)
        else: 
            #newton step with residual
            _x, res_norm = self._newton(x, g, jac)

            #anderson step on the newton iterate, 'g' belongs to the previous
            #iterate, so only the iterates are mixed
            y, _ = super().step(_x, g, beta=0.0)

            return y, res_norm



# ROOT SOLVING ========================================================================

def _inf_norm(residual, x):
    """Infinity norm of the residual at 'x'."""
    return np.linalg.norm(np.atleast_1d(residual(x)), np.inf)


def solve_root(opt, residual, x0, jac=None,
               tolerance=SOL_TOLERANCE_FPI, iterations_max=SOL_ITERATIONS_MAX,
               line_search_max=20):
    """Solve the square nonlinear system :math:`F(x) = 0` by Anderson accelerated
    damped Newton iteration.

    Each iteration takes a Newton direction :math:`\\Delta x = J^{-1} F`,
    damps it with a backtracking line search on the residual norm so the step
    stays in the basin of the current root, and then accelerates the resulting
    iterate with the Anderson optimizer

    .. math::

        \\tilde{x}_{k+1} = x_k - \\alpha_k J^{-1} F(x_k), \\qquad
        x_{k+1} = \\mathrm{Anderson}(x_k, \\tilde{x}_{k+1})


    The Anderson step is applied to the (damped) Newton iterate rather than to
    the raw fixed-point map :math:`x + F(x)`, so the first iterate is already a
    proper Newton step and cold starts do not jump out of the root's basin. The
    accelerated iterate is kept only if it does not increase the residual,
    otherwise the plain Newton iterate is used, which makes the acceleration
    safe. The optimizer instance is the same Newton-Anderson type the implicit
    engines use, so the algebraic solves stay consistent with the solver stack.

    The optimizer is reset before the iteration; the initial value doubles as
    the warm-start.

    Parameters
    ----------
    opt : Anderson | NewtonAnderson
        Anderson optimizer instance used to accelerate the Newton iterates
    residual : callable
        residual function 'F(x)' of the square system
    x0 : float, array[float]
        initial value / warm-start for the solution
    jac : callable, None
        optional analytical Jacobian of 'residual', central finite differences
        are used as a fallback if 'None'
    tolerance : float
        convergence tolerance on the residual norm
    iterations_max : int
        maximum number of iterations
    line_search_max : int
        maximum number of backtracking line search steps per iteration

    Returns
    -------
    x : array[float]
        converged solution
    res : float
        residual norm at the last iteration
    iterations : int
        number of iterations used
    """

    #fresh optimizer state for this solve
    opt.reset()

    #working solution as a flat float array (warm-start from 'x0')
    _x = np.atleast_1d(x0).astype(float)
    _res, i = _inf_norm(residual, _x), 0

    for i in range(iterations_max):

        #converged -> early exit
        if _res < tolerance:
            break

        #newton direction (least squares fallback if the jacobian is singular)
        _F = np.atleast_1d(residual(_x))
        _J = np.atleast_2d(jac(_x) if jac is not None else num_jac(residual, _x))
        try:
            _dx = np.linalg.solve(_J, _F)
        except np.linalg.LinAlgError:
            _dx, *_ = np.linalg.lstsq(_J, _F, rcond=None)

        #backtracking line search keeps the step in the basin of the root
        _a, _xn, _rn = 1.0, _x - _dx, _inf_norm(residual, _x - _dx)
        for _ in range(line_search_max):
            _cand = _x - _a * _dx
            _rc = _inf_norm(residual, _cand)
            if _rc < (1.0 - 1e-4 * _a) * _res:
                _xn, _rn = _cand, _rc
                break
            _a *= 0.5

        #anderson acceleration of the damped newton iterate, kept only if it
        #does not increase the residual (safeguard against overshoot)
        _xa = np.atleast_1d(opt.step(_x, _xn)[0]).flatten()
        if _inf_norm(residual, _xa) <= _rn:
            _x, _res = _xa, _inf_norm(residual, _xa)
        else:
            _x, _res = _xn, _rn

    return _x, _res, i
