#########################################################################################
##
##                 CONVERGENCE ANALYSIS OF THE FIXED-POINT ITERATIONS
##                            (optim/convergence.py)
##
##       Linearized analysis of the algebraic loop solve and of the implicit
##        update solve of a system, for an iteration that did not converge
##
#########################################################################################

# IMPORTS ===============================================================================

import numpy as np

from dataclasses import dataclass, field

from scipy.sparse.linalg import LinearOperator, eigs, ArpackNoConvergence

from .linearization import Interconnection, _block_diagonal, _block_keys, _state_labels
from ..exceptions import LinearizationError

from .._constants import (
    CNV_EIGENVALUES, 
    CNV_EIGENVALUE_TOL, 
    CNV_EIGENVALUE_MAXITER,
    CNV_SUMMARY_ENTRIES
    )


# ANALYSIS RESULT =======================================================================

@dataclass(eq=False)
class ConvergenceAnalysis:
    """Linearized analysis of a fixed-point iteration of the simulation that did
    not converge, for one algebraic cycle ('loop_analysis') or for the implicit
    update equation of the dynamic blocks ('solve_analysis').

    Around its last iterate, one plain sweep of the iteration maps the deviation
    'e' of its unknowns from the fixed point as

    .. math::

        e_{k+1} = \\mathbf{M} e_k


    The spectral radius of 'M' is the asymptotic contraction factor of the plain
    iteration, at or above 1 it does not converge. An eigenvalue of 'M' at 1 makes
    the linearized equations singular, the smallest distance of the eigenvalues
    from 1 measures how close they are to that. The eigenvector of the eigenvalue
    with the largest magnitude locates the slowest or diverging mode in the system.

    For an algebraic cycle 'M' is a dense matrix over the channels of the
    loop-closing connections and all its eigenvalues are computed. For the implicit
    update equation 'M' is a 'LinearOperator' over the states that is never formed,
    and the 'CNV_EIGENVALUES' eigenvalues of largest magnitude come from the Arnoldi
    iteration ('scipy.sparse.linalg.eigs') with the relative accuracy
    'CNV_EIGENVALUE_TOL', or all of them if there are at most 'CNV_EIGENVALUES + 1'
    states. The distance from 1 then covers these eigenvalues only, an eigenvalue
    near 1 with a smaller magnitude than all of them is not seen.

    The Anderson acceleration on top acts on every loop-closing connection and on
    every block separately, so it can compensate a scalar gain, but not a mode that
    couples several connections or several blocks.

    For an algebraic cycle, the loop gain at a channel 'i' of a loop-closing
    connection is taken with this channel opened and all other channels 'o' closed

    .. math::

        g_i = J_{ii} + J_{io} \\left( \\mathbf{I} - J_{oo} \\right)^{-1} J_{oi}


    It is the return ratio of the loops at this connection, for a single loop the
    product of the gains around it. It is the derivative of the value that the loops
    return at the connection with respect to the value that is fed in, when all other
    loop-closing connections are solved, so the iteration on this connection alone
    contracts for '|g_i| < 1'. With 'det(I - J) = det(I - J_oo) (1 - g_i)' a gain of
    1 makes the loop equations singular. The diagonal entry 'J_ii' alone misses the
    paths through the other loop-closing connections, and the weight of a connection
    in the dominant mode locates the slowest mode but does not quantify the loops
    through the connection.

    Attributes
    ----------
    kind : str
        'loop' for an algebraic cycle, 'solve' for the implicit update equation
    time : float
        evaluation time
    blocks : list[Block]
        blocks of the cycle, or the dynamic blocks of the implicit update equation
    connections : list[Connection]
        loop-closing connections of the cycle, the loop solver iterates on their
        values, empty for 'solve'
    labels : list[str]
        one label per unknown of the iteration, the channels of the loop-closing
        connections or the states of the dynamic blocks
    jacobian : np.ndarray, LinearOperator, None
        iteration matrix 'M', dense for 'loop' and an operator for 'solve',
        'None' if there is no linear model
    eigenvalues : np.ndarray, None
        eigenvalues of 'M' that were computed, see above
    radius : float, None
        spectral radius of 'M'
    distance : float, None
        smallest distance of a computed eigenvalue of 'M' from 1
    mode : np.ndarray, None
        magnitude of the eigenvector of the eigenvalue with the largest magnitude
        per unknown, normalized to 1 at its largest entry
    gain : dict[Connection: np.ndarray]
        loop gain per channel of every loop-closing connection with this channel
        opened and all others closed, 'nan' if the other channels alone have no
        unique solution, only for 'loop'
    condition : dict[str: float]
        condition number of the Newton matrix of every dynamic block that hands a
        Jacobian to its engine, only for 'solve'
    error : str, None
        reason why there is no analysis, no linear model or no converged eigenvalue
    """
    kind: str
    time: float
    blocks: list
    connections: list = field(default_factory=list)
    labels: list = field(default_factory=list)
    jacobian: object = None
    eigenvalues: np.ndarray = None
    radius: float = None
    distance: float = None
    mode: np.ndarray = None
    gain: dict = field(default_factory=dict)
    condition: dict = field(default_factory=dict)
    error: str = None


    def __post_init__(self):
        """Spectrum of the iteration matrix and the loop gains, if there is
        an iteration matrix"""
        if self.jacobian is None:
            return

        eigvals, eigvecs = _spectrum(self.jacobian)
        dominant = np.argmax(np.abs(eigvals))
        mode = np.abs(eigvecs[:, dominant])

        self.eigenvalues = eigvals
        self.radius = float(np.abs(eigvals[dominant]))
        self.distance = float(np.min(np.abs(1.0 - eigvals)))
        self.mode = mode / np.max(mode)

        if self.kind == "loop":
            channels = np.cumsum([len(con) for con in self.connections])[:-1]
            self.gain = dict(zip(
                self.connections, np.split(_loop_gains(self.jacobian), channels)
                ))


    def dominant(self):
        """Unknowns of the iteration ordered by their weight in the dominant mode.

        Returns
        -------
        list[tuple[str, float]]
            (label, weight) pairs, empty if there is no linear model
        """
        if self.mode is None:
            return []
        order = np.argsort(-self.mode, kind="stable")
        return [(self.labels[i], float(self.mode[i])) for i in order]


    def summary(self):
        """Formatted summary of the analysis, used for the error messages and
        by 'Diagnostics.summary'.

        Returns
        -------
        str
            human-readable analysis summary
        """
        _blocks = ", ".join(blk.__class__.__name__ for blk in self.blocks)
        if self.kind == "loop":
            lines = [f"Algebraic loop through [{_blocks}] at t = {self.time:.6f}"]
        else:
            lines = [f"Implicit update equation of [{_blocks}] at t = {self.time:.6f}"]

        if self.error is not None:
            lines.append(f"  no analysis: {self.error}")
            return "\n".join(lines)

        lines.append(f"  spectral radius of the iteration: {self.radius:.3e}")
        lines.append(f"  smallest distance of an eigenvalue from 1: {self.distance:.3e}")

        lines.append("  dominant mode:")
        lines.extend(_largest(
            self.dominant(), lambda weight: f"{weight:.2f}"
            ))

        if self.gain:
            lines.append("  loop gain with the others closed:")
            gains = np.concatenate(list(self.gain.values()))
            lines.extend(_largest(
                sorted(zip(self.labels, gains), key=lambda lg: -np.nan_to_num(abs(lg[1]), nan=np.inf)),
                lambda gain: f"{gain:+.3e}"
                ))

        if self.condition:
            lines.append("  Newton matrix condition numbers:")
            lines.extend(_largest(
                sorted(self.condition.items(), key=lambda lc: -lc[1]),
                lambda cond: f"{cond:.2e}"
                ))

        return "\n".join(lines)


# HELPERS ===============================================================================

def _largest(entries, fmt):
    """Lines of the summary for the 'CNV_SUMMARY_ENTRIES' first of the sorted 
    (label, value) pairs and the number of the others.

    Parameters
    ----------
    entries : list[tuple[str, float]]
        (label, value) pairs, largest first
    fmt : callable
        formats a value

    Returns
    -------
    list[str]
        lines of the summary
    """
    lines = [f"    {label}: {fmt(value)}" for label, value in entries[:CNV_SUMMARY_ENTRIES]]
    if len(entries) > CNV_SUMMARY_ENTRIES:
        lines.append(f"    ... and {len(entries) - CNV_SUMMARY_ENTRIES} more")
    return lines


def _reason(error):
    """Reason why there is no linear model, from the error that building it
    raised. Errors other than 'LinearizationError' come from malformed models
    and are named by their type.

    Parameters
    ----------
    error : Exception
        error raised while building the linear model

    Returns
    -------
    str
        reason for 'ConvergenceAnalysis.error'
    """
    if isinstance(error, LinearizationError):
        return str(error)
    return f"{error.__class__.__name__}: {error}"


def _spectrum(M):
    """Eigenvalues of an iteration matrix and their eigenvectors, all of them for
    a dense matrix, the 'CNV_EIGENVALUES' of largest magnitude from the Arnoldi
    iteration for an operator, see 'ConvergenceAnalysis'.

    Parameters
    ----------
    M : np.ndarray, LinearOperator
        iteration matrix

    Returns
    -------
    eigvals : np.ndarray
        eigenvalues
    eigvecs : np.ndarray
        eigenvectors as columns
    """
    if isinstance(M, np.ndarray):
        return np.linalg.eig(M)

    #the arnoldi iteration needs more unknowns than eigenvalues plus one
    n = M.shape[0]
    if n <= CNV_EIGENVALUES + 1:
        return np.linalg.eig(M @ np.eye(n))

    #at most 'CNV_EIGENVALUE_MAXITER' restarts, then the eigenvalues that converged
    try:
        return eigs(
            M, k=CNV_EIGENVALUES, which="LM", 
            tol=CNV_EIGENVALUE_TOL, maxiter=CNV_EIGENVALUE_MAXITER
            )
    except ArpackNoConvergence as e:
        if len(e.eigenvalues) == 0:
            raise
        return e.eigenvalues, e.eigenvectors


def _loop_gains(J):
    """Loop gain at every unknown of a loop sweep with the Jacobian 'J', with
    this unknown opened and all others closed, see 'ConvergenceAnalysis'.

    With 'det(I - J) = det(I - J_oo) (1 - g_i)' and the cofactor 'det(I - J_oo)'
    the gain is '1 - g_i = 1 / [(I - J)^-1]_ii'. One singular value decomposition
    'I - J = U S V^T' gives all of them, scaled with the smallest singular value
    so that a singular 'I - J' gives a gain of 1 where the cofactor does not vanish

    .. math::

        1 - g_i = \\frac{s_{min}}{\\sum_k V_{ik} U_{ik} \\, s_{min} / s_k}


    If two or more singular values vanish, all cofactors vanish and no gain is
    defined.

    Parameters
    ----------
    J : np.ndarray
        Jacobian of one loop sweep

    Returns
    -------
    gains : np.ndarray
        loop gain per unknown, 'nan' if the other unknowns alone have no
        unique solution
    """
    n = len(J)
    if n == 1:
        return J[0].copy()

    U, s, Vt = np.linalg.svd(np.eye(n) - J)

    #rank deficiency of two or more -> all cofactors vanish
    if s[-2] <= np.finfo(float).eps * s[0] * n:
        return np.full(n, np.nan)

    #'s_min / s_k', the smallest singular value is the only one that may vanish
    ratio = np.ones(n)
    ratio[:-1] = s[-1] / s[:-1]

    #a vanishing denominator is a vanishing cofactor
    d = np.sum(Vt.T * U * ratio, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d != 0.0, 1.0 - s[-1] / d, np.nan)


def _dense(J, n):
    """Jacobian handed to an engine as a dense (n, n) matrix. Scalars and vectors
    are diagonal, as in the Newton step of 'NewtonAnderson'.

    Parameters
    ----------
    J : float, np.ndarray, scipy.sparse matrix, NewtonOperator
        Jacobian of the right hand side of a block
    n : int
        number of states of the block

    Returns
    -------
    J : np.ndarray
        dense Jacobian
    """
    if hasattr(J, "toarray"):
        return J.toarray()
    J = np.asarray(J, dtype=float)
    if J.ndim < 2:
        return np.diag(np.broadcast_to(J.ravel(), (n,)))
    return J.reshape(n, n)


def _iteration_operator(blocks, connections, leaves, layout, keys, unknowns, t, dt):
    """Iteration matrix of one sweep of the implicit solve over the states of
    the active dynamic leaf blocks as an operator, see 'solve_analysis'.

    The system Jacobian 'A' is applied through the sparse 'Interconnection' and
    'K' is block diagonal, so one product costs one solve with the factorization
    of the interconnection and is linear in the size of a sparse system.

    Parameters
    ----------
    blocks : list[Block]
        all blocks of the system
    connections : list[Connection]
        all connections of the system
    leaves : list[tuple[Block, bool]]
        dynamic leaf blocks and their activity, from '_dynamic_leaves'
    layout : list[tuple[Block, int]]
        dynamic leaf blocks and their number of states
    keys : dict[Block: str]
        canonical identifiers of the dynamic leaf blocks
    unknowns : np.ndarray[bool]
        which states are unknowns of the iteration
    t : float
        evaluation time
    dt : float
        timestep of the implicit update equation

    Returns
    -------
    M : LinearOperator
        iteration matrix over the unknowns
    condition : dict[str: float]
        condition number of the Newton matrix of every active block with a
        dynamic operator

    Raises
    ------
    LinearizationError
        if the linear models of the blocks do not match their engine states
    """
    model = Interconnection(blocks, connections, [], [], t)

    n = sum(nx for _, nx in layout)
    if model.A.shape != (n, n):
        raise LinearizationError(
            "the linear models of the blocks do not match their engine states"
            )

    #residual jacobian 'R = (a - 1) I + h A' per state and the blocks of 'K'
    a1, h, K = np.zeros(n), np.zeros(n), []
    condition, i = {}, 0
    for (blk, active), (_, nx) in zip(leaves, layout):

        _i = i
        i += nx

        if not active:
            continue

        _a, _h = blk.engine.fixed_point_coefficients(dt)
        a1[_i:i], h[_i:i] = _a - 1.0, _h

        #plain fixed-point step without jacobian
        if blk.op_dyn is None:
            K.append((_i, _i, np.eye(nx)))
            continue

        #newton step with the jacobian that 'Block.solve' hands to the engine,
        #pseudo-inverse where the Newton matrix is singular, as in the engine
        x, u = blk.engine.state, blk.inputs.to_array()
        N = _a * np.eye(nx) + _h * _dense(blk.op_dyn.jac_x(x, u, t), nx) - np.eye(nx)
        _U, _s, _Vt = np.linalg.svd(N)
        _ok = _s > np.finfo(float).eps * _s[0] * nx
        K.append((_i, _i, -(_Vt[_ok].T / _s[_ok]) @ _U[:, _ok].T))

        with np.errstate(divide="ignore", invalid="ignore"):
            condition[keys[blk]] = float(np.float64(_s[0]) / _s[-1])

    K = _block_diagonal(K, (n, n))
    idx = np.flatnonzero(unknowns)

    def matvec(v):
        x = np.zeros(n)
        x[idx] = np.ravel(v)
        return np.ravel(v) + (K @ (a1 * x + h * model.derivative(x)))[idx]

    return LinearOperator((len(idx), len(idx)), matvec=matvec, dtype=float), condition


def _dynamic_leaves(blocks, active=True):
    """Blocks whose engines solve the implicit update equation, in the order of
    the assembled state vector, with a flag whether they are active. A 'Subsystem'
    solves through the dynamic blocks inside of it ('_blocks_dyn').

    Parameters
    ----------
    blocks : list[Block]
        blocks in the order of the assembled state vector
    active : bool
        whether the enclosing subsystem is active

    Returns
    -------
    list[tuple[Block, bool]]
        dynamic leaf blocks and their activity
    """
    leaves = []
    for blk in blocks:
        inner = getattr(blk, "_blocks_dyn", None)
        if inner is not None:
            leaves.extend(_dynamic_leaves(inner, active and bool(blk)))
        elif blk.engine:
            leaves.append((blk, active and bool(blk)))
    return leaves


# ANALYSES ==============================================================================

def loop_analysis(graph, t, connections=None):
    """Linearized analysis of the algebraic loop solve for the algebraic cycles
    of a graph and of the graphs of its subsystems, in the current operating point
    of their blocks.

    The loop solver ('solve_loops') evaluates the blocks of a cycle with the values
    of its loop-closing connections held fixed and then updates these values.
    Linearized, one sweep maps the values 'y' as

    .. math::

        y_{k+1} = \\mathbf{J} y_k + c


    where 'J' is the feedthrough of the cycle with the loop-closing connections cut,
    one input per cut channel at its targets and one output per cut channel at its
    source, from the sparse 'Interconnection' of the blocks of the cycle with one
    solve per cut channel. For a single scalar loop it is the product of the gains
    around the loop.

    A block without a usable linear model, because it has none or because its
    Jacobians are malformed, gives the reason in 'ConvergenceAnalysis.error'.

    Note
    ----
    This is a pure query, the blocks are not modified.

    Parameters
    ----------
    graph : Graph
        assembled graph of the system
    t : float
        evaluation time for the linearization
    connections : list[Connection], None
        loop-closing connections whose cycles are analysed, all cycles if 'None'

    Returns
    -------
    analyses : list[ConvergenceAnalysis]
        one entry per analysed cycle, the cycles of the graph first and then
        the ones of its subsystems
    """
    analyses = []
    for blocks, closing in graph.cycles():

        if connections is not None and not set(closing) & set(connections):
            continue

        _blocks = set(blocks)
        _connections = [
            con for blk in blocks for con in graph.outgoing_connections(blk)
            ]

        #one input column and one output row per channel of the cut connections
        in_cols, out_rows, labels = [], [], []
        for con in closing:
            channels = con.source._get_output_indices()
            for k, src in enumerate(channels):
                in_cols.append([
                    (trg.block, int(trg._get_input_indices()[k]))
                    for trg in con.targets if trg.block in _blocks
                    ])
                out_rows.append((con.source.block, int(src)))
                labels.append(str(con) if len(channels) == 1 else f"{con}[{k}]")

        #the analysis runs where an iteration failed, a block without a usable
        #linear model must not replace that failure, so the reason is recorded
        try:
            J = Interconnection(blocks, _connections, in_cols, out_rows, t).feedthrough()
            analyses.append(ConvergenceAnalysis(
                "loop", t, blocks, closing, labels, jacobian=J
                ))
        except Exception as e:
            analyses.append(ConvergenceAnalysis(
                "loop", t, blocks, closing, labels, error=_reason(e)
                ))

    #a 'Subsystem' solves the cycles inside of it with its own loop solver
    for blk in graph.blocks:
        inner = getattr(blk, "graph", None)
        if inner is not None:
            analyses.extend(loop_analysis(inner, t, connections))

    return analyses


def solve_analysis(blocks, connections, t, dt):
    """Linearized analysis of the implicit update equation of a system in the
    current operating point of its blocks.

    One sweep of the implicit solve ('Simulation._solve') evaluates the system and
    then lets every dynamic block take one step of its engine on its own fixed-point
    map, in the current stage

    .. math::

        g_b(x) = a x_b + h f_b(x) + c_b


    with the coefficients from 'ImplicitSolver.fixed_point_coefficients'. A block
    with a dynamic operator hands its local Jacobian 'D_b' to the engine
    ('Block.solve'), which takes a Newton step with the matrix 'N_b = a I + h D_b - I'
    (pseudo-inverse if it is singular), the other blocks take plain fixed-point
    steps. The blocks see each other only through the evaluation of the system, so
    with the system Jacobian 'A' and 'K = blockdiag(-N_b^+)' (or 'I' for a plain
    step) the sweep maps the deviation of the states as

    .. math::

        \\mathbf{M} = \\mathbf{I} + \\mathbf{K} \\left( (a - 1) \\mathbf{I} + h \\mathbf{A} \\right)


    For Newton steps in all blocks and 'a = 0' this is
    'M = (I - h D)^-1 h (A - D)', which vanishes if the blocks are not coupled.

    'M' is not formed. It is applied as an operator through the sparse
    'Interconnection' of the system and the block diagonal 'K', and its
    eigenvalues of largest magnitude come from the Arnoldi iteration, see
    'ConvergenceAnalysis'.

    A block without a usable linear model, because it has none or because its
    Jacobians are malformed, gives the reason in 'ConvergenceAnalysis.error'.

    Note
    ----
    This is a pure query, the blocks and their engines are not modified.

    Parameters
    ----------
    blocks : list[Block]
        all blocks of the system
    connections : list[Connection]
        all connections of the system
    t : float
        evaluation time
    dt : float
        timestep of the implicit update equation

    Returns
    -------
    analysis : ConvergenceAnalysis
        analysis of the implicit update equation
    """
    leaves = _dynamic_leaves(blocks)
    _blocks = [blk for blk, active in leaves if active]

    layout = [(blk, len(blk.engine)) for blk, _ in leaves]
    keys = _block_keys([blk for blk, _ in leaves])
    labels = _state_labels(layout, keys)

    #inactive blocks do not solve, their states are not unknowns of the iteration
    unknowns = np.array(
        [active for (_, active), (_, nx) in zip(leaves, layout) for _ in range(nx)],
        dtype=bool
        )
    _labels = [lbl for lbl, unk in zip(labels, unknowns) if unk]

    #the analysis runs where an iteration failed, a block without a usable
    #linear model must not replace that failure, so the reason is recorded
    try:
        if not unknowns.any():
            raise LinearizationError("there are no states to solve for")
        M, condition = _iteration_operator(
            blocks, connections, leaves, layout, keys, unknowns, t, dt
            )
        return ConvergenceAnalysis(
            "solve", t, _blocks, labels=_labels, jacobian=M, condition=condition
            )
    except Exception as e:
        return ConvergenceAnalysis("solve", t, _blocks, labels=_labels, error=_reason(e))
