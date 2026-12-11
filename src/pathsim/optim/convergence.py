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

from .linearization import assemble_from_ports, _block_keys, _state_labels
from ..exceptions import LinearizationError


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
    jacobian : np.ndarray, None
        iteration matrix 'M', 'None' if there is no linear model
    radius : float, None
        spectral radius of 'M'
    distance : float, None
        smallest distance of an eigenvalue of 'M' from 1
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
        reason why there is no linear model
    """
    kind: str
    time: float
    blocks: list
    connections: list = field(default_factory=list)
    labels: list = field(default_factory=list)
    jacobian: np.ndarray = None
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

        #a diverged iteration leaves no operating point to linearize around
        if not np.all(np.isfinite(self.jacobian)):
            self.jacobian = None
            self.error = "the linearization at the last iterate is not finite"
            return

        eigvals, eigvecs = np.linalg.eig(self.jacobian)
        dominant = np.argmax(np.abs(eigvals))
        mode = np.abs(eigvecs[:, dominant])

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
        """Formatted summary of the analysis, used for the error and warning
        messages and by 'Diagnostics.summary'.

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
            lines.append(f"  no linear model: {self.error}")
            return "\n".join(lines)

        lines.append(f"  spectral radius of the iteration: {self.radius:.3e}")
        lines.append(f"  smallest distance of an eigenvalue from 1: {self.distance:.3e}")

        lines.append("  dominant mode:")
        for label, weight in self.dominant():
            lines.append(f"    {label}: {weight:.2f}")

        if self.gain:
            lines.append("  loop gain with the others closed:")
            gains = np.concatenate(list(self.gain.values()))
            for label, gain in zip(self.labels, gains):
                lines.append(f"    {label}: {gain:+.3e}")

        if self.condition:
            lines.append("  Newton matrix condition numbers:")
            for label, cond in self.condition.items():
                lines.append(f"    {label}: {cond:.2e}")

        return "\n".join(lines)


# HELPERS ===============================================================================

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


def _loop_gains(J):
    """Loop gain at every unknown of a loop sweep with the Jacobian 'J', with
    this unknown opened and all others closed, see 'ConvergenceAnalysis'.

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
    gains = np.full(n, np.nan)
    for i in range(n):
        o = np.arange(n) != i
        try:
            closed = np.linalg.solve(np.eye(n - 1) - J[np.ix_(o, o)], J[o, i])
        except np.linalg.LinAlgError:
            continue
        gains[i] = J[i, i] + J[i, o] @ closed
    return gains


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


def _iteration_matrix(blocks, connections, leaves, layout, keys, t, dt):
    """Iteration matrix of one sweep of the implicit solve over the states of
    all dynamic leaf blocks, see 'solve_analysis'.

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
    t : float
        evaluation time
    dt : float
        timestep of the implicit update equation

    Returns
    -------
    M : np.ndarray
        iteration matrix over the states of all dynamic leaf blocks
    condition : dict[str: float]
        condition number of the Newton matrix of every active block with a
        dynamic operator

    Raises
    ------
    LinearizationError
        if the linear models of the blocks do not match their engine states
    """
    A, *_ = assemble_from_ports(blocks, connections, [], [], t)

    n = sum(nx for _, nx in layout)
    if A.shape != (n, n):
        raise LinearizationError(
            "the linear models of the blocks do not match their engine states"
            )

    #update matrix 'K' and residual jacobian 'R = (a - 1) I + h A', blockwise
    K, R = np.zeros((n, n)), np.zeros((n, n))
    condition, i = {}, 0
    for (blk, active), (_, nx) in zip(leaves, layout):

        _b = slice(i, i + nx)
        i += nx

        if not active:
            continue

        a, h = blk.engine.fixed_point_coefficients(dt)
        R[_b] = h * A[_b]
        R[_b, _b] += (a - 1.0) * np.eye(nx)

        #plain fixed-point step without jacobian
        if blk.op_dyn is None:
            K[_b, _b] = np.eye(nx)
            continue

        #newton step with the jacobian that 'Block.solve' hands to the engine
        x, u = blk.engine.state, blk.inputs.to_array()
        N = a * np.eye(nx) + h * _dense(blk.op_dyn.jac_x(x, u, t), nx) - np.eye(nx)
        K[_b, _b] = -np.linalg.pinv(N, rcond=np.finfo(float).eps * nx)
        condition[keys[blk]] = float(np.linalg.cond(N))

    return np.eye(n) + K @ R, condition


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

def loop_analysis(graph, t):
    """Linearized analysis of the algebraic loop solve for every algebraic cycle
    of a graph and of the graphs of its subsystems, in the current operating point
    of their blocks.

    The loop solver ('solve_loops') evaluates the blocks of a cycle with the values
    of its loop-closing connections held fixed and then updates these values.
    Linearized, one sweep maps the values 'y' as

    .. math::

        y_{k+1} = \\mathbf{J} y_k + c


    where 'J' is the feedthrough of the cycle with the loop-closing connections cut,
    one input per cut channel at its targets and one output per cut channel at its
    source, assembled from the local models of the blocks with 'assemble_from_ports'.
    For a single scalar loop it is the product of the gains around the loop.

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

    Returns
    -------
    analyses : list[ConvergenceAnalysis]
        one entry per algebraic cycle, the cycles of the graph first and then
        the ones of its subsystems
    """
    analyses = []
    for blocks, closing in graph.cycles():

        _blocks = set(blocks)
        connections = [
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
            _, _, _, J, _ = assemble_from_ports(
                blocks, connections, in_cols, out_rows, t
                )
        except Exception as e:
            analyses.append(ConvergenceAnalysis(
                "loop", t, blocks, closing, labels, error=_reason(e)
                ))
            continue

        analyses.append(ConvergenceAnalysis(
            "loop", t, blocks, closing, labels, jacobian=J
            ))

    #a 'Subsystem' solves the cycles inside of it with its own loop solver
    for blk in graph.blocks:
        inner = getattr(blk, "graph", None)
        if inner is not None:
            analyses.extend(loop_analysis(inner, t))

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
        M, condition = _iteration_matrix(blocks, connections, leaves, layout, keys, t, dt)
    except Exception as e:
        return ConvergenceAnalysis("solve", t, _blocks, labels=_labels, error=_reason(e))

    return ConvergenceAnalysis(
        "solve", t, _blocks,
        labels=_labels,
        jacobian=M[np.ix_(unknowns, unknowns)],
        condition=condition
        )
