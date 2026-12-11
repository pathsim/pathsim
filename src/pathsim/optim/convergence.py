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
    condition: dict = field(default_factory=dict)
    error: str = None


    def __post_init__(self):
        """Spectrum of the iteration matrix, if there is one"""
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

        if self.condition:
            lines.append("  Newton matrix condition numbers:")
            for label, cond in self.condition.items():
                lines.append(f"    {label}: {cond:.2e}")

        return "\n".join(lines)


# HELPERS ===============================================================================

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
    of a graph in the current operating point of its blocks.

    The loop solver ('Simulation._loops') evaluates the blocks of a cycle with the
    values of its loop-closing connections held fixed and then updates these values.
    Linearized, one sweep maps the values 'y' as

    .. math::

        y_{k+1} = \\mathbf{J} y_k + c


    where 'J' is the feedthrough of the cycle with the loop-closing connections cut,
    one input per cut channel at its targets and one output per cut channel at its
    source, assembled from the local models of the blocks with 'assemble_from_ports'.
    For a single scalar loop it is the product of the gains around the loop.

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
        one entry per algebraic cycle of the graph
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

        try:
            _, _, _, J, _ = assemble_from_ports(
                blocks, connections, in_cols, out_rows, t
                )
        except LinearizationError as e:
            analyses.append(ConvergenceAnalysis(
                "loop", t, blocks, closing, labels, error=str(e)
                ))
            continue

        analyses.append(ConvergenceAnalysis(
            "loop", t, blocks, closing, labels, jacobian=J
            ))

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

    try:
        A, *_ = assemble_from_ports(blocks, connections, [], [], t)
    except LinearizationError as e:
        return ConvergenceAnalysis("solve", t, _blocks, labels=_labels, error=str(e))

    n = len(labels)
    if A.shape != (n, n):
        return ConvergenceAnalysis(
            "solve", t, _blocks, labels=_labels,
            error="the linear models of the blocks do not match their engine states"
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

    M = np.eye(n) + K @ R

    return ConvergenceAnalysis(
        "solve", t, _blocks,
        labels=_labels,
        jacobian=M[np.ix_(unknowns, unknowns)],
        condition=condition
        )
