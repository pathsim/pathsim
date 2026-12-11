#########################################################################################
##
##                        SYSTEM LEVEL LINEARIZATION ASSEMBLY
##                            (optim/linearization.py)
##
##        Assembles the local linear models of the blocks into a single global
##            state space model '(A, B, C, D)' for an interconnected diagram
##
#########################################################################################

# IMPORTS ===============================================================================

import numpy as np
import scipy.sparse as sp

from .anderson import _factorize_sparse
from ..exceptions import LinearizationError


# HELPERS ===============================================================================

def _block_keys(blocks):
    """Canonical identifier per block, using a 'ClassName_index' scheme to
    disambiguate multiple instances of the same block type.

    The keys are assigned once over all blocks of the system, so the state,
    input and output labels of the assembled model all refer to the same block
    by the same name.

    Parameters
    ----------
    blocks : list[Block]
        all blocks of the system

    Returns
    -------
    keys : dict[Block: str]
        canonical identifier per block
    """
    counters, keys = {}, {}
    for blk in blocks:
        name = blk.__class__.__name__
        idx = counters.get(name, 0)
        counters[name] = idx + 1
        keys[blk] = f"{name}_{idx}"
    return keys


def _state_labels(x_layout, keys):
    """One label per state row, in the same order as the assembled 'A' and 'B'.
    Blocks contributing more than one state get one label per state index.

    Parameters
    ----------
    x_layout : list[tuple[Block, int]]
        contributing blocks and their state count, in state vector order
    keys : dict[Block: str]
        canonical identifiers from '_block_keys'

    Returns
    -------
    labels : list[str]
        one label per state
    """
    labels = []
    for blk, nx in x_layout:
        if nx == 1:
            labels.append(keys[blk])
        else:
            labels.extend(f"{keys[blk]}[{i}]" for i in range(nx))
    return labels


def _port_labels(port_refs, keys, inputs=True):
    """One label per resolved channel across a list of 'PortReference', in the
    same order as the assembled 'B' columns or 'C' and 'D' rows.

    Ports that are carriers get one label per channel, named by the channel
    key or by the channel position for carriers without keys.

    Parameters
    ----------
    port_refs : list[PortReference]
        break points or tap points
    keys : dict[Block: str]
        canonical identifiers from '_block_keys'
    inputs : bool
        resolve the ports in the block inputs, otherwise in the block outputs

    Returns
    -------
    labels : list[str]
        one label per channel
    """
    labels = []
    for pr in port_refs:
        register = pr.block.inputs if inputs else pr.block.outputs

        #single channel -> block identifier only
        if len(register._resolve(pr.ports)) == 1:
            labels.append(keys[pr.block])
            continue

        for p in pr.ports:
            carrier = register._carriers.get(p) if isinstance(p, str) else None
            if carrier is None:
                name = f"{p[0]}.{p[1]}" if isinstance(p, tuple) else p
                labels.append(f"{keys[pr.block]}[{name}]")
            else:
                names = carrier.keys or range(len(carrier))
                labels.extend(f"{keys[pr.block]}[{p}.{k}]" for k in names)
    return labels


# GLOBAL STATE SPACE ASSEMBLY ===========================================================

def _block_diagonal(blocks, shape):
    """Sparse matrix from dense blocks at their row and column offsets.

    Parameters
    ----------
    blocks : list[tuple[int, int, np.ndarray]]
        row offset, column offset and dense block
    shape : tuple[int, int]
        shape of the matrix

    Returns
    -------
    scipy.sparse.csr_matrix
        matrix with the nonzero entries of the blocks
    """
    rows, cols, vals = [np.zeros(0, dtype=int)], [np.zeros(0, dtype=int)], [np.zeros(0)]
    for row, col, block in blocks:
        i, j = np.nonzero(block)
        rows.append(i + row)
        cols.append(j + col)
        vals.append(block[i, j])
    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=shape
        )


def _selection(rows, cols, shape):
    """Sparse 0/1 matrix with ones at the given positions.

    Parameters
    ----------
    rows, cols : list[int]
        positions of the ones
    shape : tuple[int, int]
        shape of the matrix

    Returns
    -------
    scipy.sparse.csr_matrix
        selection matrix
    """
    S = sp.csr_matrix(
        (np.ones(len(rows)), (np.asarray(rows, dtype=int), np.asarray(cols, dtype=int))),
        shape=shape
        )
    S.data[:] = 1.0
    return S


class Interconnection:
    """Linear model of an interconnected block diagram in its block structure,
    from an explicit port level description of where the system is driven and
    where it is measured, see 'assemble_statespace' for the equations.

    The local models of the blocks are stacked into block diagonal sparse
    matrices, the connections, the external inputs and the tapped outputs are
    sparse selection matrices, and '(I - L D)' is factorized once with a sparse
    LU. Products with the closed loop model are formed from these without
    forming the closed loop model, so their cost is linear in the number of
    blocks and connections for a sparse diagram.

    This is the core of the assembly. 'assemble_from_ports' and
    'assemble_statespace' form the dense closed loop model from it, the
    convergence analysis ('optim.convergence') works with its products.

    Parameters
    ----------
    blocks : list[Block]
        all blocks of the system
    connections : list[Connection]
        all connections of the system, sources and targets that are not in
        'blocks' are ignored
    in_cols : list[list[tuple[Block, int]]]
        one entry per input column, each holding the (block, input row) pairs
        that this external input drives. Existing incoming connections at
        those ports are cut
    out_rows : list[tuple[Block, int] | None]
        one (block, output row) pair per output row of the model, 'None' for
        an output that nothing drives
    t : float
        evaluation time for the linearization

    Attributes
    ----------
    A, B, C, D : scipy.sparse.csr_matrix
        block diagonal stack of the local models
    L : scipy.sparse.csr_matrix
        interconnection matrix from the block outputs to the block inputs
    M : scipy.sparse.csr_matrix
        external input matrix
    S : scipy.sparse.csr_matrix
        output selection matrix
    x_layout : list[tuple[Block, int]]
        contributing blocks and their state count, in state vector order

    Raises
    ------
    LinearizationError
        if a block has no finite linear model, or if the diagram is not well
        posed
    """

    def __init__(self, blocks, connections, in_cols, out_rows, t):

        #resolve the break points -> set of (block, input row) pairs to cut
        broken = {pair for col in in_cols for pair in col}

        #collect the local models first, the state layout follows from what the
        #blocks report and not from their integration engines. A 'Subsystem'
        #carries only a dummy engine whose state is never written, its real states
        #live in the internal blocks and only its local model knows about them
        models = {blk: blk.to_statespace(t) for blk in blocks}

        #layout of the internal signal vectors 'v' (all block inputs) and
        #'w' (all block outputs), plus the global state vector 'x'
        v_slices, w_slices = {}, {}
        A_b, B_b, C_b, D_b = [], [], [], []
        self.x_layout = []
        n_v = n_w = n_x = 0
        for blk in blocks:
            n_in, n_out = len(blk.inputs.to_array()), len(blk.outputs.to_array())
            nx = np.shape(models[blk][0])[0]

            #a model that does not match the ports of the block is malformed
            _A, _B, _C, _D = (
                np.broadcast_to(np.asarray(mat, dtype=float), shape)
                for mat, shape in zip(
                    models[blk], [(nx, nx), (nx, n_in), (n_out, nx), (n_out, n_in)]
                    )
                )

            #a diverged operating point leaves no linear model
            if not all(np.all(np.isfinite(mat)) for mat in (_A, _B, _C, _D)):
                raise LinearizationError(
                    f"The linear model of block '{blk.__class__.__name__}' "
                    "is not finite in this operating point."
                    )

            if nx:
                A_b.append((n_x, n_x, _A))
                B_b.append((n_x, n_v, _B))
                C_b.append((n_w, n_x, _C))
                self.x_layout.append((blk, nx))
            D_b.append((n_w, n_v, _D))

            v_slices[blk] = slice(n_v, n_v + n_in)
            w_slices[blk] = slice(n_w, n_w + n_out)
            n_v, n_w, n_x = n_v + n_in, n_w + n_out, n_x + nx

        #block diagonal stack of the local models
        self.A = _block_diagonal(A_b, (n_x, n_x))
        self.B = _block_diagonal(B_b, (n_x, n_v))
        self.C = _block_diagonal(C_b, (n_w, n_x))
        self.D = _block_diagonal(D_b, (n_w, n_v))

        #interconnection matrix 'L', broken target ports are left open and
        #endpoints outside of 'blocks' are not part of the assembled system
        rows, cols = [], []
        for con in connections:
            if con.source.block not in w_slices:
                continue
            src_rows = con.source._get_output_indices()
            w_off = w_slices[con.source.block].start
            for trg in con.targets:
                if trg.block not in v_slices:
                    continue
                v_off = v_slices[trg.block].start
                for src, dst in zip(src_rows, trg._get_input_indices()):
                    if (trg.block, int(dst)) in broken:
                        continue
                    rows.append(v_off + int(dst))
                    cols.append(w_off + int(src))
        self.L = _selection(rows, cols, (n_v, n_w))

        #external input matrix 'M', one column may drive several ports
        rows, cols = [], []
        for col, pairs in enumerate(in_cols):
            for blk, row in pairs:
                rows.append(v_slices[blk].start + row)
                cols.append(col)
        self.M = _selection(rows, cols, (n_v, len(in_cols)))

        #output selection matrix 'S' picks the tapped rows out of 'w'
        rows, cols = [], []
        for row, tap in enumerate(out_rows):
            if tap is None:
                continue
            blk, out = tap
            rows.append(row)
            cols.append(w_slices[blk].start + out)
        self.S = _selection(rows, cols, (len(out_rows), n_w))

        #path from the states to the block inputs
        self._LC = (self.L @ self.C).tocsr()

        #the internal signals are eliminated with one sparse factorization
        self._lu = None
        if n_v:
            self._lu = _factorize_sparse(
                sp.identity(n_v, format="csc") - sp.csc_matrix(self.L @ self.D)
                )
            if self._lu is None:
                raise LinearizationError(
                    "System is not well posed for linearization, an algebraic loop "
                    "with unity gain survives the input break. Mark an input point "
                    "that breaks the loop."
                    )


    def solve(self, rhs):
        """Solve '(I - L D) v = rhs' for the block inputs 'v' with the
        factorization of the interconnection.

        Parameters
        ----------
        rhs : np.ndarray
            right hand side, one or more columns

        Returns
        -------
        v : np.ndarray
            solution with the shape of 'rhs'
        """
        rhs = np.asarray(rhs, dtype=float)
        if not rhs.size:
            return np.zeros(rhs.shape)
        return self._lu.solve(rhs)


    def derivative(self, x):
        """Product of the closed loop system matrix with the states, without
        forming the matrix

        .. math::

            \\left(\\mathbf{A}_b + \\mathbf{B}_b (\\mathbf{I} - \\mathbf{L}\\mathbf{D}_b)^{-1}
            \\mathbf{L}\\mathbf{C}_b\\right) x


        Parameters
        ----------
        x : np.ndarray
            states, one or more columns

        Returns
        -------
        dx : np.ndarray
            derivative of the states with the shape of 'x'
        """
        return self.A @ x + self.B @ self.solve(self._LC @ x)


    def feedthrough(self):
        """Dense closed loop feedthrough from the external inputs to the
        tapped outputs, 'S D_b (I - L D_b)^-1 M'.

        Returns
        -------
        D : np.ndarray
            feedthrough matrix, shaped (ny, nu)
        """
        return self.S @ (self.D @ self.solve(self.M.toarray()))


    def statespace(self):
        """Dense closed loop state space model, see 'assemble_statespace'.

        Returns
        -------
        A, B, C, D : np.ndarray
            global state space matrices
        """
        GLC = self.solve(self._LC.toarray())
        GM = self.solve(self.M.toarray())
        return (
            self.A.toarray() + self.B @ GLC,
            self.B @ GM,
            self.S @ (self.C.toarray() + self.D @ GLC),
            self.feedthrough()
            )


def assemble_from_ports(blocks, connections, in_cols, out_rows, t):
    """Assemble a dense global linear state space model from an explicit port
    level description of where the system is driven and where it is measured.

    The model is formed from the sparse block structured 'Interconnection',
    see 'assemble_statespace' for the algorithm and for the usual entry point
    that works on 'PortReference'. The explicit form exists because the
    interface of a 'Subsystem' drives several internal ports from one external
    input, which a one column per port mapping cannot express.

    Parameters
    ----------
    blocks : list[Block]
        all blocks of the system
    connections : list[Connection]
        all connections of the system, sources and targets that are not in
        'blocks' are ignored
    in_cols : list[list[tuple[Block, int]]]
        one entry per input column, each holding the (block, input row) pairs
        that this external input drives. Existing incoming connections at
        those ports are cut
    out_rows : list[tuple[Block, int] | None]
        one (block, output row) pair per output row of the model, 'None' for
        an output that nothing drives
    t : float
        evaluation time for the linearization

    Returns
    -------
    A, B, C, D : np.ndarray
        global state space matrices
    x_layout : list[tuple[Block, int]]
        contributing blocks and their state count, in state vector order

    Raises
    ------
    LinearizationError
        if a block has no finite linear model, or if the diagram is not well
        posed
    """
    model = Interconnection(blocks, connections, in_cols, out_rows, t)
    return (*model.statespace(), model.x_layout)


def assemble_statespace(blocks, connections, inputs, outputs, t):
    """Assemble a global linear state space model of an interconnected block
    diagram around its current operating point.

    Every block contributes its local model through 'Block.to_statespace', which
    is a pure query and leaves the blocks untouched. The local models are
    stacked into block diagonal sparse matrices, the connections are expressed as
    a sparse interconnection matrix, and the internal signals are eliminated with
    one sparse LU factorization ('Interconnection')

    .. math::

        \\begin{align}
        \\dot{x} &= \\mathbf{A}_b x + \\mathbf{B}_b v\\\\
               w &= \\mathbf{C}_b x + \\mathbf{D}_b v\\\\
               v &= \\mathbf{L} w + \\mathbf{M} u
        \\end{align}


    where 'v' collects all block inputs, 'w' all block outputs, 'L' the internal
    connections and 'M' the external inputs. Substituting gives

    .. math::

        (\\mathbf{I} - \\mathbf{L}\\mathbf{D}_b) v
            = \\mathbf{L}\\mathbf{C}_b x + \\mathbf{M} u


    which is solved directly, the returned model is dense. Unlike a substitution
    along a topological order this handles algebraic loops that survive the input
    break, and well posedness of the diagram becomes the invertibility of that
    matrix.

    Note
    ----
    The block operating points have to be current, evaluate the system function
    ('Simulation._update') before calling this.

    Parameters
    ----------
    blocks : list[Block]
        all blocks of the system
    connections : list[Connection]
        all connections of the system
    inputs : list[PortReference]
        break points designating free external inputs, existing incoming
        connections at these ports are cut and replaced by a free input
    outputs : list[PortReference]
        tap points designating the system outputs
    t : float
        evaluation time for the linearization

    Returns
    -------
    A, B, C, D : np.ndarray
        global state space matrices, shaped (nx,nx), (nx,nu), (ny,nx), (ny,nu)
    state_labels, input_labels, output_labels : list[str]
        identifiers for the rows and columns of the matrices

    Raises
    ------
    LinearizationError
        if a block has no linear model, or if the diagram is not well posed
        because an algebraic loop with unity gain survives the input break
    """

    #one input column per marked port, one output row per tapped port
    in_cols = [
        [(pr.block, int(row))] for pr in inputs for row in pr._get_input_indices()
        ]
    out_rows = [
        (pr.block, int(out)) for pr in outputs for out in pr._get_output_indices()
        ]

    A, B, C, D, x_layout = assemble_from_ports(
        blocks, connections, in_cols, out_rows, t
        )

    keys = _block_keys(blocks)

    return (
        A, B, C, D,
        _state_labels(x_layout, keys),
        _port_labels(inputs, keys, inputs=True),
        _port_labels(outputs, keys, inputs=False)
        )
