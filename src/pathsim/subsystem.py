#########################################################################################
##
##                                 SUBSYSTEM DEFINITION 
##                                    (subsystem.py)
##
##              This module contains the 'Subsystem' and 'Interface' classes 
##         that manage subsystems that can be embedded within a larger simulation
##
#########################################################################################

# IMPORTS ===============================================================================

import numpy as np

from .connection import Connection

from .blocks._block import Block

from .optim.booster import ConnectionBooster
from .optim.linearization import assemble_from_ports, loop_gains

from .utils.graph import Graph
from .utils.register import Register
from .utils.portreference import PortReference
from .utils.deprecation import deprecated

from ._constants import (
    SIM_ITERATIONS_MAX,
    SIM_TOLERANCE_FPI,
    LOG_ENABLE
    )


# IO CLASS ==============================================================================

class Interface(Block):
    """Bare-bone block that serves as a data interface for the 'Subsystem' class.

    It works like this:
    
    - Internal blocks of the subsystem are connected to the inputs and outputs 
      of this Interface block via the internal connections.
    - It behaves like a normal block (inherits the main 'Block' class methods).
    - It implements some special methods to get and set the inputs and outputs 
      of the blocks, that are used to translate between the internal blocks of the 
      subsystem and the inputs and outputs of the subsystem.
    - Handles data transfer to and from the internal subsystem blocks 
      to and from the inputs and outputs of the subsystem.
    """
    def __len__(self):
        return 0


    def register_port_map(self, port_map_in, port_map_out):
        """Update the input and output registers of the interface block with port mappings

        Parameters
        ----------
        port_map_in : dict[str: int]
            port alias mapping for block inputs
        port_map_out : dict[str: int]
            port alias mapping for block outputs
        """
        self.input_port_labels = port_map_in
        self.output_port_labels = port_map_out

        #build registers with mappings
        self.inputs = Register(mapping=port_map_in)
        self.outputs = Register(mapping=port_map_out)


# MAIN SUBSYSTEM CLASS ==================================================================

class Subsystem(Block):
    """Subsystem class that holds its own blocks and connecions and 
    can natively interface with the main simulation loop. 

    IO interface is realized by a special 'Interface' block, that has extra 
    methods for setting and getting inputs and outputs and serves 
    as the interface of the internal blocks to the outside. 

    The subsystem doesnt use its 'inputs' and 'outputs' dicts directly. 
    It exclusively handles data transfer via the 'Interface' block. 

    This class can be used just like any other block during the simulation, 
    since it implements the required methods 'update' for the fixed-point 
    iteration (resolving algebraic loops with instant time blocks), 
    the 'step' method that performs timestepping (especially for dynamic 
    blocks with internal states) and the 'solve' method for solving the 
    implicit update equation for implicit solvers. 


    Example
    -------
    This is how we can wrap up multiple blocks within a subsystem. 
    In this case vanderpol system built from discrete components 
    instead of using an ODE block (in practice you should use 
    a monolithic ODE whenever possible due to performance).

    .. code-block:: python
        
        from pathsim import Subsystem, Interface, Connection
        from pathsim.blocks import Integrator, Function

        #van der Pol parameter
        mu = 1000

        #blocks in the subsystem
        If = Interface() # this is the interface to the outside
        I1 = Integrator(2)
        I2 = Integrator(0)
        Fn = Function(lambda x1, x2: mu*(1 - x1**2)*x2 - x1)

        sub_blocks = [If, I1, I2, Fn]

        #connections in the subsystem
        sub_connections = [
            Connection(I2, I1, Fn[1], If[1]), 
            Connection(I1, Fn, If), 
            Connection(Fn, I2)
            ]

        #the subsystem acts just like a normal block
        vdp = Subsystem(sub_blocks, sub_connections)


    Parameters
    ----------
    blocks : list[Block] | None
        internal blocks of the subsystem
    connections : list[Connection] | None
        internal connections of the subsystem
    events : list[Event] | None
    tolerance_fpi : float
        absolute tolerance for convergence of algebraic loops
        default see ´SIM_TOLERANCE_FPI´ in ´_constants.py´
    iterations_max : int
        maximum allowed number of iterations for algebraic loop 
        solver, default see ´SIM_ITERATIONS_MAX´ in ´_constants.py´

    Attributes
    ----------
    interface : Interface
        internal interface block for data transfer to the outside
    graph : Graph
        internal graph representation for fast system funcion 
        evluations using DAG with algebraic depths
    boosters : None | list[ConnectionBooster]
        list of boosters (fixed point accelerators) that wrap 
        algebraic loop closing connections assembled from the 
        system graph
    """

    def __init__(self, 
        blocks=None, 
        connections=None,
        events=None,
        tolerance_fpi=SIM_TOLERANCE_FPI, 
        iterations_max=SIM_ITERATIONS_MAX
        ):

        #internal integration engine -> initialized later
        self.engine = None

        #flag to set block (subsystem) active
        self._active = True

        #error tolerance for alg. loop solver
        self.tolerance_fpi = tolerance_fpi

        #max iterations for internal alg. loop solver
        self.iterations_max = iterations_max

        #operators for algebraic and dynamic components (not here)
        self.op_alg = None
        self.op_dyn = None

        #internal graph representation -> initialized later
        self.graph = None
        self._graph_dirty = False

        #structure version of the blocks the graph was assembled at
        self._structure_version = Block._structure_version

        #internal algebraic loop solvers -> initialized later
        self.boosters = None

        #internal connecions
        self.connections = list(connections) if connections else []

        #collect and organize internal blocks
        self.blocks    = []
        self.interface = None

        if blocks:
            for block in blocks:
                if isinstance(block, Interface):

                    if self.interface is not None:
                        #interface block is already defined
                        raise ValueError("Subsystem can only have one 'Interface' block!")

                    self.interface = block
                else:
                    #regular blocks
                    self.blocks.append(block)

        #check if interface is defined
        if self.interface is None:
            raise ValueError("Subsystem 'blocks' list needs to contain 'Interface' block!")


        #collect events if specified
        self._events = [] if events is None else events

        #assemble internal graph
        self._assemble_graph()


    def __len__(self):
        """Check if the Subsystem has algebraic passthrough by quering 
        the graph for an algebraic path from the interface to itself.
        """
        if self._graph_stale:
            self._assemble_graph()
        is_alg = self.graph.is_algebraic_path(self.interface, self.interface)
        return int(is_alg)


    def __call__(self):
        """Recursively get the subsystems internal states of engines 
        (if available) of all internal blocks and nested subsystems 
        and the subsystem inputs and outputs as arrays for use outside. 

        Either for monitoring, postprocessing or event detection. 
        In any case this enables easy access to the current block state.
        """
        _inputs  = self.interface.outputs.to_array()
        _outputs = self.interface.inputs.to_array()
        _states  = []
        for block in self.blocks:
            _i, _o, _s = block()
            _states.append(_s)
        return _inputs, _outputs, np.hstack(_states)


    def __contains__(self, other):
        """Check if blocks and connections are already part of the subsystem

        Paramters
        ---------
        other : obj
            object to check if its part of subsystem

        Returns
        -------
        bool
        """
        return other in self.blocks or other in self.connections


    # adding and removing system components ---------------------------------------------------

    def add_block(self, block):
        """Adds a new block to the subsystem.

        This works dynamically for running simulations.

        Parameters
        ----------
        block : Block
            block to add to the subsystem
        """
        if block in self.blocks:
            raise ValueError(f"block {block} already part of subsystem")

        #initialize solver if available
        if hasattr(self, '_Solver'):
            block.set_solver(self._Solver, self._solver_parent, **self._solver_args)
            if block.engine:
                self._blocks_dyn.append(block)

        self.blocks.append(block)

        if self.graph:
            self._graph_dirty = True


    def remove_block(self, block):
        """Removes a block from the subsystem.

        This works dynamically for running simulations.

        Parameters
        ----------
        block : Block
            block to remove from the subsystem
        """
        if block not in self.blocks:
            raise ValueError(f"block {block} not part of subsystem")

        self.blocks.remove(block)

        #remove from dynamic list
        if hasattr(self, '_blocks_dyn') and block in self._blocks_dyn:
            self._blocks_dyn.remove(block)

        if self.graph:
            self._graph_dirty = True


    def add_connection(self, connection):
        """Adds a new connection to the subsystem.

        This works dynamically for running simulations.

        Parameters
        ----------
        connection : Connection
            connection to add to the subsystem
        """
        if connection in self.connections:
            raise ValueError(f"{connection} already part of subsystem")

        self.connections.append(connection)

        if self.graph:
            self._graph_dirty = True


    def remove_connection(self, connection):
        """Removes a connection from the subsystem.

        This works dynamically for running simulations.

        Parameters
        ----------
        connection : Connection
            connection to remove from the subsystem
        """
        if connection not in self.connections:
            raise ValueError(f"{connection} not part of subsystem")

        self.connections.remove(connection)

        if self.graph:
            self._graph_dirty = True


    def add_event(self, event):
        """Adds an event to the subsystem.

        This works dynamically for running simulations.

        Parameters
        ----------
        event : Event
            event to add to the subsystem
        """
        if event in self._events:
            raise ValueError(f"{event} already part of subsystem")

        self._events.append(event)


    def remove_event(self, event):
        """Removes an event from the subsystem.

        This works dynamically for running simulations.

        Parameters
        ----------
        event : Event
            event to remove from the subsystem
        """
        if event not in self._events:
            raise ValueError(f"{event} not part of subsystem")

        self._events.remove(event)


    # subsystem graph assembly --------------------------------------------------------------

    def _assemble_graph(self):
        """Assemble internal graph of subsystem for fast
        algebraic evaluation during simulation.
        """

        #reset all block inputs to clear stale values from removed connections
        for block in self.blocks:
            block.inputs.reset()

        #resolve all port indices against the current registers of the blocks
        for con in self.connections:
            con.resolve_ports()

        self.graph = Graph([*self.blocks, self.interface], self.connections)
        self._graph_dirty = False
        self._structure_version = Block._structure_version

        #create boosters for loop closing connections
        if self.graph.has_loops:
            self.boosters = [
                ConnectionBooster(conn) for conn in self.graph.loop_closing_connections()
            ]


    @property
    def _graph_stale(self):
        """The internal graph needs a rebuild, because blocks or connections
        were added or removed, or a block changed its structure.
        """
        return self._graph_dirty or self._structure_version != Block._structure_version


    # methods for access to metadata --------------------------------------------------------

    @property
    def size(self):
        """Get size information from subsystem, recursively assembled 
        from internal blocks, including nested subsystems.

        Returns
        -------
        sizes : tuple[int]
            size of block (number of all internal blocks) 
            and number of internal states (from internal engines)
        """
        total_n, total_nx = 0, 0
        for block in self.blocks:
            n, nx = block.size
            total_n += n
            total_nx += nx
        return total_n, total_nx


    # visualization -------------------------------------------------------------------------

    def plot(self, *args, **kwargs):
        """Plot the simulation results by calling all the blocks 
        that have visualization capabilities such as the 'Scope' 
        and 'Spectrum'.

        Parameters
        ----------
        args : tuple
            args for the plot methods
        kwargs : dict
            kwargs for the plot method
        """
        for block in self.blocks:
            block.plot(*args, **kwargs)


    # extracting data -----------------------------------------------------------------------

    @deprecated(version="1.0.0", reason="its against pathsims philosophy")
    def collect(self):
        """Aggregate results from internal blocks."""
        for block in self.blocks:
            yield from block.collect()


    # system management ---------------------------------------------------------------------

    def reset(self):
        """Reset the subsystem interface and all internal blocks"""

        #reset interface
        self.interface.reset()

        #reset internal blocks
        for block in self.blocks:
            block.reset()


    @staticmethod
    def _checkpoint_key(type_name, type_counts):
        """Generate a deterministic checkpoint key from block/event type
        and occurrence index (e.g. 'Integrator_0', 'Scope_1').
        """
        idx = type_counts.get(type_name, 0)
        type_counts[type_name] = idx + 1
        return f"{type_name}_{idx}"


    def to_checkpoint(self, prefix, recordings=False):
        """Serialize subsystem state by recursively checkpointing internal blocks.

        Parameters
        ----------
        prefix : str
            key prefix for NPZ arrays (assigned by simulation)
        recordings : bool
            include recording data (for Scope blocks)

        Returns
        -------
        json_data : dict
            JSON-serializable metadata
        npz_data : dict
            numpy arrays keyed by path
        """
        json_data = {
            "type": self.__class__.__name__,
            "active": self._active,
            "blocks": [],
        }
        npz_data = {}

        #checkpoint interface block
        if_json, if_npz = self.interface.to_checkpoint(f"{prefix}/interface", recordings=recordings)
        json_data["interface"] = if_json
        npz_data.update(if_npz)

        #checkpoint internal blocks by type + insertion order
        type_counts = {}
        for block in self.blocks:
            key = f"{prefix}/{self._checkpoint_key(block.__class__.__name__, type_counts)}"
            b_json, b_npz = block.to_checkpoint(key, recordings=recordings)
            b_json["_key"] = key
            json_data["blocks"].append(b_json)
            npz_data.update(b_npz)

        #checkpoint subsystem-level events
        if self._events:
            evt_jsons = []
            for i, event in enumerate(self._events):
                evt_prefix = f"{prefix}/evt_{i}"
                e_json, e_npz = event.to_checkpoint(evt_prefix)
                evt_jsons.append(e_json)
                npz_data.update(e_npz)
            json_data["events"] = evt_jsons

        return json_data, npz_data


    def load_checkpoint(self, prefix, json_data, npz):
        """Restore subsystem state by recursively loading internal blocks.

        Parameters
        ----------
        prefix : str
            key prefix for NPZ arrays (assigned by simulation)
        json_data : dict
            subsystem metadata from checkpoint JSON
        npz : dict-like
            numpy arrays from checkpoint NPZ
        """
        #verify type
        if json_data["type"] != self.__class__.__name__:
            raise ValueError(
                f"Checkpoint type mismatch: expected '{self.__class__.__name__}', "
                f"got '{json_data['type']}'"
            )

        self._active = json_data["active"]

        #restore interface block
        if "interface" in json_data:
            self.interface.load_checkpoint(f"{prefix}/interface", json_data["interface"], npz)

        #restore internal blocks by type + insertion order
        block_data = {b["_key"]: b for b in json_data.get("blocks", [])}
        type_counts = {}
        for block in self.blocks:
            key = f"{prefix}/{self._checkpoint_key(block.__class__.__name__, type_counts)}"
            if key in block_data:
                block.load_checkpoint(key, block_data[key], npz)

        #restore subsystem-level events
        if self._events and "events" in json_data:
            for i, (event, evt_data) in enumerate(zip(self._events, json_data["events"])):
                event.load_checkpoint(f"{prefix}/evt_{i}", evt_data, npz)


    def on(self):
        """Activate the subsystem and all internal blocks, sets the boolean
        evaluation flag to 'True'.
        """
        self._active = True
        for block in self.blocks: 
            block.on()
    

    def off(self):
        """Deactivate the subsystem and all internal blocks, sets the boolean
        evaluation flag to 'False'. Also resets the subsystem.
        """
        self._active = False
        for block in self.blocks: 
            block.off()
        self.reset()


    def linearize(self, t):
        """Linearize the algebraic and dynamic components of the internal blocks.

        This is done by linearizing the internal 'Operator' and 'DynamicOperator' 
        instances of all the internal blocks of the subsystem in the current system 
        operating point. The operators create 1st order taylor approximations 
        internally and use them on subsequent calls after linearization.
    
        Recursively traverses down the hierarchy for nested subsystems and linearizes 
        all of them.

        Parameters
        ----------
        t : float
            evaluation time

        Returns
        -------
        A, B, C, D : np.ndarray
            local state space model of the subsystem, see 'to_statespace'
        """
        for block in self.blocks:
            block.linearize(t)

        return self.to_statespace(t)


    def delinearize(self):
        """Revert the linearization of the internal blocks."""
        for block in self.blocks:
            block.delinearize()


    def to_statespace(self, t):
        """Return the linear state space model of the subsystem, seen from
        its interface, in the current operating point.

        The interface already designates what is an input and what is an
        output, so unlike 'Simulation.to_statespace' no break and tap points
        have to be given. This makes the subsystem boundary the natural place
        to linearize a part of a model.

        Since a 'Subsystem' is a 'Block', the result composes: a subsystem
        nested inside another system contributes its assembled model there,
        and hierarchies linearize hierarchically.

        Note
        ----
        This is a pure query, the internal blocks keep evaluating their
        original functions afterwards.

        Parameters
        ----------
        t : float
            evaluation time

        Returns
        -------
        A, B, C, D : np.ndarray
            state space model of the subsystem, shaped (nx,nx), (nx,nu),
            (ny,nx), (ny,nu)

        Raises
        ------
        LinearizationError
            if an internal block has no linear model, or if the subsystem is
            not well posed
        """

        #the interface outputs feed the internal blocks, so one external input
        #per interface output port, driving every port it fans out to
        n_u = len(self.interface.outputs.to_array())
        in_cols = [[] for _ in range(n_u)]
        for con in self.connections:
            if con.source.block is not self.interface:
                continue
            for trg in con.targets:
                for src, dst in zip(
                    con.source._get_output_indices(), trg._get_input_indices()
                    ):
                    in_cols[int(src)].append((trg.block, int(dst)))

        #the interface inputs collect the internal blocks, so one output row
        #per interface input port, tapped at whatever drives it
        n_y = len(self.interface.inputs.to_array())
        out_rows = [None] * n_y
        for con in self.connections:
            for trg in con.targets:
                if trg.block is not self.interface:
                    continue
                for src, dst in zip(
                    con.source._get_output_indices(), trg._get_input_indices()
                    ):
                    out_rows[int(dst)] = (con.source.block, int(src))

        A, B, C, D, _ = assemble_from_ports(
            [*self.blocks, self.interface], self.connections,
            in_cols, out_rows, t
            )

        return A, B, C, D


    def loop_gains(self, t):
        """Linearized loop gains of the algebraic cycles inside the subsystem
        and inside nested subsystems, in the current operating point.

        This is a pure query, see 'optim.linearization.loop_gains'.

        Parameters
        ----------
        t : float
            evaluation time

        Returns
        -------
        gains : list[LoopGain]
            one entry per algebraic cycle
        """
        gains = loop_gains(self.graph, t)
        for block in self.blocks:
            if isinstance(block, Subsystem):
                gains.extend(block.loop_gains(t))
        return gains


    # methods for discrete event management -------------------------------------------------

    @property
    def events(self):
        """Recursively collect and return events spawned by the 
        internal blocks of the subsystem, for discrete time 
        blocks such as triggers / comparators, clocks, etc.
        """
        _all_events = self._events.copy()
        for block in self.blocks:
            _all_events.extend(block.events)
        return _all_events


    # methods for inter-block data transfer -------------------------------------------------

    @property    
    def inputs(self):
        return self.interface.outputs

    @property
    def outputs(self):
        return self.interface.inputs


    @property
    def state(self):
        """Expose the states of the internal dynamic blocks as a single vector,
        in the order of '_blocks_dyn'.

        Note
        ----
        A 'Subsystem' only carries a dummy engine, it does not integrate
        anything itself. Its state lives in the internal blocks, so the
        inherited 'Block.state' would report the untouched dummy state instead.
        Nested subsystems recurse through this same property.

        Returns
        -------
        state : None | np.ndarray
            concatenated states of the internal dynamic blocks, or 'None' if
            the subsystem has no dynamic blocks
        """
        _blocks_dyn = getattr(self, "_blocks_dyn", None)
        if not _blocks_dyn:
            return None
        return np.concatenate([np.atleast_1d(b.state) for b in _blocks_dyn])


    @state.setter
    def state(self, val):
        """Distribute a global state vector back onto the internal dynamic
        blocks, in the same order the getter collects it.

        Parameters
        ----------
        val : float, np.ndarray
            state vector to distribute over the internal dynamic blocks
        """
        _blocks_dyn = getattr(self, "_blocks_dyn", None)
        if not _blocks_dyn:
            return

        _val, i = np.atleast_1d(val), 0
        for b in _blocks_dyn:
            n = len(np.atleast_1d(b.state))
            b.state = _val[i:i+n]
            i += n


    def get_all(self):
        """Retrieve the subsystem inputs and outputs and the recursively
        collected states of the internal blocks.

        Returns
        -------
        inputs : array
            subsystem input register
        outputs : array
            subsystem output register
        states : array
            internal states of all blocks of the subsystem
        """
        return self()


    def derivative(self, t):
        """Return the time derivatives of the internal dynamic blocks,
        concatenated in the same order as 'state'.

        Blocks that do not define a derivative contribute zeros, so the result
        always matches the length of the state vector.

        Parameters
        ----------
        t : float
            evaluation time

        Returns
        -------
        dxdt : None | np.ndarray
            time derivative of the subsystem state, or 'None' if the subsystem
            has no dynamic blocks
        """
        _blocks_dyn = getattr(self, "_blocks_dyn", None)
        if not _blocks_dyn:
            return None

        #the parent may have supplied new inputs after evaluating our outputs
        self.update(t)

        _derivatives = []
        for b in _blocks_dyn:
            _d = b.derivative(t)
            if _d is None:
                _derivatives.append(np.zeros(len(np.atleast_1d(b.state))))
            else:
                _derivatives.append(np.atleast_1d(_d))
        return np.concatenate(_derivatives)


    # methods for data recording ------------------------------------------------------------

    @property
    def _samples_outputs(self):
        """Sampling changes the outputs if it does for an internal block"""
        return any(block._samples_outputs for block in self.blocks)


    def sample(self, t, dt):
        """Update the internal connections again and sample data from
        the internal blocks that implement the 'sample' method.
    
        Parameters
        ----------
        t : float
            evaluation time
        dt : float
            integration timestep 
        """

        #record data if required
        for block in self.blocks:
            block.sample(t, dt)


    # methods for block output and state updates --------------------------------------------

    def update(self, t):
        """Update the instant time components of the internal blocks
        to evaluate the (distributed) system equation.

        Parameters
        ----------
        t : float
            evaluation time
        """

        #lazy graph rebuild if dirty
        if self._graph_stale:
            self._assemble_graph()

        #evaluate DAG
        self._dag(t)

        #algebraic loops -> solve them
        if self.graph.has_loops:
            self._loops(t)

        
    def _dag(self, t):
        """Update the directed acyclic graph components of the system.
        
        Parameters
        ----------
        t : float
            evaluation time for system function
        """

        #update interface outgoing connections
        for connection in self.graph.outgoing_connections(self.interface):
            if connection: connection.update()

        #perform gauss-seidel iterations without error checking
        for _, blocks_dag, connections_dag in self.graph.dag():

            #update blocks at algebraic depth
            for block in blocks_dag:
                if block: block.update(t)

            #update connenctions at algebraic depth (data transfer)
            for connection in connections_dag:
                if connection: connection.update()


    def _loops(self, t):
        """Perform the algebraic loop solve of the subsystem using accelerated 
        fixed-point iterations on the broken loop directed graph.
        
        Parameters
        ----------
        t : float
            evaluation time for system function
        """

        #reset accelerators of loop closing connections
        for con_booster in self.boosters:
            con_booster.reset()

        #perform solver iterations on algebraic loops
        for iteration in range(1, self.iterations_max):
            
            #iterate DAG depths of broken loops
            for depth, blocks_loop, connections_loop in self.graph.loop():

                #update blocks at algebraic depth
                for block in blocks_loop:
                    if block: block.update(t)

                #step accelerated connenctions at algebraic depth (data transfer)
                for connection in connections_loop:
                    if connection: connection.update()

            #step boosters of loop closing connections
            max_err = 0.0
            for con_booster in self.boosters:
                err = con_booster.update()
                if err > max_err:
                    max_err = err
                       
            #check convergence after first iteration
            if max_err <= self.tolerance_fpi:
                return

        #not converged -> error
        raise RuntimeError(
            "algebraic loop in 'Subsystem' not converged (iters: {}, err: {})".format(
                self.iterations_max, max_err)
            )
        

    # methods for blocks with integration engines -------------------------------------------

    def solve(self, t, dt):
        """Advance solution of implicit update equation 
        for internal blocks.

        Parameters
        ----------
        t : float
            evaluation time 
        dt : float
            timestep
    
        Returns
        -------
        max_error : float
            maximum error of implicit update equaiton
        """
        #refresh internal inputs for the current implicit stage
        self.update(t)

        max_error = 0.0
        for block in self._blocks_dyn:
            if not block: continue
            err = block.solve(t, dt)
            if err > max_error:
                max_error = err
        return max_error


    def step(self, t, dt):
        """Explicit component of timestep for internal blocks 
        including error propagation.

        Notes
        ----- 
        This is pretty much an exact copy of the '_step' method 
        from the 'Simulation' class.

        Parameters
        ---------- 
        t : float
            evaluation time 
        dt : float
            timestep

        Returns
        -------
        success : bool
            indicator if the timestep was successful
        max_error : float
            maximum local truncation error from integration
        scale : float
            rescale factor for timestep
        """

        #refresh internal inputs for the current explicit stage
        self.update(t)

        #initial timestep rescale and error estimate
        success, max_error_norm, min_scale = True, 0.0, None

        #step blocks and get error estimates if available
        for block in self._blocks_dyn:

            #skip inactive internal blocks
            if not block: continue

            suc, err_norm, scl = block.step(t, dt)

            #check solver stepping success
            if not suc:
                success = False

            #update error tracking
            if err_norm > max_error_norm:
                max_error_norm = err_norm

            #track minimum relevant scale directly (avoids list allocation)
            if scl is not None:
                if min_scale is None or scl < min_scale:
                    min_scale = scl

        return success, max_error_norm, min_scale if min_scale is not None else 1.0


    def set_solver(self, Solver, parent, **solver_args):
        """Initialize all blocks with solver for numerical integration
        and additional args for the solver such as tolerances, etc.

        If blocks already have solvers, change the numerical integrator
        to the 'Solver' class.

        Parameters
        ----------
        Solver : Solver
            numerical solver definition
        parent : Solver
            numerical solver instance as parent
        solver_args : dict
            args to initialize solver with
        """

        #cache solver info for dynamic block additions
        self._Solver = Solver
        self._solver_parent = parent
        self._solver_args = solver_args

        #set integration engines and assemble list of dynamic blocks
        self._blocks_dyn = []
        for block in self.blocks:
            block.set_solver(Solver, parent, **solver_args)
            if block.engine:
                self._blocks_dyn.append(block)

        #only set dummy engine if subsystem has dynamic blocks
        #this prevents purely algebraic subsystems from being treated as dynamic
        if self._blocks_dyn:
            self.engine = Solver(parent=parent, **solver_args)
        else:
            self.engine = None


    def revert(self):
        """revert the internal blocks to the state 
        of the previous timestep 
        """
        for block in self._blocks_dyn:
            if block: block.revert()


    def buffer(self, dt):
        """buffer internal states of blocks with 
        internal integration engines 
        
        Parameters
        ----------
        dt : float
            evaluation time for buffering    
        """
        for block in self._blocks_dyn:
            if block: block.buffer(dt)
