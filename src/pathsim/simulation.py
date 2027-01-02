#########################################################################################
##
##                               MAIN SIMULATION ENGINE
##                                   (simulation.py)
##
##                This module contains the simulation class that manages
##            the blocks, connections, events and specific simulation methods.
##
#########################################################################################

# IMPORTS ===============================================================================

import json
import warnings

import numpy as np

import time
import datetime
import logging

from pathsim import __version__

from ._constants import (
    SIM_TIMESTEP,
    SIM_TIMESTEP_MIN,
    SIM_TIMESTEP_MAX,
    SIM_TOLERANCE_FPI,
    SIM_TOLERANCE_FPI_REL,
    SIM_ITERATIONS_MAX,
    LOG_ENABLE
    )

from .optim.booster import ConnectionBooster, solve_loops
from .optim.anderson import Anderson
from .optim.linearization import assemble_statespace
from .optim import convergence

from .utils.graph import Graph
from .utils.analysis import Timer
from .utils.deprecation import deprecated
from .utils.portreference import PortReference
from .utils.progresstracker import ProgressTracker
from .utils.diagnostics import Diagnostics, ConvergenceTracker, StepTracker
from .utils.logger import LoggerManager, SwitchedLogger

from .solvers import SSPRK22, SteadyState

from .blocks._block import Block
from .blocks.lti import StateSpace

from .events._event import Event

from .connection import Connection
from .exceptions import StopSimulation, ConvergenceError, TimestepError, LinearizationError


# TRANSIENT SIMULATION CLASS ============================================================

class Simulation:
    """Class that performs transient analysis of the dynamical system, defined by the 
    blocks and connecions. It manages all the blocks and connections and the timestep update.

    The global system equation is evaluated by fixed point iteration, so the information from 
    each timestep gets distributed within the entire system and is available for all blocks at 
    all times.

    The minimum number of fixed-point iterations 'iterations_min' is set to 'None' by default 
    and then the length of the longest internal signal path (with passthrough) is used as the 
    estimate for minimum number of iterations needed for the information to reach all instant 
    time blocks in each timestep. Dont change this unless you know that the actual path is 
    shorter or something similar that prohibits instant time information flow. 

    The fixed-point iterations of the algebraic loops and of the implicit update equations 
    have converged when the deviation of every unknown is within 'tolerance_fpi + tolerance_fpi_rel * |x|', 
    in the same form as the step size control with 'tolerance_lte_abs' and 'tolerance_lte_rel'. 
    The deviation is the Newton correction for a block that provides a Jacobian to its engine 
    and the fixed-point residual otherwise, see 'NewtonAnderson'.

    Multiple numerical integrators are implemented in the 'pathsim.solvers' module. 
    The default solver is a fixed timestep 2nd order Strong Stability Preserving Runge Kutta 
    (SSPRK22) method which is quite fast and has ok accuracy, especially if you are forced to 
    take small steps to cover the behaviour of forcing functions. Adaptive timestepping and 
    implicit integrators are also available.
    
    Manages an event handling system based on zero crossing detection. Uses 'Event' objects 
    to monitor solver states of stateful blocks and applys transformations on the state in 
    case an event is detected. 

    Example
    -------

    This is how to setup a simple system simulation using the 'Simulation' class:

    .. code-block:: python
        
        import numpy as np

        from pathsim import Simulation, Connection
        from pathsim.blocks import Source, Integrator, Scope

        src = Source(lambda t: np.cos(2*np.pi*t))
        itg = Integrator()
        sco = Scope(labels=["source", "integrator"])
        
        sim = Simulation(
            blocks=[src, itg, sco],
            connections=[
                Connection(src[0], itg[0], sco[0]),
                Connection(itg[0], sco[1])    
                ],
            dt=0.01
            )

        sim.run(4)
        sim.plot()

    Parameters
    ----------
    blocks : list[Block] 
        blocks that define the system
    connections : list[Connection] 
        connections that connect the blocks
    events : list[Event]
        list of event trackers (zero crossing detection, schedule, etc.)
    dt : float
        transient simulation timestep in time units, 
        default see ´SIM_TIMESTEP´ in ´_constants.py´
    dt_min : float
        lower bound for transient simulation timestep, 
        default see ´SIM_TIMESTEP_MIN´ in ´_constants.py´;
        the minimum adaptive timestep is the larger one of 'dt_min' and
        the spacing of the floating point numbers at the time, a timestep
        at this minimum that the error control rejects raises
        'TimestepError', one whose implicit solve does not converge
        raises 'ConvergenceError', and an event within it is resolved at
        its end
    dt_max : float
        upper bound for transient simulation timestep, 
        default see ´SIM_TIMESTEP_MAX´ in ´_constants.py´
    Solver : Solver 
        ODE solver class for numerical integration from ´pathsim.solvers´,
        default is ´pathsim.solvers.ssprk22.SSPRK22´ (2nd order expl. Runge Kutta)
    tolerance_fpi : float
        absolute tolerance for convergence of algebraic loops 
        and internal optimizers of implicit ODE solvers, 
        default see ´SIM_TOLERANCE_FPI´ in ´_constants.py´
    tolerance_fpi_rel : float
        relative tolerance for convergence of algebraic loops 
        and internal optimizers of implicit ODE solvers, 
        default see ´SIM_TOLERANCE_FPI_REL´ in ´_constants.py´
    iterations_max : int
        maximum allowed number of iterations for implicit ODE 
        solver optimizers and algebraic loop solver, 
        default see ´SIM_ITERATIONS_MAX´ in ´_constants.py´
    log : bool | string
        flag to enable logging, default see ´LOG_ENABLE´ in ´_constants.py´
        (alternatively a path to a log file can be specified)
    diagnostics : bool | str
        convergence diagnostics of the loop solver, the implicit solver and
        the step error control; ´True´ keeps a snapshot of the last successful
        timestep in ´diagnostics´, ´"history"´ in addition keeps the snapshots
        of all timesteps, see ´diagnostics_history´. A snapshot has the observed
        contraction rates of the fixed-point iterations, and the snapshot of an
        iteration that fails with an error carries its linearized analysis,
        see ´optim.convergence´
    solver_kwargs : dict
        additional parameters for numerical solvers such as absolute 
        (´tolerance_lte_abs´) and relative (´tolerance_lte_rel´) tolerance, 
        defaults are defined in ´_constants.py´

    Attributes
    ----------
    time : float
        global simulation time, starting at ´0.0´
    graph : Graph
        internal graph representation for fast system funcion evluations 
        using DAG with algebraic depths
    boosters : None | list[ConnectionBooster]
        list of boosters (fixed point accelerators) that wrap algebraic 
        loop closing connections assembled from the system graph
    engine : Solver
        global integrator (ODE solver) instance serving as a dummy to 
        get attributes and access to intermediate evaluation stages
    logger : logging.Logger
        global simulation logger
    _blocks_dyn : list[Block]
        blocks with internal ´Solver´ instances (stateful)
    _blocks_evt : list[Block]
        blocks with internal events (discrete time, eventful)
    _active : bool
        flag for setting the simulation as active, used for interrupts
    """

    def __init__(
        self,
        blocks=None,
        connections=None,
        events=None,
        dt=SIM_TIMESTEP,
        dt_min=SIM_TIMESTEP_MIN,
        dt_max=SIM_TIMESTEP_MAX,
        Solver=SSPRK22,
        tolerance_fpi=SIM_TOLERANCE_FPI,
        tolerance_fpi_rel=SIM_TOLERANCE_FPI_REL,
        iterations_max=SIM_ITERATIONS_MAX,
        log=LOG_ENABLE,
        diagnostics=False,
        **solver_kwargs
        ):

        #system definition
        self.blocks      = []
        self.connections = []
        self.events      = []

        #simulation timestep and bounds
        self.dt     = dt
        self.dt_min = dt_min
        self.dt_max = dt_max

        #numerical integrator to be used (class definition)
        self.Solver = Solver

        #numerical integrator instance
        self.engine = Solver()

        #internal system graph -> initialized later
        self.graph = None
        self._graph_dirty = False

        #structure version of the blocks the graph was assembled at
        self._structure_version = Block._structure_version

        #internal algebraic loop solvers -> initialized later
        self.boosters = None

        #solver parameters, with the tolerances of the fixed point loop and implicit solver
        self.solver_kwargs = {
            "tolerance_fpi": tolerance_fpi, 
            "tolerance_fpi_rel": tolerance_fpi_rel, 
            **solver_kwargs
            }

        #iterations for fixed-point loop
        self.iterations_max = iterations_max

        #enable logging flag
        self.log = log

        #initial simulation time
        self.time = 0.0

        #collection of blocks with internal ODE solvers
        self._blocks_dyn = []

        #collection of blocks with internal events
        self._blocks_evt = []

        #flag for setting the simulation active
        self._active = True

        #flag to suppress the sampling of recording blocks (used during 
        #shooting iterations)
        self._recording_enabled = True

        #time of the last system evaluation that is still current: nothing
        #changed the blocks since, so a first explicit stage at that time can
        #reuse it; 'None' if there is none
        self._evaluated = None

        #convergence trackers for the three solver loops
        self._loop_tracker = ConvergenceTracker()
        self._solve_tracker = ConvergenceTracker()
        self._step_tracker = StepTracker()

        #diagnostics snapshot (None when disabled)
        self.diagnostics = Diagnostics() if diagnostics else None

        #diagnostics history (list of snapshots per timestep)
        self._diagnostics_history = [] if diagnostics == "history" else None

        #initialize logging, the loggers of the package share one output,
        #which a simulation that logs sets, the messages of a simulation
        #follow its own 'log'
        logger_mgr = LoggerManager()
        if self.log:
            logger_mgr.configure(
                enabled=True,
                output=self.log if isinstance(self.log, str) else None,
                level=logging.INFO,
                date_format='%H:%M:%S'
                )
        self.logger = SwitchedLogger(logger_mgr.get_logger("simulation"), self)
        self.logger.info(f"LOGGING (log: {self.log})")

        #prepare and add blocks (including internal events)
        if blocks is not None:
            for block in blocks:
                self.add_block(block)

        #check and add connections
        if connections is not None:
            for connection in connections:
                self.add_connection(connection)

        #check and add events
        if events is not None:
            for event in events:
                self.add_event(event)

        #check if blocks from connections are in simulation
        self._check_blocks_are_managed()

        #assemble the system graph for simulation
        self._assemble_graph()


    def __contains__(self, other):
        """Check if blocks, connections or events are 
        already part of the simulation 

        Paramters
        ---------
        other : obj
            object to check if its part of simulation

        Returns
        -------
        bool
        """
        return (
            other in self.blocks or
            other in self.connections or
            other in self.events
            )


    def __bool__(self):
        """Boolean evaluation of Simulation instances

        Returns
        -------
        active : bool
            is the simulation active
        """
        return self._active


    # methods for access to metadata ----------------------------------------------

    @property
    def diagnostics_history(self):
        """Diagnostics snapshots of all successful timesteps so far, in the
        order of time, recorded with ´diagnostics="history"´

        Returns
        -------
        history : tuple[Diagnostics] | None
            one snapshot per successful timestep, ´None´ if the history is
            not recorded
        """
        if self._diagnostics_history is None:
            return None
        return tuple(self._diagnostics_history)


    @property
    def size(self):
        """Get size information of the simulation, such as total number 
        of blocks and dynamic states, with recursive retrieval from subsystems

        Returns
        -------
        sizes : tuple[int]
            size of simulation (number of blocks) and number 
            of internal states (from internal engines)
        """
        total_n, total_nx = 0, 0
        for block in self.blocks:
            n, nx = block.size
            total_n += n
            total_nx += nx
        return total_n, total_nx


    # visualization ---------------------------------------------------------------

    def plot(self, *args, **kwargs):
        """Plot the simulation results by calling all the blocks 
        that have visualization capabilities such as the 'Scope' 
        and 'Spectrum'.

        This is a quality of life method. Blocks can be visualized 
        individually due to the object oriented nature, but it might 
        be nice to just call the plot metho globally and look at all 
        the results at once. Also works for models loaded from an 
        external file.

        Parameters
        ----------
        args : tuple
            args for the plot methods
        kwargs : dict
            kwargs for the plot method
        """
        for block in self.blocks:
            if block: block.plot(*args, **kwargs)


    # checkpoint methods ----------------------------------------------------------

    @staticmethod
    def _checkpoint_key(type_name, type_counts):
        """Generate a deterministic checkpoint key from block/event type
        and occurrence index (e.g. 'Integrator_0', 'Scope_1').

        Parameters
        ----------
        type_name : str
            class name of the block or event
        type_counts : dict
            running counter per type name, mutated in place

        Returns
        -------
        key : str
            deterministic checkpoint key
        """
        idx = type_counts.get(type_name, 0)
        type_counts[type_name] = idx + 1
        return f"{type_name}_{idx}"


    def save_checkpoint(self, path, recordings=True):
        """Save simulation state to checkpoint files (JSON + NPZ).

        Creates two files: {path}.json (structure/metadata) and
        {path}.npz (numerical data). Blocks and events are keyed by
        type and insertion order for deterministic cross-instance matching.

        Parameters
        ----------
        path : str
            base path without extension
        recordings : bool
            include scope/spectrum recording data (default: True)
        """
        #strip extension if provided
        if path.endswith('.json') or path.endswith('.npz'):
            path = path.rsplit('.', 1)[0]

        #simulation metadata
        checkpoint = {
            "version": "1.0.0",
            "pathsim_version": __version__,
            "created": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "simulation": {
                "time": self.time,
                "dt": self.dt,
                "dt_min": self.dt_min,
                "dt_max": self.dt_max,
                "solver": self.Solver.__name__,
                "tolerance_fpi": self.solver_kwargs["tolerance_fpi"],
                "tolerance_fpi_rel": self.solver_kwargs["tolerance_fpi_rel"],
                "iterations_max": self.iterations_max,
            },
            "blocks": [],
            "events": [],
        }

        npz_data = {}

        #checkpoint all blocks (keyed by type + insertion index)
        type_counts = {}
        for block in self.blocks:
            key = self._checkpoint_key(block.__class__.__name__, type_counts)
            b_json, b_npz = block.to_checkpoint(key, recordings=recordings)
            b_json["_key"] = key
            checkpoint["blocks"].append(b_json)
            npz_data.update(b_npz)

        #checkpoint external events (keyed by type + insertion index)
        type_counts = {}
        for event in self.events:
            key = self._checkpoint_key(event.__class__.__name__, type_counts)
            e_json, e_npz = event.to_checkpoint(key)
            e_json["_key"] = key
            checkpoint["events"].append(e_json)
            npz_data.update(e_npz)

        #write files
        with open(f"{path}.json", "w", encoding="utf-8") as f:
            json.dump(checkpoint, f, indent=2, ensure_ascii=False)

        np.savez(f"{path}.npz", **npz_data)


    def load_checkpoint(self, path):
        """Load simulation state from checkpoint files (JSON + NPZ).

        Restores simulation time and all block/event states from a
        previously saved checkpoint. Matching is based on block/event
        type and insertion order, so the simulation must be constructed
        with the same block types in the same order.

        Parameters
        ----------
        path : str
            base path without extension
        """
        #strip extension if provided
        if path.endswith('.json') or path.endswith('.npz'):
            path = path.rsplit('.', 1)[0]

        #read files
        with open(f"{path}.json", "r", encoding="utf-8") as f:
            checkpoint = json.load(f)

        npz = np.load(f"{path}.npz", allow_pickle=False)

        try:
            #version check
            cp_version = checkpoint.get("pathsim_version", "unknown")
            if cp_version != __version__:
                warnings.warn(
                    f"Checkpoint was saved with PathSim {cp_version}, "
                    f"current version is {__version__}"
                )

            #restore simulation state
            sim_data = checkpoint["simulation"]
            self.time = sim_data["time"]
            self.dt = sim_data["dt"]
            self.dt_min = sim_data["dt_min"]
            self.dt_max = sim_data["dt_max"]

            #solver type check
            if sim_data["solver"] != self.Solver.__name__:
                warnings.warn(
                    f"Checkpoint solver '{sim_data['solver']}' differs from "
                    f"current solver '{self.Solver.__name__}'"
                )

            #index checkpoint blocks by key
            block_data = {b["_key"]: b for b in checkpoint.get("blocks", [])}

            #restore blocks by type + insertion order
            type_counts = {}
            for block in self.blocks:
                key = self._checkpoint_key(block.__class__.__name__, type_counts)
                if key in block_data:
                    block.load_checkpoint(key, block_data[key], npz)
                else:
                    warnings.warn(
                        f"Block '{key}' not found in checkpoint"
                    )

            #index checkpoint events by key
            event_data = {e["_key"]: e for e in checkpoint.get("events", [])}

            #restore external events by type + insertion order
            type_counts = {}
            for event in self.events:
                key = self._checkpoint_key(event.__class__.__name__, type_counts)
                if key in event_data:
                    event.load_checkpoint(key, event_data[key], npz)
                else:
                    warnings.warn(
                        f"Event '{key}' not found in checkpoint"
                    )

        finally:
            npz.close()


    # adding system components ----------------------------------------------------

    def add_block(self, block):
        """Adds a new block to the simulation, initializes its local solver
        instance and collects internal events of the new block.

        This works dynamically for running simulations.

        Parameters
        ----------
        block : Block
            block to add to the simulation
        """

        #check if block already in block list
        if block in self.blocks:
            _msg = f"block {block} already part of simulation"
            self.logger.error(_msg)
            raise ValueError(_msg)

        #initialize numerical integrator of block with parent
        block.set_solver(self.Solver, self.engine, **self.solver_kwargs)

        #add to dynamic list if solver was initialized
        if block.engine:
            self._blocks_dyn.append(block)

        #add to eventful list if internal events
        if block.events:
            self._blocks_evt.append(block)

        #add block to global blocklist
        self.blocks.append(block)

        #mark graph for rebuild
        if self.graph:
            self._graph_dirty = True


    def remove_block(self, block):
        """Removes a block from the simulation.

        This works dynamically for running simulations. The graph
        is lazily rebuilt on the next simulation update.

        Parameters
        ----------
        block : Block
            block to remove from the simulation
        """

        #check if block is in block list
        if block not in self.blocks:
            _msg = f"block {block} not part of simulation"
            self.logger.error(_msg)
            raise ValueError(_msg)

        #remove from global blocklist
        self.blocks.remove(block)

        #remove from dynamic list
        if block in self._blocks_dyn:
            self._blocks_dyn.remove(block)

        #remove from eventful list
        if block in self._blocks_evt:
            self._blocks_evt.remove(block)

        #mark graph for rebuild
        if self.graph:
            self._graph_dirty = True


    def add_connection(self, connection):
        """Adds a new connection to the simulation and checks if
        the new connection overwrites any existing connections.

        This works dynamically for running simulations.

        Parameters
        ----------
        connection : Connection
            connection to add to the simulation
        """

        #check if connection already in connection list
        if connection in self.connections:
            _msg = f"{connection} already part of simulation"
            self.logger.error(_msg)
            raise ValueError(_msg)

        #add connection to global connection list
        self.connections.append(connection)

        #mark graph for rebuild
        if self.graph:
            self._graph_dirty = True


    def remove_connection(self, connection):
        """Removes a connection from the simulation.

        This works dynamically for running simulations. The graph
        is lazily rebuilt on the next simulation update.

        Parameters
        ----------
        connection : Connection
            connection to remove from the simulation
        """

        #check if connection is in connection list
        if connection not in self.connections:
            _msg = f"{connection} not part of simulation"
            self.logger.error(_msg)
            raise ValueError(_msg)

        #remove from global connection list
        self.connections.remove(connection)

        #mark graph for rebuild
        if self.graph:
            self._graph_dirty = True


    def add_event(self, event):
        """Checks and adds a new event to the simulation.

        This works dynamically for running simulations.

        Parameters
        ----------
        event : Event
            event to add to the simulation
        """

        #check if event already in event list
        if event in self.events:
            _msg = f"{event} already part of simulation"
            self.logger.error(_msg)
            raise ValueError(_msg)

        #add event to global event list
        self.events.append(event)


    def remove_event(self, event):
        """Removes an event from the simulation.

        This works dynamically for running simulations.

        Parameters
        ----------
        event : Event
            event to remove from the simulation
        """

        #check if event is in event list
        if event not in self.events:
            _msg = f"{event} not part of simulation"
            self.logger.error(_msg)
            raise ValueError(_msg)

        #remove from global event list
        self.events.remove(event)


    # system assembly -------------------------------------------------------------

    def _assemble_graph(self):
        """Build the internal graph representation for fast system function
        evaluation and algebraic loop resolution.
        """

        #reset all block inputs to clear stale values from removed connections
        for block in self.blocks:
            block.inputs.reset()

        #resolve all port indices so input/output registers are sized before
        #graph assembly evaluates block passthrough via len(block) and before
        #any block.update() runs (see Connection.resolve_ports)
        for con in self.connections:
            con.resolve_ports()

        #time the graph construction
        with Timer(verbose=False) as T:
            self.graph = Graph(self.blocks, self.connections)
        self._graph_dirty = False
        self._structure_version = Block._structure_version

        self._create_boosters()

        #log block summary
        num_dynamic = len(self._blocks_dyn)
        num_static = len(self.blocks) - num_dynamic
        num_eventful = len(self._blocks_evt)
        self.logger.info(
            f"BLOCKS (total: {len(self.blocks)}, dynamic: {num_dynamic}, "
            f"static: {num_static}, eventful: {num_eventful})"
            )

        #log graph info
        self.logger.info(
            "GRAPH (nodes: {}, edges: {}, alg. depth: {}, loop depth: {}, runtime: {})".format(
                *self.graph.size, *self.graph.depth, T
                )
            )


    # topological checks ----------------------------------------------------------

    def _check_blocks_are_managed(self):
        """Check whether the blocks that are part of the connections are 
        in the simulation block set ('self.blocks') and therefore managed 
        by the simulation.

        If not, there will be a warning in the logging.            
        """

        # Collect connection blocks
        conn_blocks = set()
        for conn in self.connections:
            conn_blocks.update(conn.get_blocks())

        # Check subset actively managed
        for blk in conn_blocks:
            if blk not in self.blocks:
                self.logger.warning(
                    f"{blk} in 'connections' but not in 'blocks'!"
                    )


    # solver management -----------------------------------------------------------

    def _create_boosters(self):
        """Create the boosters for the loop closing connections of the graph,
        with the tolerances of the simulation.
        """
        if self.graph.has_loops:
            self.boosters = [
                ConnectionBooster(
                    conn, 
                    self.solver_kwargs["tolerance_fpi"], 
                    self.solver_kwargs["tolerance_fpi_rel"]
                    ) 
                for conn in self.graph.loop_closing_connections()
            ]


    def _set_solver(self, Solver=None, **solver_kwargs):
        """Initialize all blocks with solver for numerical integration
        and tolerance for local truncation error ´tolerance_lte´.

        If blocks already have solvers, change the numerical integrator
        to the ´Solver´ class.

        Parameters
        ----------
        Solver : Solver
            numerical solver definition from ´pathsim.solvers´
        solver_kwargs : dict
            additional parameters for numerical solvers
        """

        #update global solver class
        if Solver is not None:
            self.Solver = Solver

        #update solver parmeters
        self.solver_kwargs.update(solver_kwargs)

        #initialize dummy engine to get solver attributes
        self.engine = self.Solver()

        #iterate all blocks and set integration engines with tolerances
        self._blocks_dyn = []
        for block in self.blocks:
            block.set_solver(self.Solver, self.engine, **self.solver_kwargs)

            #add dynamic blocks to list
            if block.engine:
                self._blocks_dyn.append(block)

        #the loop solvers take the tolerances from the solver parameters
        if self.graph is not None:
            self._create_boosters()

        #logging message
        self.logger.info(
            "SOLVER (dyn. blocks: {}) -> {} (adaptive: {}, explicit: {})".format(
                len(self._blocks_dyn),
                self.engine,
                self.engine.is_adaptive,
                self.engine.is_explicit
                )
            )


    # resetting -------------------------------------------------------------------

    def reset(self, time=0.0):
        """Reset the blocks to their initial state and the global time of 
        the simulation. 

        For recording blocks such as 'Scope', their recorded 
        data is also reset. 

        Resets linearization automatically, since resetting the blocks 
        resets their internal operators.

        Afterwards the system function is evaluated with '_update' to update
        the block inputs and outputs.

        Parameters
        ----------
        time : float
            simulation time for reset
        """

        self.logger.info(f"RESET (time: {time})")

        #set active again
        self._active = True

        #reset simulation time
        self.time = time

        #reset integration engine
        self.engine.reset()

        #reset all blocks to initial state
        for block in self.blocks:
            block.reset()

        #reset all event managers
        for event in self.events:
            event.reset()

        #reset convergence trackers and diagnostics
        self._loop_tracker.reset()
        self._solve_tracker.reset()
        self._step_tracker.reset()
        if self.diagnostics is not None:
            self.diagnostics = Diagnostics()
        if self._diagnostics_history is not None:
            self._diagnostics_history.clear()

        #evaluate system function
        self._update(self.time)


    # linearization ---------------------------------------------------------------

    def linearize(self):
        """Linearize the full system in the current simulation state 
        at the current simulation time.
        
        This is achieved by linearizing algebraic and dynamic operators 
        of the internal blocks. See definition of the 'Block' class.
    
        Before linearization, the global system function is evaluated 
        to get the blocks into the current simulation state. 
        This is only really relevant if no solving attempt has been 
        happened before.

        Raises
        ------
        LinearizationError
            if a block has no valid linear model in this operating point,
            the blocks that were linearized before it are reverted then
        """
        #evaluate system function at current time
        self._update(self.time)

        #linearize all internal blocks and time it
        with Timer(verbose=False) as T:
            try:
                for block in self.blocks:
                    block.linearize(self.time)
            except LinearizationError:
                for block in self.blocks:
                    block.delinearize()
                raise

        self.logger.info(f"LINEARIZED (runtime: {T})")


    def delinearize(self):
        """Revert the linearization of the full system."""
        for block in self.blocks:
            block.delinearize()

        self.logger.info("DELINEARIZED")


    def to_statespace(self, inputs, outputs, t=None):
        """Assemble a global linear state space model of the interconnected
        system around its current operating point.

        The connections between the marked input and output points are
        eliminated, so the result is a single 'StateSpace' block that
        reproduces the small signal behaviour of the whole diagram.

        Note
        ----
        This is a pure query. In contrast to 'linearize' the blocks keep
        evaluating their original functions afterwards.

        Example
        -------
        Break the loop at the reference input and tap the plant output:

        .. code-block:: python

            #operating point first, then the model around it
            Sim.steadystate()
            ss = Sim.to_statespace(inputs=[err[0]], outputs=[plant[0]])

            #hand over to python-control without an adapter
            import control
            sys = control.StateSpace(
                ss.A, ss.B, ss.C, ss.D,
                states=ss.state_labels,
                inputs=ss.input_labels,
                outputs=ss.output_labels
                )

        Parameters
        ----------
        inputs : list[PortReference]
            break points designating the free external inputs, e.g.
            ``[plant[0]]``. Existing incoming connections at these ports are
            cut and replaced by a free external input
        outputs : list[PortReference]
            tap points designating the system outputs, e.g. ``[plant[0]]``
        t : float, None
            evaluation time for the linearization, defaults to 'self.time'

        Returns
        -------
        StateSpace
            linear state space model of the system, carrying the block names
            in its 'state_labels', 'input_labels' and 'output_labels'

        Raises
        ------
        LinearizationError
            if a block has no linear model, or if the diagram is not well
            posed because an algebraic loop survives the input break
        """
        _t = self.time if t is None else t

        #evaluate system function so all blocks are in the current state
        self._update(_t)

        with Timer(verbose=False) as T:
            A, B, C, D, s_lbl, i_lbl, o_lbl = assemble_statespace(
                self.blocks, self.connections, inputs, outputs, _t
                )

        self.logger.info(
            "TO_STATESPACE -> FINISHED (states: {}, inputs: {}, outputs: {}, runtime: {})".format(
                A.shape[0], B.shape[1], C.shape[0], T)
            )

        return StateSpace(
            A=A, B=B, C=C, D=D,
            initial_value=np.zeros(A.shape[0]),
            state_labels=s_lbl,
            input_labels=i_lbl,
            output_labels=o_lbl
            )


    # convergence analysis --------------------------------------------------------

    def loop_analysis(self, t=None, connections=None):
        """Linearized analysis of the algebraic loop solve for the algebraic
        cycles of the system and of its subsystems, see 'optim.convergence'.

        Every analysis has the iteration matrix of one sweep of the loop solver
        over the values of the loop-closing connections of its cycle, its
        spectral radius and the smallest distance of its eigenvalues from 1.
        'ConvergenceAnalysis.gain' holds the loop gain at every loop-closing
        connection, with this connection opened and all others closed.

        This is what a loop solve that does not converge reports, for the
        cycles of the loop-closing connections that did not converge.

        Note
        ----
        This is a pure query in the operating point of the last system
        evaluation, after a loop solve that did not converge that is its last
        iterate. The system is not evaluated, because that would run the loop
        solve again.

        Example
        -------
        Loop gain at every loop-closing connection:

        .. code-block:: python

            for analysis in Sim.loop_analysis():
                for connection, gain in analysis.gain.items():
                    print(connection, gain)

        Parameters
        ----------
        t : float, None
            evaluation time for the linearization, defaults to 'self.time'
        connections : list[Connection], None
            loop-closing connections whose cycles are analysed, all cycles
            if 'None'

        Returns
        -------
        list[ConvergenceAnalysis]
            one entry per analysed cycle, the cycles of the system first and
            then the ones inside of subsystems
        """
        _t = self.time if t is None else t
        return convergence.loop_analysis(self.graph, _t, connections)


    def solve_analysis(self, t=None, dt=None):
        """Linearized analysis of the implicit update equation of the dynamic
        blocks with the current solver, see 'optim.convergence'.

        The analysis has the iteration matrix of one sweep of the implicit solve
        over the states of the dynamic blocks as an operator, its spectral radius
        and its eigenvalues of largest magnitude from the Arnoldi iteration, the
        smallest distance of these eigenvalues from 1 and the condition number of
        the Newton matrix of every block. Every product with the iteration matrix
        costs one solve with the sparse factorization of the interconnection.

        This is what an implicit solve that does not converge reports.

        Note
        ----
        This is a pure query in the operating point of the last system
        evaluation, the system is not evaluated.

        Parameters
        ----------
        t : float, None
            evaluation time for the linearization, defaults to 'self.time'
        dt : float, None
            timestep of the implicit update equation, defaults to 'self.dt'

        Returns
        -------
        ConvergenceAnalysis
            analysis of the implicit update equation
        """
        _t = self.time if t is None else t
        _dt = self.dt if dt is None else dt
        return convergence.solve_analysis(self.blocks, self.connections, _t, _dt)


    # event system helpers --------------------------------------------------------

    def _get_active_events(self):
        """Generator that yields all active events from simulation
        and internal block events.
        """
        for event in self.events:
            if event:
                yield event
        for block in self._blocks_evt:
            for event in block.events:
                if event:
                    yield event


    def _estimate_events(self, t):
        """Estimate the time until the next.

        Parameters
        ----------
        t : float 
            evaluation time for event estimation

        Returns
        -------
        float | None
            esimated time until next event (delta)
        """

        dt_evt_min = None

        #check external events
        for event in self._get_active_events():

            #get the estimate
            dt_evt = event.estimate(self.time)

            #no estimate available
            if dt_evt is None: continue
            
            #smaller than min
            if dt_evt_min is None or dt_evt < dt_evt_min:
                dt_evt_min = dt_evt

        #return time until next event or None
        return dt_evt_min


    def _detected_events(self, t):
        """Check for possible (active) events and return them chronologically, 
        sorted by their timestep ratios (closest to the initial point in time).
    
        Parameters
        ----------
        t : float
            evaluation time for event function

        Returns
        -------
        detected : list[Event]
            list of detected events within timestep
        """

        #iterate all event managers
        detected_events = []
        for event in self._get_active_events():
            
            #check if an event is detected
            detected, close, ratio = event.detect(t)

            #event was detected during the timestep 
            if detected:
                detected_events.append([event, close, ratio])

        #return detected events sorted by ratio
        return sorted(detected_events, key=lambda e: e[-1])


    # solving system equations ----------------------------------------------------

    def _update(self, t):        
        """Distribute information within the system by evaluating the directed acyclic graph 
        (DAG) formed by the algebraic passthroughs of the blocks and resolving algebraic loops 
        through accelerated fixed-point iterations.
        
        Effectively evaluates the right hand side function of the global 
        system ODE/DAE

        .. math:: 
    
            \\begin{equnarray}
                \\dot{x} &= f(x, t) \\\\
                       0 &= g(x, t) 
            \\end{equnarray}

        by converging the whole system (´f´ and ´g´) to a fixed-point at a given point 
        in time ´t´.

        If no algebraic loops are present in the system, convergence is 
        guaranteed after the first stage (evaluation of the DAG in '_dag'). 

        Otherwise, accelerated fixed-point iterations ('solve_loops') are performed as a 
        second stage on the DAGs (broken cycles) of blocks that are part of or tainted by 
        upstream algebraic loops. 

        If an algebraic loop of the system or of a subsystem does not converge, the
        'ConvergenceError' gets the linearized analysis of the cycles of the
        loop-closing connections that did not converge from 'loop_analysis' and
        goes into the diagnostics snapshot.

        Parameters
        ----------
        t : float
            evaluation time for system function
        """

        #lazy graph rebuild if dirty or a block changed its structure
        if self._graph_dirty or self._structure_version != Block._structure_version:
            self._assemble_graph()

        try:
            #evaluate DAG
            self._dag(t)

            #algebraic loops -> solve them
            if self.graph.has_loops:
                solve_loops(
                    self.graph, self.boosters, self._loop_tracker, t,
                    self.iterations_max
                    )

        except ConvergenceError as e:
            #linearized analysis of the cycles that did not converge at the last iterate
            e.analysis = self.loop_analysis(t, e.connections)
            self.logger.error(str(e))
            self._snapshot(t, e.analysis)
            raise


    def _dag(self, t):
        """Update the directed acyclic graph components of the system.
        
        Parameters
        ----------
        t : float
            evaluation time for system function
        """

        #perform gauss-seidel iterations without error checking
        for _, blocks_dag, connections_dag in self.graph.dag():

            #update blocks at algebraic depth (no error control)
            for block in blocks_dag:
                if block: block.update(t)

            #update connenctions at algebraic depth (data transfer)
            for connection in connections_dag:
                if connection: connection.update()


    def _solve(self, t, dt):
        """For implicit solvers, this method implements the solving step 
        of the implicit update equation.

        It already involves the evaluation of the system equation with 
        the '_update' method within the loop.

        This also tracks the evolution of the solution as an estimate 
        for the convergence via the max residual norm of the fixed point 
        equation of the previous solution.

        Parameters
        ----------
        t : float
            evaluation time for system function
        dt : float
            timestep

        Returns
        -------
        success : bool
            indicator if the timestep was successful
        total_evals : int
            total number of system evaluations
        total_solver_its : int
            total number of implicit solver iterations
        """

        #total evaluations of system equation
        total_evals = 0

        #residual history of this solve
        self._solve_tracker.reset()

        #perform fixed-point iterations to solve implicit update equation
        for it in range(self.iterations_max):

            #evaluate system equation (this is a fixed point loop)
            self._update(t)
            total_evals += 1

            #advance solution of implicit solver
            self._solve_tracker.begin_iteration()
            for block in self._blocks_dyn:
                if not block:
                    continue
                self._solve_tracker.record(block, block.solve(t, dt))

            #check for convergence
            if self._solve_tracker.converged():
                self._solve_tracker.iterations = it + 1
                return True, total_evals, it + 1

        self._solve_tracker.iterations = self.iterations_max
        return False, total_evals, self.iterations_max


    def _solve_error(self, message, t, dt):
        """Error of an implicit solve that did not converge, with the residuals
        and the observed contraction rates of the blocks from the solve tracker
        and the linearized analysis of the solve from 'solve_analysis' at its
        last iterate. The error is logged and goes into the diagnostics snapshot.

        Parameters
        ----------
        message : str
            first line of the message, the residuals of the blocks follow
        t : float
            evaluation time of the solve
        dt : float
            timestep of the solve

        Returns
        -------
        ConvergenceError
            error with the analysis of the solve
        """
        details = self._solve_tracker.details(lambda b: b.__class__.__name__)
        error = ConvergenceError(
            "{}\n{}".format(message, "\n".join(details)),
            [self.solve_analysis(t, dt)]
            )
        self.logger.error(str(error))
        self._snapshot(t, error.analysis)
        return error


    def steadystate(self, reset=False): 
        """Find steady state solution (DC operating point) of the system 
        by switching all blocks to steady state solver, solving the 
        fixed point equations, then switching back.

        The steady state solver forces all the temporal derivatives, i.e.
        the right hand side equation (including external inputs) of the 
        engines of dynamic blocks to zero.

        Note
        ----
        This is really a sort of pseudo-steady-state solve. It does NOT compute 
        the limit :math:`t\\rightarrow\\infty` but rather forces all time 
        derivatives to zero at a given moment in time. 

        This means, for a given `t` it computes the block states `x` such that:
    
        .. math:: 
    
            0 = f(x, t)

        instead of the real steady state:

        .. math:: 

            \\lim_{t \\rightarrow \\infty} x(t)
        
            
        Parameters
        ----------
        reset : bool
            reset the simulation before solving for steady state (default False)
        """

        #reset the simulation before solving
        if reset:
            self.reset()

        #current solver class
        _solver = self.Solver
        
        #switch to steady state solver
        self._set_solver(SteadyState)

        #log message begin of steady state solver
        self.logger.info(f"STEADYSTATE -> STARTING (reset: {reset})")

        try:
            #solve for steady state at current time
            with Timer(verbose=False) as T:
                success, evals, iters = self._solve(self.time, self.dt)

            #catch non convergence, with the linearized analysis of the solve
            if not success:
                raise self._solve_error(
                    "STEADYSTATE -> FAILED (evals: {}, iters: {}, runtime: {})".format(
                        evals, iters, T),
                    self.time, self.dt
                    )

            #sample result
            self._sample(self.time, self.dt)

            #log message
            self.logger.info(
                "STEADYSTATE -> FINISHED (success: {}, evals: {}, iters: {}, runtime: {})".format(
                    success, evals, iters, T)
                )
        finally:
            #restore the transient solver even if solving or sampling fails
            self._set_solver(_solver)


    # initial timestep estimation -------------------------------------------------

    def estimate_initial_step(self, order=None):
        """Estimate a good initial timestep from the system state and dynamics.

        Implements the automatic initial step size selection of Hairer, Norsett
        and Wanner: a first guess is formed from the scaled norms of the state
        and its derivative, then refined with an estimate of the second
        derivative obtained from an explicit Euler probe. The scaling uses the
        absolute and relative error tolerances of the integration engine.

        Note
        ----
        Blocks expose their state derivative through the 'Block.derivative'
        method. Blocks that do not define it (stateless or with a custom dynamic
        path) are skipped, and if no derivative information is available the
        configured timestep is returned unchanged.

        Parameters
        ----------
        order : int, None
            order of the integration scheme, defaults to the order of the engine

        Returns
        -------
        dt : float
            estimated initial timestep

        References
        ----------
        .. [1] Hairer, E., Norsett, S. P., & Wanner, G. (1993). "Solving Ordinary
               Differential Equations I: Nonstiff Problems". Springer Series in
               Computational Mathematics, Vol. 8, Section II.4.
               :doi:`10.1007/978-3-540-78862-1`
        """

        #fallback timestep if no derivative information is available
        _fallback = self.dt if self.dt is not None else SIM_TIMESTEP

        #propagate inputs through the algebraic part
        self._update(self.time)
        t0 = self.time

        #collect states and derivatives of the dynamic blocks
        contrib, states, derivs = [], [], []
        for b in self._blocks_dyn:
            if not (b and b.engine):
                continue
            d = b.derivative(t0)
            if d is None:
                continue
            s = np.atleast_1d(b.engine.state)
            contrib.append((b, s.size))
            states.append(s)
            derivs.append(np.atleast_1d(d))

        #no derivative information -> keep the configured timestep
        if not derivs:
            return _fallback

        y0 = np.concatenate(states).astype(float)
        f0 = np.concatenate(derivs).astype(float)

        #weighted scaling from the engine error tolerances
        sc = self.engine.tolerance_lte_abs + self.engine.tolerance_lte_rel * np.abs(y0)
        d0 = np.sqrt(np.mean((y0 / sc) ** 2))
        d1 = np.sqrt(np.mean((f0 / sc) ** 2))

        #first guess for the initial step
        h0 = 1e-6 if (d0 < 1e-5 or d1 < 1e-5) else 0.01 * d0 / d1

        #estimate the second derivative from an explicit Euler probe, evaluating
        #the dynamics at 'y0 + h0 f0' without taking an actual timestep
        y1 = y0 + h0 * f0
        _saved = [b.engine.state for b, _ in contrib]
        _idx = 0
        for b, sz in contrib:
            b.engine.state = y1[_idx:_idx + sz]
            _idx += sz
        self._update(t0 + h0)
        f1 = np.concatenate([np.atleast_1d(b.derivative(t0 + h0)) for b, _ in contrib])

        #restore the original states and algebraic signals
        for (b, _), s in zip(contrib, _saved):
            b.engine.state = s
        self._update(t0)

        #second derivative estimate and refined step
        d2 = np.sqrt(np.mean(((f1 - f0) / sc) ** 2)) / h0
        p = order if order is not None else max(self.engine.n, 1)
        if max(d1, d2) <= 1e-15:
            h1 = max(1e-6, h0 * 1e-3)
        else:
            h1 = (0.01 / max(d1, d2)) ** (1.0 / (p + 1))

        return float(min(100 * h0, h1))


    # periodic steady state -------------------------------------------------------

    def _pss_get_state(self):
        """Collect the internal states of all dynamic blocks.

        Returns
        -------
        states : list[array[float]]
            list of the engine state arrays of the dynamic blocks
        """
        return [np.atleast_1d(b.engine.state).copy()
                for b in self._blocks_dyn if b and b.engine]


    def _pss_set_state(self, states):
        """Distribute a list of state arrays back onto the dynamic blocks.

        Parameters
        ----------
        states : list[array[float]]
            list of state arrays in the order of the dynamic blocks
        """
        i = 0
        for b in self._blocks_dyn:
            if b and b.engine:
                b.engine.state = states[i]
                i += 1

        #the last evaluation of the system used the previous states
        self._evaluated = None


    def _pss_integrate(self, period, dt):
        """Integrate the system over exactly one period from the current 
        time with fixed timesteps, leaving the engines at the end-of-period 
        state and the simulation time at the end of the period.

        Parameters
        ----------
        period : float
            length of the period
        dt : float
            fixed integration timestep
        """
        t_end = self.time + period
        while self.time < t_end - 1e-12:
            h = min(dt, t_end - self.time)
            self.timestep(dt=h, adaptive=False)


    def pss(self, period, transient=0.0, iterations_max=50, tolerance=1e-8,
            dt=None, reset=False):
        """Find the periodic steady state (limit cycle) of the system by
        shooting.

        For a system with period `T` the periodic steady state is the initial
        condition :math:`x_0` that is invariant under the period map
        :math:`P` which integrates the system over one period,

        .. math::

            P(x_0) = x_0, \\qquad P(x_0) = x(t_0 + T;\\, x_0)


        The fixed point is found by an Anderson accelerated shooting iteration
        on :math:`x_0`, where each shot integrates the next period with fixed
        timesteps. The system is periodic, so every period is the same period
        map, and the simulation time is not rewound between the shots. This
        way scheduled events and the other time dependent states of the blocks
        and events continue as in a transient run. The sampling of recording 
        blocks such as the 'Scope' is suppressed during the shooting iterations,
        so they stay clean, blocks whose sampling is part of the dynamics such 
        as the 'Delay' are sampled; after
        convergence the engines are left at the limit-cycle initial state and
        the simulation time at the start of a cycle, a whole number of periods
        after the start of the shooting, ready for a final recording run over
        one period.

        Note
        ----
        This is a matrix-free shooting method (no monodromy matrix) and is
        best suited to single-step integrators. An optional `transient` run can
        be used to approach the limit cycle before shooting.

        Parameters
        ----------
        period : float
            period of the steady state
        transient : float
            duration of an optional transient run to approach the limit cycle
        iterations_max : int
            maximum number of shooting iterations
        tolerance : float
            convergence tolerance on the shooting residual
        dt : float, None
            fixed timestep for the period integration, defaults to `self.dt`
        reset : bool
            reset the simulation before solving (default False)

        Returns
        -------
        success : bool
            whether the shooting iteration converged
        iterations : int
            number of shooting iterations used
        residual : float
            shooting residual at the last iteration

        References
        ----------
        .. [1] Aprille, T. J., & Trick, T. N. (1972). "Steady-state analysis of
               nonlinear circuits with periodic inputs". Proceedings of the
               IEEE, 60(1), 108--114. :doi:`10.1109/PROC.1972.8563`
        """

        #reset the simulation before solving
        if reset:
            self.reset()

        #fixed timestep for the period integration
        _dt = self.dt if dt is None else dt

        #approach the limit cycle with an optional transient run
        if transient > 0.0:
            self.run(transient, reset=False, adaptive=False)

        #nothing to do without dynamic states
        if not self._pss_get_state():
            self.logger.info("PSS -> no dynamic states, nothing to solve")
            return True, 0, 0.0

        #shooting accelerator
        acc = Anderson()

        self.logger.info(
            f"PSS -> STARTING (period: {period}, transient: {transient})"
            )

        #suppress the sampling of recording blocks during the shooting iterations
        _recording = self._recording_enabled
        self._recording_enabled = False

        success, residual, it = False, 0.0, 0
        with Timer(verbose=False) as T:
            try:
                for it in range(iterations_max):

                    #current cycle-start state as a flat vector
                    _states = self._pss_get_state()
                    _split = np.cumsum([s.size for s in _states])[:-1]
                    x0 = np.concatenate(_states)

                    #integrate one period -> period map P(x0)
                    self._pss_integrate(period, _dt)
                    x1 = np.concatenate(self._pss_get_state())

                    #accelerated fixed-point step on P(x0) = x0, the shooting
                    #residual is the largest change of the state over the period
                    x_new, _ = acc.step(x0, x1)
                    residual = float(np.max(np.abs(x1 - x0)))

                    #start the next period with the updated initial state
                    self._pss_set_state(np.split(x_new, _split))

                    if residual <= tolerance:
                        success = True
                        break
            finally:
                self._recording_enabled = _recording

        #log the outcome
        if success:
            self.logger.info(
                "PSS -> FINISHED (success: {}, iterations: {}, residual: {:.2e}, runtime: {})".format(
                    success, it + 1, residual, T)
                )
        else:
            self.logger.error(
                "PSS -> FAILED (iterations: {}, residual: {:.2e}, runtime: {})".format(
                    it + 1, residual, T)
                )

        return success, it + 1, residual


    # timestepping helpers --------------------------------------------------------

    def _snapshot(self, t, analysis=()):
        """Update the diagnostics snapshot from the convergence trackers, if
        diagnostics are enabled, and append it to the history.

        Parameters
        ----------
        t : float
            time of the snapshot
        analysis : list[ConvergenceAnalysis]
            analysis of a fixed-point iteration that failed with an error at 't'
        """
        if self.diagnostics is None:
            return

        self.diagnostics = Diagnostics(
            time=t,
            loop_residuals=dict(self._loop_tracker.errors),
            loop_rates=self._loop_tracker.rates(),
            loop_iterations=self._loop_tracker.iterations,
            solve_residuals=dict(self._solve_tracker.errors),
            solve_rates=self._solve_tracker.rates(),
            solve_iterations=self._solve_tracker.iterations,
            step_errors=dict(self._step_tracker.errors),
            analysis=list(analysis)
            )

        if self._diagnostics_history is not None:
            self._diagnostics_history.append(self.diagnostics)


    def _revert(self, t):
        """Revert simulation state to previous timestep for adaptive solvers 
        when local truncation error is too large and timestep has to be 
        retaken with smaller timestep.

        Parameters
        ----------
        t : float
            evaluation time for simulation revert 
        """

        #revert dummy engine (for history, allways)
        self.engine.revert()

        #revert block states
        for block in self._blocks_dyn:
            if block: block.revert()

        #update the simulation (evaluation of rhs)
        self._update(t)
        self._evaluated = t


    def _sample(self, t, dt):
        """Sample data from blocks that implement the 'sample' method such 
        as 'Scope', 'Delay' and the blocks that sample from a random 
        distribution at a given time 't'.
    
        Parameters
        ----------
        t : float
            time where to sample
        """
        for block in self.blocks:
            if block:
                #recording blocks are not sampled while recording is suppressed
                #during shooting iterations, blocks whose sampling changes 
                #their outputs or states are part of the dynamics
                if block._samples_outputs:
                    block.sample(t, dt)
                    self._evaluated = None
                elif self._recording_enabled:
                    block.sample(t, dt)


    def _buffer(self, t, dt):
        """Buffer states for event monitoring and internal states of blocks 
        before the timestep is taken. 

        For events, this is required to set reference for event monitoring and 
        backtracking for root finding.

        for blocks, this is required for runge-kutta integrators but also for the 
        zero crossing detection of the event handling system. The timesteps are 
        also buffered because some integrators such as GEAR-type methods need a 
        history of the timesteps.

        Parameters
        ----------
        t : float 
            evaluation time for buffering
        dt : float
            timestep
        """

        #buffer states for event detection (with timestamp)
        for event in self._get_active_events():
            event.buffer(t)

        #buffer the dummy engine (allways)
        self.engine.buffer(dt)

        #buffer internal states of stateful blocks
        for block in self._blocks_dyn:
            if block: block.buffer(dt)


    def _restart(self):
        """Restart the integration engines from the current states after
        events are resolved. An event is a discontinuity, so the history of
        multistep methods from before the event is not valid after it.
        """

        #restart the dummy engine (allways)
        self.engine.restart()

        #restart the engines of stateful blocks
        for block in self._blocks_dyn:
            if block: block.restart()


    def _step(self, t, dt):
        """Performs the 'step' method for dynamical blocks with internal 
        states that have a numerical integration engine. 

        Collects the local truncation error estimates and the timestep 
        rescale factor from the error controllers of the internal 
        intergation engines if they provide an error estimate 
        (for example embedded Runge-Kutta methods).
        
        Notes
        -----
        Not to be confused with the global 'step' method, the '_step' 
        method executes the intermediate timesteps in multistage solvers 
        such as Runge-Kutta methods.
    
        Parameters
        ----------
        t : float
            evaluation time of dynamical timestepping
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

        self._step_tracker.reset()

        for block in self._blocks_dyn:
            if not block: continue
            suc, err_norm, scl = block.step(t, dt)
            self._step_tracker.record(block, suc, err_norm, scl)

        return self._step_tracker.success, self._step_tracker.max_error, self._step_tracker.scale


    def _dt_min_at(self, t):
        """Minimum adaptive timestep at time 't', the larger one of 'dt_min'
        and the spacing of the floating point numbers at 't'. A timestep
        below the spacing does not advance the time.

        Parameters
        ----------
        t : float
            time at the start of the timestep

        Returns
        -------
        float
            minimum timestep
        """
        return max(self.dt_min, np.spacing(abs(t)))


    def _step_error(self, t, dt):
        """Error of an adaptive timestep that the error control rejects at the
        minimum timestep, with the scaled local truncation error of the blocks
        that rejected it from the step tracker. The error is logged and goes
        into the diagnostics snapshot.

        Parameters
        ----------
        t : float
            time at the start of the timestep
        dt : float
            timestep

        Returns
        -------
        TimestepError
            error with the scaled errors of the blocks that rejected the step
        """
        errors = {
            block: err_norm
            for block, (suc, err_norm, _) in self._step_tracker.errors.items()
            if not suc
            }
        details = [f"  {block.__class__.__name__}: {err:.2e}" for block, err in errors.items()]
        error = TimestepError(
            "TRANSIENT -> FAILED at t={:.6e}, the error control rejects the minimum timestep dt={:.2e}, "
            "scaled local truncation errors:\n{}".format(
                t, dt, "\n".join(details)),
            errors
            )
        self.logger.error(str(error))
        self._snapshot(t)
        return error


    # timestepping ----------------------------------------------------------------

    @deprecated(version="1.0.0", replacement="timestep")
    def timestep_fixed_explicit(self, dt=None):
        """Advances the simulation by one timestep 'dt' for explicit fixed step solvers.

        Parameters
        ----------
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
        total_evals : int
            total number of system evaluations
        total_solver_its : int
            total number of implicit solver iterations
        """
        return self.timestep(dt, adaptive=False)


    @deprecated(version="1.0.0", replacement="timestep")
    def timestep_fixed_implicit(self, dt=None):
        """Advances the simulation by one timestep 'dt' for implicit fixed step solvers.

        Parameters
        ----------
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
        total_evals : int
            total number of system evaluations
        total_solver_its : int
            total number of implicit solver iterations
        """
        return self.timestep(dt, adaptive=False)


    @deprecated(version="1.0.0", replacement="timestep")
    def timestep_adaptive_explicit(self, dt=None):
        """Advances the simulation by one timestep 'dt' for explicit adaptive solvers.

        Parameters
        ----------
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
        total_evals : int
            total number of system evaluations
        total_solver_its : int
            total number of implicit solver iterations
        """
        return self.timestep(dt, adaptive=True)


    @deprecated(version="1.0.0", replacement="timestep")
    def timestep_adaptive_implicit(self, dt=None):
        """Advances the simulation by one timestep 'dt' for implicit adaptive solvers.

        Parameters
        ----------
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
        total_evals : int
            total number of system evaluations
        total_solver_its : int
            total number of implicit solver iterations
        """
        return self.timestep(dt, adaptive=True)


    def timestep(self, dt=None, adaptive=True):
        """Advances the transient simulation by one timestep 'dt'.

        Called from the outside, the blocks may have changed since the last
        timestep, so the first stage evaluates the system again. The run loop
        uses '_timestep', which reuses the evaluation that ended the previous
        timestep.

        Automatic behavior selection based on selected `Solver` and `adaptive` flag:

        - Explicit solvers: Uses `_update()` for system evaluation
        - Implicit solvers: Uses `_solve()` for implicit update equation
        - Adaptive solvers (with adaptive=True): Reverts timestep if error too large,
          implicit solve not converged or event not close. A timestep at or below
          the minimum timestep, the larger one of 'dt_min' and the spacing of the
          floating point numbers at the time, is not reverted for an event, the
          event is resolved at its end.
          If it fails for the error or the implicit solve, it raises
          'TimestepError' or 'ConvergenceError'
        - Fixed solvers (or adaptive=False): Always completes timestep, resolves
          events at detected time

        If discrete events are detected, they are handled according to stepping mode:

        - Fixed stepping: Events resolved at interpolated time within step
        - Adaptive stepping: Events approached via timestep rescaling (secant method)

        Parameters
        ----------
        dt : float
            timestep size for transient simulation
        adaptive : bool
            explicitly enable/disable adaptive timestepping; when False, adaptive
            solvers are forced to take fixed steps without error control (default True)

        Returns
        -------
        success : bool
            indicator if the timestep was successful
        max_error : float
            maximum local truncation error from integration
        scale : float
            rescale factor for timestep
        total_evals : int
            total number of system evaluations
        total_solver_its : int
            total number of implicit solver iterations
        """
        self._evaluated = None
        return self._timestep(dt, adaptive)


    def _timestep(self, dt=None, adaptive=True):
        """Core of 'timestep', see there. A first explicit stage at the time
        of a current evaluation ('_evaluated') reuses it: the evaluation that
        ends a timestep is the one the next timestep starts with.
        """
        #solver behavior flags (adaptive only if both flag and solver support it)
        is_adaptive = adaptive and self.engine.is_adaptive
        is_implicit = not self.engine.is_explicit

        #stats tracking
        total_evals, total_solver_its = 0, 0
        error_norm, scale, success = 0.0, 1.0, True

        #default global timestep as local timestep
        if dt is None:
            dt = self.dt

        #an adaptive timestep at the minimum has no smaller one to retry with
        is_final = is_adaptive and dt <= self._dt_min_at(self.time)

        #buffer events and dynamic blocks before timestep
        self._buffer(self.time, dt)

        #a stop in a stage leaves the system at the start of the timestep
        try:
            #solver stages iteration (skip if no dynamic blocks)
            if self._blocks_dyn:
                for time_stage in self.engine.stages(self.time, dt):

                    if is_implicit:
                        #implicit: solve update equation (contains _update internally)
                        success, evals, solver_its = self._solve(time_stage, dt)
                        total_evals += evals
                        total_solver_its += solver_its

                        #implicit solver didn't converge
                        if not success:
                            if is_final:
                                #no smaller timestep to retry with: error with
                                #the analysis of the solve at its last iterate
                                error = self._solve_error(
                                    "TRANSIENT -> FAILED at t={:.6e}, the implicit solve does not converge "
                                    "at the minimum timestep dt={:.2e} (iters: {})".format(self.time, dt, solver_its),
                                    time_stage, dt
                                    )
                                self._revert(self.time)
                                raise error
                            elif is_adaptive:
                                #adaptive stepping: a non-converged solve is
                                #the expected signal to halve the step and
                                #retry. revert silently — same handling as the
                                #LTE failure below. residuals stay available
                                #via self._solve_tracker for diagnostics.
                                self._revert(self.time)
                                return False, 0.0, 0.5, total_evals + 1, total_solver_its
                            else:
                                #fixed-step: user has no recovery path, log it
                                #with the observed contraction rates of the solve
                                details = self._solve_tracker.details(lambda b: b.__class__.__name__)
                                self.logger.warning(
                                    "implicit solver not converged at t={:.6f} (iters: {})\n{}".format(
                                        time_stage, solver_its, "\n".join(details)))
                    elif self.engine.stage > 0 or self._evaluated != time_stage:
                        #explicit: evaluate system equation, unless the first
                        #stage is where the last evaluation still holds
                        self._update(time_stage)
                        total_evals += 1

                    #step dynamic blocks, get error estimate
                    success, error_norm, scale = self._step(time_stage, dt)

                    #adaptive: revert if local truncation error too large,
                    #error if there is no smaller timestep to retry with
                    if not success and is_adaptive:
                        self._revert(self.time)
                        if is_final:
                            raise self._step_error(self.time, dt)
                        return False, error_norm, scale, total_evals + 1, total_solver_its
        except StopSimulation:
            self._revert(self.time)
            raise

        #system time after timestep
        time_dt = self.time + dt

        #a stop after the stages leaves the system at the end of the timestep
        detected_events = []
        try:
            #evaluate system equation before event check
            self._update(time_dt)
            total_evals += 1

            #handle detected events chronologically
            detected_events = self._detected_events(time_dt)
            for event, close, ratio in detected_events:
                if is_adaptive:
                    #adaptive: only resolve if close enough to event, or if
                    #the timestep cannot get any closer
                    if close or is_final:
                        event.resolve(time_dt)
                        self._update(time_dt)
                        total_evals += 1
                    else:
                        #not close: revert and use ratio as rescale
                        self._revert(self.time)
                        return False, error_norm, ratio, total_evals + 1, total_solver_its
                else:
                    #fixed: resolve at interpolated time within step
                    event.resolve(self.time + ratio * dt)
                    self._update(time_dt)
                    total_evals += 1

            #the next timestep starts after the resolved events
            if detected_events:
                self._restart()

            #update diagnostics snapshot for this timestep
            self._snapshot(time_dt)

            #the system at the end of the timestep is evaluated, sampling
            #invalidates it if it changes outputs
            self._evaluated = time_dt

            #sample data after successful timestep
            self._sample(time_dt, dt)
        except StopSimulation:
            if detected_events:
                self._restart()
            self.time = time_dt
            raise

        #increment global time
        self.time = time_dt

        return success, error_norm, scale, total_evals, total_solver_its


    def step(self, dt=None, adaptive=True):
        """Wraps 'Simulation.timestep' for backward compatibility"""
        self.logger.warning(
            "'Simulation.step' method will be deprecated with release version 1.0.0, use 'Simulation.timestep' instead!"
            )
        return self.timestep(dt, adaptive)


    # data extraction -------------------------------------------------------------

    @deprecated(version="1.0.0", reason="its against pathsims philosophy")
    def collect(self):
        """Collect all current simulation results from the internal 
        recording blocks
    
        Returns
        -------
        results : dict
        """
        scopes, spectra = {}, {}
        for block in self.blocks:
            for _category, _id, _data in block.collect():
                if _category == "scope":
                    scopes[_id] = _data
                elif _category == "spectrum":
                    spectra[_id] = _data
        return {"scopes": scopes, "spectra": spectra}


    # simulation execution --------------------------------------------------------

    def stop(self):
        """Set the flag for active simulation to 'False', intended to be
        called from the outside (for example by events) to interrupt the
        timestepping loop in 'run'.
        """
        self._active = False


    def _run_loop(self, duration, reset, adaptive, tracker=None):
        """Core simulation loop generator that yields after each timestep.

        This internal method contains the shared simulation logic used by
        'run', 'run_streaming', and 'run_realtime'. It handles initialization,
        timestepping, adaptive rescaling, and progress tracking.

        Parameters
        ----------
        duration : float
            simulation time (in time units)
        reset : bool
            reset the simulation before running
        adaptive : bool
            use adaptive timesteps if solver is adaptive
        tracker : ProgressTracker | None
            optional progress tracker for logging

        Yields
        ------
        step_info : dict
            dictionary containing 'progress', 'success', and 'dt' for each step
        """

        #set simulation active
        self._active = True

        #reset the simulation before running it
        if reset:
            self.reset()

        #the blocks may have changed since the last run
        self._evaluated = None

        #make an adaptive run?
        _adaptive = adaptive and self.engine.is_adaptive

        #simulation start and end time
        start_time, end_time = self.time, self.time + duration

        #automatic initial timestep selection if no timestep is configured
        if self.dt is None:
            self.dt = self.estimate_initial_step()
            self.logger.info(f"AUTO INITIAL STEP -> dt = {self.dt:.3e}")

        #effective timestep for duration
        _dt = self.dt

        #initial system function evaluation
        try:
            self._update(self.time)

            #the events start from the system at the start time, the history
            #of a previous run would detect an event of its last timestep again
            for event in self._get_active_events():
                event.buffer(self.time)

            #catch and resolve initial events
            detected_events = self._detected_events(self.time)
            for event, *_ in detected_events:

                if event.run_start:
                    continue

                #resolve events directly
                event.resolve(self.time)

                #evaluate system function again -> propagate event
                self._update(self.time)

            #settle startup state after initial actions and through cascades
            for _ in range(self.iterations_max):
                startup_events = [
                    event for event in self._get_active_events()
                    if event.run_start and event.detect(self.time)[0]
                ]
                if not startup_events:
                    break
                for event in startup_events:
                    event.resolve(self.time)
                self._update(self.time)
                detected_events.extend(startup_events)
            else:
                raise ConvergenceError("Discrete startup state did not converge")

            #the first timestep starts after the resolved events
            if detected_events:
                self._restart()

        except StopSimulation as e:
            self.logger.info(f"STOP (StopSimulation: '{e}')")
            self._active = False
            return

        if _adaptive and self.time < end_time:
            _dt = min(_dt, end_time - self.time)

        #sampling states and inputs at 'self.time == starting_time'
        self._sample(self.time, _dt)

        #main simulation loop
        while self.time < end_time and self._active:

            if not _adaptive and np.isclose(
                    self.time - start_time, duration, rtol=1e-12, atol=0.0):
                break

            #shorten a fixed step that would pass the endpoint by more than
            #rounding, so that consecutive runs end where a single run does
            if not _adaptive and self.time + _dt > end_time and not np.isclose(
                    self.time + _dt - start_time, duration, rtol=1e-12, atol=0.0):
                _dt = end_time - self.time

            #advance the simulation by one (effective) timestep '_dt'
            try:
                success, error_norm, scale, *_ = self._timestep(
                    dt=_dt,
                    adaptive=_adaptive
                    )
            except StopSimulation as e:
                self.logger.info(f"STOP (StopSimulation: '{e}')")
                self._active = False
                break

            #perform adaptive rescale
            if _adaptive:

                #if no error estimate and rescale -> back to default timestep
                if not error_norm and scale == 1:
                    _dt = self.dt

                #rescale due to error control
                _dt = scale * _dt

                #estimate time until next event and adjust timestep
                _dt_evt = self._estimate_events(self.time)
                if _dt_evt is not None and _dt_evt < _dt:
                    _dt = _dt_evt

                #apply timestep bounds, but allow a shorter step to land on the endpoint
                _dt = np.clip(_dt, self._dt_min_at(self.time), self.dt_max)
                _dt = min(_dt, end_time - self.time)

            #compute simulation progress
            progress = np.clip((self.time - start_time) / duration, 0.0, 1.0)

            #update the tracker if provided
            if tracker:
                tracker.update(progress, success=success)

            #yield step information
            yield {'progress': progress, 'success': success, 'dt': _dt}

        #handle interrupt
        if tracker and not self._active:
            tracker.interrupt()


    def run(self, duration=10, reset=False, adaptive=True):
        """Perform multiple simulation timesteps for a given 'duration'.

        Tracks the total number of block evaluations (proxy for function
        calls, although larger, since one function call of the system equation
        consists of many block evaluations) and the total number of solver
        iterations for implicit solvers.

        Additionally the progress of the simulation is tracked by a custom
        'ProgressTracker' class that is a dynamic generator and interfaces
        the logging system.

        Parameters
        ----------
        duration : float
            simulation time (in time units). The final adaptive step may be
            shorter than 'dt_min' to reach the requested endpoint.
        reset : bool
            reset the simulation before running (default False)
        adaptive : bool
            use adaptive timesteps if solver is adaptive (default True)

        Returns
        -------
        stats : dict
            stats of simulation run tracked by the 'ProgressTracker'
        """

        #initialize progress tracker
        tracker = ProgressTracker(
            total_duration=duration,
            description="TRANSIENT",
            logger=self.logger,
            log=self.log
            )

        #enter tracker context and consume the run loop
        with tracker:
            for _ in self._run_loop(duration, reset, adaptive, tracker=tracker):
                pass

        return tracker.stats


    def run_streaming(self, duration=10, reset=False, adaptive=True, tickrate=10, func_callback=None):
        """Perform simulation with streaming output at a fixed wall-clock rate.

        This method runs the simulation as fast as possible while yielding
        intermediate results at a fixed rate defined by 'tickrate'. Useful
        for real-time visualization and UI updates.

        The progress is tracked and logged using the 'ProgressTracker' class.

        Parameters
        ----------
        duration : float
            simulation time (in time units)
        reset : bool
            reset the simulation before running (default False)
        adaptive : bool
            use adaptive timesteps if solver is adaptive (default True)
        tickrate : float
            output rate in Hz, i.e., yields per second of wall-clock time
            (default 10)
        func_callback : callable | None
            callback function that is called at every tick, can be used 
            for data extraction, its return value is yielded by this generator

        Yields
        ------
        result 
            The return value of the 'func_callback' callable. 
        """

        #initialize progress tracker
        tracker = ProgressTracker(
            total_duration=duration,
            description="STREAMING",
            logger=self.logger,
            log=self.log
            )

        #streaming timing setup
        tick_interval = 1.0 / tickrate
        last_tick = time.perf_counter()

        #enter tracker context
        with tracker:

            #iterate the core simulation loop
            for step in self._run_loop(duration, reset, adaptive, tracker=tracker):

                #check if enough wall-clock time has passed
                now = time.perf_counter()
                if now - last_tick >= tick_interval:
                    last_tick = now

                    #yield intermediate results, the caller may change blocks
                    yield func_callback() if callable(func_callback) else None
                    self._evaluated = None

            #final yield with complete results
            yield func_callback() if callable(func_callback) else None


    def run_realtime(self, duration=10, reset=False, adaptive=True, tickrate=30, speed=1.0, func_callback=None):
        """Perform simulation paced to wall-clock time.

        This method runs the simulation synchronized to real time, optionally
        scaled by 'speed'. The simulation advances to match elapsed wall-clock
        time, yielding results at the rate defined by 'tickrate'.

        Useful for interactive simulations, hardware-in-the-loop testing,
        or when simulation should match real-world timing.

        The progress is tracked and logged using the 'ProgressTracker' class.

        Parameters
        ----------
        duration : float
            simulation time (in time units)
        reset : bool
            reset the simulation before running (default False)
        adaptive : bool
            use adaptive timesteps if solver is adaptive (default True)
        tickrate : float
            output rate in Hz, i.e., yields per second of wall-clock time
            (default 30)
        speed : float
            time scaling factor where 1.0 is real-time, 2.0 is twice as fast,
            0.5 is half speed (default 1.0)
        func_callback : callable | None
            callback function that is called at every tick, can be used 
            for data extraction, its return value is yielded by this generator

        Yields
        ------
        result 
            The return value of the 'func_callback' callable. 
        """

        #initialize progress tracker
        tracker = ProgressTracker(
            total_duration=duration,
            description="REALTIME",
            logger=self.logger,
            log=self.log
            )

        #reset before the start of the pacing is taken, so that 
        #the pacing starts at the time of the reset
        if reset:
            self.reset()

        #realtime timing setup
        tick_interval = 1.0 / tickrate
        last_tick = time.perf_counter()
        start_wall = time.perf_counter()
        start_sim = self.time

        #enter tracker context
        with tracker:

            #create the core simulation loop generator
            loop = self._run_loop(duration, False, adaptive, tracker=tracker)

            #realtime pacing loop
            while self._active:

                #compute target simulation time based on wall-clock
                wall_elapsed = time.perf_counter() - start_wall
                target_time = start_sim + wall_elapsed * speed

                #advance simulation until caught up with target time
                try:
                    while self.time < target_time:
                        next(loop)
                except StopIteration:
                    break

                #check if enough wall-clock time has passed for yield
                now = time.perf_counter()
                if now - last_tick >= tick_interval:
                    last_tick = now

                    #compute progress
                    progress = (self.time - start_sim) / duration

                    #yield intermediate results, the caller may change blocks
                    yield func_callback() if callable(func_callback) else None
                    self._evaluated = None

                #small sleep to avoid busy-waiting
                time.sleep(0.001)

            #final yield with complete results
            yield func_callback() if callable(func_callback) else None