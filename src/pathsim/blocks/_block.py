#########################################################################################
##
##                                     BASE BLOCK 
##                                 (blocks/_block.py)
##
##            This module defines the base 'Block' class that is the parent 
##         to all other blocks and can serve as a base for new or custom blocks
##
#########################################################################################

# IMPORTS ===============================================================================

import inspect
import numpy as np

from ..utils.deprecation import deprecated
from ..utils.icons import icon
from ..utils.register import Register
from ..utils.portreference import PortReference
from ..optim.operator import DynamicOperator
from ..exceptions import LinearizationError


# HELPERS ===============================================================================

class _classorinstancemethod:
    """Method decorator that binds to the class when called on the class and
    to the instance when called on an instance, so one method can report the
    class level defaults as well as the state of an instance.
    """

    def __init__(self, func):
        self.__func__ = func
        self.__doc__ = func.__doc__


    def __get__(self, obj, cls=None):
        return self.__func__.__get__(cls if obj is None else obj)


# BASE BLOCK CLASS ======================================================================

class Block:
    """Base 'Block' object that defines the inputs, outputs and the block interface.

    Block interconnections are handled via the io interface of the blocks. 
    It is realized by dicts for the 'inputs' and for the 'outputs', where the 
    key of the dict is the input/output channel and the corresponding value is 
    the input/output value. 

    The block can spawn discrete events that are handled by the main simulation 
    for triggers, discrete time blocks, etc.

    Mathematically the block behavior is defined by two operators in most cases

    .. math::
    
        \\begin{align}
        \\dot{x} &= f_\\mathrm{dyn}(x, u, t)\\\\
               y &= f_\\mathrm{alg}(x, u, t)
        \\end{align}


    they are algebraic operators for the algebraic path of the block and for the 
    dynamic path that feeds into the internal numerical integration engine.

    There are special cases where one or both of them are not defined, also for 
    purely algebraic blocks such as multipliers and functions, there exists a 
    simplified operator definition:
    
    .. math::

        y = f_\\mathrm{alg}(u)
    

    Note
    ----
    This block is not intended to be used directly and serves as a base 
    class definition for other blocks to be inherited.
    

    Attributes
    ----------
    inputs : Register
        input value register of block
    outputs : Register
        output value register of block
    state : None | float | np.ndarray
        state of `engine` exposed as a property, only exists for dynamic blocks
    engine : None | Solver
        numerical integrator instance, only exists for dynamic blocks
    events : list[Event]
        list of internal events, for mixed signal blocks
    _active : bool
        flag that sets the block active or inactive
    op_alg : Operator | DynamicOperator | None
        internal callable operator for algebraic components of block
    op_dyn : DynamicOperator | None
        internal callable operator for dynamic (ODE) components of block
    linearizable : bool
        class level flag that declares whether the block has a valid linear
        state space model, see 'to_statespace'
    is_dynamic : bool
        class level flag that declares whether the block has continuous states
        that an integration engine integrates from 'initial_value', see 
        'set_solver'
    port_parameters : tuple[str]
        class level names of the '__init__' parameters the ports depend on,
        such blocks set their port labels in '__init__' before calling
        'super().__init__()', reported by 'info'
    """

    input_port_labels = None
    output_port_labels = None

    #parameters that determine the port labels of an instance
    port_parameters = ()

    #counter of structural changes of existing blocks, shared by all blocks,
    #see '_structure_changed'
    _structure_version = 0

    #blocks with a switching, discontinuous or non deterministic characteristic
    #set this to 'False' and are rejected by 'to_statespace'
    linearizable = True

    #blocks with continuous states set this to 'True', they get an integration
    #engine that starts from their 'initial_value', see 'set_solver'
    is_dynamic = False

    def __init__(self):

        #registers to hold input and output values, pre-sized to the declared
        #port labels so blocks with unconnected ports are still addressable
        self.inputs = Register(mapping=self.input_port_labels)
        self.outputs = Register(mapping=self.output_port_labels)

        #initialize integration engine as 'None' by default
        self.engine = None

        #flag to set block active
        self._active = True

        #internal discrete events (for mixed signal blocks)
        self.events = []

        #operators for algebraic and dynamic components
        self.op_alg = None
        self.op_dyn = None


    def __len__(self):
        """The '__len__' method of the block is used to compute the length of the 
        algebraic path of the block. 

        For instant time blocks or blocks with purely algebraic components 
        (adders, amplifiers, etc.) it returns 1, otherwise (integrator, delay, etc.) 
        it returns 0.

        If the block is disabled '_active == False', it returns 0 as well, since
        this breaks the signal path.

        Returns
        -------
        len : int
            length of the algebraic path of the block
        """
        return 1 if self._active else 0


    def __getitem__(self, key):
        """The '__getitem__' method is intended to make connection creation more 
        convenient and therefore just returns the block itself and the key directly 
        after doing some basic checks.

        Parameters
        ----------
        key : int, str, slice, tuple[int, str], list[int, str]
            port indices or port names, or list / tuple of them

        Returns
        -------
        PortReference
            container object that hold block reference and list of ports
        """

        if isinstance(key, slice):

            #slice validation
            if key.stop is None: raise ValueError("Port slice cannot be open ended!")
            if key.stop == 0: raise ValueError("Port slice cannot end with 0!")

            #start, step handling
            start = 0 if key.start is None else key.start
            step  = 1 if key.step  is None else key.step

            #build port list
            ports = list(range(start, key.stop, step))
            return PortReference(self, ports)

        elif isinstance(key, (tuple, list)):
            
            for k in key:

                #port type validation
                if not isinstance(k, (int, str)):
                    raise ValueError(f"Port '{k}' must be (int, str) but is '{type(k)}'!")
            
            #duplicate validation
            if len(set(key)) < len(key):
                raise ValueError("Ports cannot be duplicates!")

            return PortReference(self, list(key))

        elif isinstance(key, (int, str)):

            #standard key
            return PortReference(self, [key])

        else:
            raise ValueError(f"Port must be type (int, str, slice, tuple[int, str], list[int, str]) but is '{type(key)}'!")


    def _structure_changed(self):
        """Mark a structural change of the block after it was added to a
        simulation or subsystem, such as a reinitialization that changes its
        registers, ports or algebraic passthrough.

        Simulations and subsystems compare the shared structure version with
        the one their graph was assembled at and rebuild the graph on the next
        evaluation, as after adding or removing a block.
        """
        Block._structure_version += 1


    def __call__(self):
        """The '__call__' is an alias for the 'get_all' method."""
        return self.get_all()


    def __bool__(self):
        return self._active


    # methods for access to metadata ----------------------------------------------------

    @property
    def size(self):
        """Get size information from block, such as 
        number of internal states, etc.

        Returns
        -------
        sizes : tuple[int]
            size of block (default 1) and number 
            of internal states (from internal engine)
        """
        nx = len(self.engine) if self.engine else 0
        return 1, nx


    @property
    def shape(self):
        """Get the number of input and output ports of the block

        Returns
        -------
        shape : tuple[int]
            number of input and output ports
        """ 
        return len(self.inputs), len(self.outputs)


    @_classorinstancemethod
    def info(self):
        """Get block metadata for introspection and UI integration.

        Callable on the class and on an instance. On the class it reports the
        class level port labels, on an instance the port labels the instance
        has, which differ for blocks whose ports depend on their parameters
        (see 'port_parameters')

        .. code-block:: python

            Splitter.info()["output_port_labels"]            # -> None
            Splitter([0.4, 0.6]).info()["output_port_labels"] # -> {"out_0": 0, "out_1": 1}


        Returns
        -------
        info : dict
            Block metadata with the following keys:
            - type : str
                Class name of the block
            - description : str
                Block docstring
            - input_port_labels : dict | None
                Input port names mapped to channels, 'None' for variable ports
            - output_port_labels : dict | None
                Output port names mapped to channels, 'None' for variable ports
            - port_parameters : tuple[str]
                Parameters that determine the ports, see 'port_parameters'
            - parameters : dict
                Parameter names mapped to their default values
            - icon : str | None
                SVG icon of the block, see 'icon'
        """

        cls = self if isinstance(self, type) else type(self)

        # Get __init__ signature for parameters
        sig = inspect.signature(cls.__init__)
        params = {
            name: {
                "default": None if param.default is inspect.Parameter.empty else param.default
                }
            for name, param in sig.parameters.items() 
            if name not in ("self", "kwargs", "args")
            }
        
        return {
            "type": cls.__name__,
            "description": cls.__doc__,
            "input_port_labels": self.input_port_labels,
            "output_port_labels": self.output_port_labels,
            "port_parameters": cls.port_parameters,
            "parameters": params,
            "icon": cls.icon(),
            }


    @classmethod
    def icon(cls):
        """SVG icon of the block for graphical editors such as PathView, see
        :func:`.icons.icon`.

        Returns
        -------
        icon : str | None
            SVG markup of the icon, 'None' if the package has no icon for
            the block
        """
        return icon(cls)


    # methods for visualization ---------------------------------------------------------

    def plot(self, *args, **kwargs):
        """Block specific visualization, enables plotting 
        access from the simulation level.

        This gets primarily used by the visualization blocks 
        such as the 'Scope' and 'Spectrum'.

        Parameters
        ----------
        args : tuple
            args for the plot methods
        kwargs : dict
            kwargs for the plot method
        """
        pass


    # methods for simulation management -------------------------------------------------

    def on(self):
        """Activate the block and all internal events, sets the boolean
        evaluation flag to 'True'.
        """
        passthrough = len(self)
        self._active = True
        for event in self.events: 
            event.on()
        self._check_passthrough(passthrough)


    def off(self):
        """Deactivate the block and all internal events, sets the boolean 
        evaluation flag to 'False'. Also resets the block.
        """
        passthrough = len(self)
        self._active = False
        for event in self.events: 
            event.off()
        self.reset()  
        self._check_passthrough(passthrough)


    def _check_passthrough(self, passthrough):
        """Mark a structural change if activating or deactivating the block
        changed its algebraic passthrough, so that the graphs that schedule
        it are rebuilt.

        Parameters
        ----------
        passthrough : int
            algebraic passthrough of the block before the change
        """
        if len(self) != passthrough:
            self._structure_changed()


    def reset(self):
        """Reset the blocks inputs and outputs and also its internal solver, 
        if the block has a solver instance.
        """
        #reset inputs and outputs
        self.inputs.reset()
        self.outputs.reset()

        #reset engine if block has solver (updating the initial condition)
        if self.engine: 
            self.engine.reset(self.initial_value)

        #reset operators if defined
        if self.op_alg: self.op_alg.reset()
        if self.op_dyn: self.op_dyn.reset()

        #reset internal events (if there are any)
        for event in self.events:
            event.reset()


    def to_statespace(self, t):
        """Return the local linear state space model of the block in its
        current operating point.

        .. math::

            \\begin{align}
            \\delta \\dot{x} &= \\mathbf{A} \\delta x + \\mathbf{B} \\delta u\\\\
                   \\delta y &= \\mathbf{C} \\delta x + \\mathbf{D} \\delta u
            \\end{align}


        This is a pure query, the block is not modified and keeps evaluating
        its original functions afterwards. The Jacobians come from the
        'jac', 'jac_x' and 'jac_u' methods of the internal operators, which
        prefer analytical Jacobians and fall back to numerical differentiation.

        Blocks without operators define their linear model themselves and
        override this method. Blocks without a valid linear model declare
        this through the 'linearizable' class attribute.

        Note
        ----
        This is the primitive that 'linearize' and the system level
        linearization build on, not the other way around.

        Parameters
        ----------
        t : float
            evaluation time

        Returns
        -------
        A, B, C, D : np.ndarray
            local state space matrices of the block, shaped
            (nx,nx), (nx,nu), (ny,nx), (ny,nu)

        Raises
        ------
        LinearizationError
            if the block has no valid linear model in this operating point
        """

        #block declares itself as not linearizable -> fail loudly
        if not self.linearizable:
            raise LinearizationError(
                f"Block '{self.__class__.__name__}' has no linear state space "
                "model (switching, discontinuous or non deterministic)!"
                )

        #get current state
        u, y, x = self.get_all()

        nu, ny = len(u), len(y)
        nx = len(np.atleast_1d(x)) if self.engine else 0

        #dynamics -> A, B
        if not self.engine:
            A, B = np.zeros((0, 0)), np.zeros((0, nu))
        elif self.op_dyn is not None:
            A = np.asarray(self.op_dyn.jac_x(x, u, t)).reshape(nx, nx)
            B = np.asarray(self.op_dyn.jac_u(x, u, t)).reshape(nx, nu)
        else:
            #state without dynamic operator -> only the block knows its dynamics
            raise LinearizationError(
                f"Block '{self.__class__.__name__}' is dynamic but defines no "
                "'op_dyn', it must override 'to_statespace'!"
                )

        #output map -> C, D
        if self.op_alg is None:
            if nx:
                #state without algebraic operator -> implicit output map,
                #only the block knows it (e.g. 'ODE' with 'y = x')
                raise LinearizationError(
                    f"Block '{self.__class__.__name__}' is dynamic but defines "
                    "no 'op_alg', it must override 'to_statespace'!"
                    )
            #stateless without algebraic operator -> no input to output path
            C, D = np.zeros((ny, 0)), np.zeros((ny, nu))

        elif isinstance(self.op_alg, DynamicOperator):
            #'DynamicOperator' is called with 'x=None' on stateless blocks
            C = np.asarray(self.op_alg.jac_x(x, u, t)).reshape(ny, nx) if nx else np.zeros((ny, 0))
            D = np.asarray(self.op_alg.jac_u(x if nx else None, u, t)).reshape(ny, nu)

        else:
            C = np.zeros((ny, nx))
            D = np.asarray(self.op_alg.jac(u)).reshape(ny, nu)

        return A, B, C, D


    def linearize(self, t):
        """Linearize the algebraic and dynamic components of the block.

        This is done by linearizing the internal 'Operator' and 'DynamicOperator'
        instances in the current system operating point. The operators create
        1st order taylor approximations internally and use them on subsequent
        calls after linearization.

        Note
        ----
        Use 'to_statespace' if only the linear model is needed, it does not
        switch the block over to its linear surrogate.

        Parameters
        ----------
        t : float
            evaluation time

        Returns
        -------
        A, B, C, D : np.ndarray
            local state space matrices of the block, see 'to_statespace'

        Raises
        ------
        LinearizationError
            if the block has no valid linear model in this operating point,
            the block is not linearized then
        """

        #the linear model first, a block without one raises before it is switched
        model = self.to_statespace(t)

        #get current state
        u, _, x = self.get_all()

        #no engine -> stateless
        if not self.engine:
            #linearize only algebraic operator
            if self.op_alg:
                if isinstance(self.op_alg, DynamicOperator):
                    self.op_alg.linearize(None, u, t)
                else:
                    self.op_alg.linearize(u)
        else:
            #linearize algebraic and dynamic operators
            if self.op_alg: self.op_alg.linearize(x, u, t)
            if self.op_dyn: self.op_dyn.linearize(x, u, t)

        return model


    def delinearize(self):
        """Revert the linearization of the blocks algebraic and dynamic components.
        
        This is resets the internal 'Operator' and 'DynamicOperator' instances, 
        deleting the linear surrogate model and using the original function for 
        subsequent calls.
        """
        #reset algebraic and dynamic operators
        if self.op_alg: self.op_alg.reset()
        if self.op_dyn: self.op_dyn.reset()


    # methods for blocks with integration engines ---------------------------------------

    def set_solver(self, Solver, parent, **solver_args):
        """Initialize the numerical integration engine with local truncation error
        tolerance if required.

        If the block already has an integration engine, it is changed.
        Blocks without continuous states ('is_dynamic' is 'False') get no 
        engine.

        Parameters
        ----------
        Solver : Solver
            numerical integrator class
        parent : None | Solver
            numerical integrator instance for stage synchronization
        solver_args : dict
            additional args for the solver
        """
        #only blocks with continuous states have an engine
        if not self.is_dynamic:
            return

        #use unified create method - handles both new and existing engine
        self.engine = Solver.create(
            self.initial_value,
            parent,
            from_engine=self.engine,
            **solver_args
            )


    def revert(self):
        """Revert the block to the state of the previous timestep, if the 
        block has an integration engine.

        This is required for adaptive solvers to revert the state to the 
        previous timestep.
        """
        if self.engine: self.engine.revert()


    def buffer(self, dt):
        """
        Buffer current internal state of the block and the current timestep
        if the block has a solver instance (is stateful).

        This is required for multistage, multistep and adaptive integrators.

        Parameters
        ----------
        dt : float
            integration timestep
        """
        if self.engine: self.engine.buffer(dt)


    def restart(self):
        """Restart the integration engine of the block from its current state
        at a discontinuity such as an event, if the block has an integration
        engine. Multistep methods drop the history of past timesteps.
        """
        if self.engine: self.engine.restart()


    # methods for sampling data ---------------------------------------------------------
    
    @property
    def _samples_outputs(self):
        """Whether 'sample' can change the outputs or the state of the block,
        so that the system has to be evaluated again after sampling. True for
        every block that implements 'sample', blocks that only record their
        inputs, such as the 'Scope', return False.

        Returns
        -------
        samples : bool
            sampling can change the outputs or the state
        """
        return type(self).sample is not Block.sample


    def sample(self, t, dt):
        """Samples the data of the blocks inputs or internal state when called.

        This can record block parameters after a successful timestep such as 
        for the 'Scope' and 'Delay' blocks but also for sampling from a random 
        distribution in the 'RNG' and the noise blocks.
        
        Parameters
        ----------
        t : float
            evaluation time for sampling
        dt : float
            integration timestep
        """
        pass


    # methods for extracting data -------------------------------------------------------
        
    def read(self):
        """Read data from recording blocks.
        
        Note
        ----
        Not implemented by default, special recording blocks 
        implement this method.
        """
        pass


    @deprecated(version="1.0.0", reason="its against pathsims philosophy")
    def collect(self):
        """Yield (category, id, data) tuples for recording blocks to simplify 
        global data collection from all recording blocks.

        Note
        ----
        Yields an empty generator by default, needs to be implemented by 
        special recording blocks.
        """
        yield from ()


    # methods for inter-block data transfer ---------------------------------------------

    def get_all(self):
        """Retrieves and returns internal states of engine (if available) 
        and the block inputs and outputs as arrays for use outside. 

        Either for monitoring, postprocessing or event detection. 
        In any case this enables easy access to the current block state.

        Returns
        -------
        inputs : array
            block input register
        outputs : array
            block output register
        states : array
            internal states of the block
        """
        _inputs  = self.inputs.to_array()
        _outputs = self.outputs.to_array()
        _states  = self.engine.state if self.engine else []
        return _inputs, _outputs, _states


    @property
    def state(self):
        """Expose the state of the internal integration engine / 
        `Solver` instance as an attribute of `Block`. 
    
        Note
        ----
        Only applies to blocks that are dynamic.

        Returns
        -------
        state : None, float, np.ndarray
            returns the current state of the block if the block is dynamic 
            (has an internal `Solver` instance), otherwise returns `None`
        """
        return self.engine.state if self.engine else None


    @state.setter
    def state(self, val):
        """Setter method for the exposed internal `Solver` instance. 
        
        Note
        ----
        Only applies to blocks that are dynamic.

        Parameters
        ----------
        val : float, np.ndarray
            value to set internal solver state to
        """
        if self.engine:
            self.engine.state = val


    # checkpoint methods ----------------------------------------------------------------

    def to_checkpoint(self, prefix, recordings=False):
        """Serialize block state for checkpointing.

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
        }

        npz_data = {
            f"{prefix}/inputs": self.inputs.to_array(),
            f"{prefix}/outputs": self.outputs.to_array(),
        }

        #solver state
        if self.engine:
            e_json, e_npz = self.engine.to_checkpoint(f"{prefix}/engine")
            json_data["engine"] = e_json
            npz_data.update(e_npz)

        #internal events
        if self.events:
            evt_jsons = []
            for i, event in enumerate(self.events):
                evt_prefix = f"{prefix}/evt_{i}"
                e_json, e_npz = event.to_checkpoint(evt_prefix)
                evt_jsons.append(e_json)
                npz_data.update(e_npz)
            json_data["events"] = evt_jsons

        return json_data, npz_data


    def load_checkpoint(self, prefix, json_data, npz):
        """Restore block state from checkpoint.

        Parameters
        ----------
        prefix : str
            key prefix for NPZ arrays (assigned by simulation)
        json_data : dict
            block metadata from checkpoint JSON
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

        #restore registers
        inp_key = f"{prefix}/inputs"
        out_key = f"{prefix}/outputs"
        if inp_key in npz:
            self.inputs.update_from_array(npz[inp_key])
        if out_key in npz:
            self.outputs.update_from_array(npz[out_key])

        #restore solver state
        if self.engine and "engine" in json_data:
            self.engine.load_checkpoint(json_data["engine"], npz, f"{prefix}/engine")

        #restore internal events
        if self.events and "events" in json_data:
            for i, (event, evt_data) in enumerate(zip(self.events, json_data["events"])):
                event.load_checkpoint(f"{prefix}/evt_{i}", evt_data, npz)


    # methods for block output and state updates ----------------------------------------

    def update(self, t):
        """The 'update' method is called iteratively for all blocks to evaluate the 
        algebraic components of the global system ode from the DAG.

        It is meant for instant time blocks (blocks that dont have a delay due to the 
        timestep, such as Amplifier, etc.) and updates the 'outputs' of the block 
        directly based on the 'inputs' and possibly internal states. 

        Note
        ----
        The implementation of the 'update' method in the base 'Block' class is intended 
        as a fallback and is not performance optimized. Special blocks might reimplement 
        this method differently for higher performance, for example SISO or MISO blocks.

        Parameters
        ----------
        t : float
            evaluation time
        """

        #no internal algebraic operator -> early exit
        if self.op_alg is None:
            return 0.0

        #block inputs 
        u = self.inputs.to_array()

        #no internal state -> standard 'Operator'
        if self.engine: 
            x = self.engine.state
            y = self.op_alg(x, u, t)
        else: 
            y = self.op_alg(u)           

        #update register
        self.outputs.update_from_array(y)


    def solve(self, t, dt):
        """The 'solve' method performs one iterative solution step that is required
        to solve the implicit update equation of the solver if an implicit solver 
        (numerical integrator) is used.

        It returns the relative difference between the new updated solution 
        and the previous iteration of the solution to track convergence within 
        an outer loop.

        This only has to be implemented by blocks that have an internal 
        integration engine with an implicit solver.

        Parameters
        ----------
        t : float
            evaluation time
        dt : float
            integration timestep

        Returns
        ------- 
        error : float
            solver residual norm
        """
        return 0.0 


    def derivative(self, t):
        """Return the time derivative of the block state at time 't'.

        This is the right hand side that the block feeds into its integration
        engine. It is used to estimate a good initial timestep before a run.
        The default implementation covers blocks whose dynamic path is defined
        by an internal dynamic operator ('op_dyn'); blocks with a different
        dynamic path reimplement this method, and stateless blocks return 'None'.

        Parameters
        ----------
        t : float
            evaluation time

        Returns
        -------
        dxdt : None | float | np.ndarray
            time derivative of the block state, or 'None' if undefined
        """
        if self.engine is None or self.op_dyn is None:
            return None
        return self.op_dyn(self.engine.state, self.inputs.to_array(), t)


    def step(self, t, dt):
        """The 'step' method is used in transient simulations and performs an action
        (numeric integration timestep, recording data, etc.) based on the current
        inputs and the current internal state.

        It performs one timestep for the internal states. For instant time blocks,
        the 'step' method does not has to be implemented specifically. 
        
        The method handles timestepping for dynamic blocks with internal states
        such as 'Integrator', 'StateSpace', etc.

        Parameters
        ----------
        t : float
            evaluation time
        dt : float
            integration timestep

        Returns
        -------
        success : bool
            step was successful
        error : float
            local truncation error from adaptive integrators
        scale : float | None
            timestep rescale from adaptive integrators, None if no rescale needed
        """

        #by default no error estimate (error norm -> 0.0)
        return True, 0.0, None
