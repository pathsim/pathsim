#########################################################################################
##
##                              PATHSIM EXCEPTIONS
##                               (exceptions.py)
##
##      This module defines custom exceptions for the PathSim simulation framework.
##
#########################################################################################


class StopSimulation(Exception):
    """Exception that can be raised by blocks or models to signal that the 
    simulation should stop immediately.

    This provides a clean mechanism for user-defined stopping conditions,
    such as reaching a target state, detecting a fault, or satisfying 
    a convergence criterion.

    When raised inside a block's update, sample, or any other method 
    called during the simulation loop, the 'Simulation' class will catch 
    it gracefully and terminate the run as if 'stop()' had been called.

    Parameters
    ----------
    message : str
        optional message describing the stopping condition

    Example
    -------

    Raise from inside a block to stop the simulation:

    .. code-block:: python

        from pathsim.exceptions import StopSimulation
        from pathsim.blocks import Function

        def check(x):
            if x > 10.0:
                raise StopSimulation(f"value exceeded threshold: {x:.4f}")
            return x

        blk = Function(check)
    """


class LinearizationError(Exception):
    """Exception that is raised when a block has no valid linear state space
    model in the current operating point.

    Not every block can be linearized. Blocks with a switching or discontinuous
    characteristic ('Comparator', 'Relay', 'Switch'), blocks without a
    deterministic input to output map ('RNG', 'Counter'), and the discrete time
    blocks all fall into this category. For those a numerical Jacobian would
    produce a number that looks like a linearization but is not one, so they
    fail loudly instead.

    Blocks declare this through the 'linearizable' class attribute, or by
    raising from their 'to_statespace' method directly.

    Parameters
    ----------
    message : str
        optional message describing why linearization is not possible

    Example
    -------

    Catch it when linearizing a system that may contain switching blocks:

    .. code-block:: python

        from pathsim.exceptions import LinearizationError

        try:
            A, B, C, D = Sim.linearize()
        except LinearizationError as e:
            print(f"system is not linearizable: {e}")
    """


class ConvergenceError(RuntimeError):
    """Exception that is raised when a fixed-point iteration of the simulation
    does not converge, the algebraic loop solve or the steady state solve.

    The message has the residual and the observed contraction rate of every
    loop-closing connection or block. The exception carries the linearized
    analysis of the iteration, which says which part of the system does not
    converge and why, see 'optim.convergence'. The simulation attaches it with
    'Simulation.loop_analysis' for the cycles of the connections that did not
    converge or with 'Simulation.solve_analysis'. It is a 'RuntimeError', so
    existing handlers keep working.

    Parameters
    ----------
    message : str
        message describing the failure
    analysis : list[ConvergenceAnalysis]
        analysis of the parts of the system that the iteration solves
    connections : list[Connection]
        loop-closing connections that did not converge, for a loop solve

    Attributes
    ----------
    analysis : list[ConvergenceAnalysis]
        analysis of the parts of the system that the iteration solves, the
        string of the exception is the message followed by their summaries
    connections : list[Connection]
        loop-closing connections that did not converge, for a loop solve

    Example
    -------

    Inspect the analysis of the iteration that did not converge:

    .. code-block:: python

        from pathsim.exceptions import ConvergenceError

        try:
            Sim.run(10)
        except ConvergenceError as e:
            for a in e.analysis:
                print(a.radius, a.distance, a.gain)
    """

    def __init__(self, message, analysis=None, connections=None):
        super().__init__(message)
        self.analysis = [] if analysis is None else list(analysis)
        self.connections = [] if connections is None else list(connections)


    def __str__(self):
        """Message followed by the summaries of the analyses"""
        return "\n\n".join([super().__str__(), *(a.summary() for a in self.analysis)])


class TimestepError(RuntimeError):
    """Exception that is raised when the error control of an adaptive solver
    rejects a timestep at the minimum timestep of the simulation, the larger
    one of 'dt_min' and the spacing of the floating point numbers at the time.

    There is no smaller timestep to retry with, so the run ends. The message
    has the time, the timestep and the scaled local truncation error of every
    block that rejected the step, the error relative to its tolerance, which
    is accepted at 1 or less. An implicit solve that does not converge at
    the minimum timestep raises a 'ConvergenceError' instead. It is a
    'RuntimeError'.

    Parameters
    ----------
    message : str
        message describing the failure
    errors : dict
        block -> float, scaled local truncation error of the blocks that
        rejected the step

    Attributes
    ----------
    errors : dict
        block -> float, scaled local truncation error of the blocks that
        rejected the step

    Example
    -------

    Find the blocks whose tolerance cannot be met:

    .. code-block:: python

        from pathsim.exceptions import TimestepError

        try:
            Sim.run(10)
        except TimestepError as e:
            for block, error in e.errors.items():
                print(block, error)
    """

    def __init__(self, message, errors=None):
        super().__init__(message)
        self.errors = {} if errors is None else dict(errors)
