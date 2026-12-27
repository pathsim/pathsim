########################################################################################
##
##                               ConnectionBooster CLASS 
##                                  (optim/booster.py)
##
##       class to boost connections, injecting a fixed point acelerator for loop 
##        closing connections, and the algebraic loop solver that steps them
##
########################################################################################

# IMPORTS ==============================================================================

import numpy as np

from .anderson import Anderson
from ..exceptions import ConvergenceError

from .._constants import SIM_TOLERANCE_FPI, SIM_TOLERANCE_FPI_REL


# CLASS =================================================================================

class ConnectionBooster:
    """Wraps a `Connection` instance and injects a fixed point accelerator. 

    This class is part of the solver structure and intended to improve the 
    algebraic loop solver of the simulation.

    Parameters
    ----------
    connection : Connection
        connection instance to be boosted with an algebraic loop accelerator
    tolerance_fpi : float
        absolute tolerance for the fixed-point residual of the connection value
    tolerance_fpi_rel : float
        relative tolerance for the fixed-point residual of the connection value

    Attributes
    ----------
    accelerator : Anderson
        internal fixed point accelerator instance
    history : float | int | array_like
        history, previous evaliation of the connection value
    """

    def __init__(self, connection, tolerance_fpi=SIM_TOLERANCE_FPI, 
                 tolerance_fpi_rel=SIM_TOLERANCE_FPI_REL):
        self.connection = connection
        self.history = self.get()

        # initialize optimizer
        self.accelerator = Anderson(
            tolerance_abs=tolerance_fpi, 
            tolerance_rel=tolerance_fpi_rel
            )


    def __bool__(self):
        """The booster is active as long as the connection it wraps is active"""
        return bool(self.connection)


    def get(self):
        """Return the output values of the source block that is referenced in 
        the connection.

        Return 
        ------
        out : float | int | array_like
            output values of source, referenced in connection
        """
        return self.connection.source.get_outputs()


    def set(self, val): 
        """Set targets input values.

        Parameters
        ----------
        val : float | int | array_like
            input values to set at inputs of the targets, referenced by the 
            connection

        """
        for trg in self.connection.targets:
            trg.set_inputs(val)


    def reset(self):
        """Reset the internal fixed point accelerator and update the history 
        to the most recent value
        """
        self.accelerator.reset()
        self.history = self.get()


    def update(self):
        """Wraps the `Connection.update` method for data transfer from source 
        to targets and injects a solver step of the fixed point accelerator, 
        updates the history required for the next solver step, returns the 
        fixed point residual.

        Returns
        -------
        res : float
            fixed point residual of the internal accelerator relative to its 
            tolerance, converged at 1 or less
        """
        _val, res = self.accelerator.step(self.history, self.get())
        self.set(_val)
        self.history = _val
        return res


# LOOP SOLVER ===========================================================================

def solve_loops(graph, boosters, tracker, t, iterations_max):
    """Algebraic loop solve of a system with accelerated fixed-point iterations
    on the broken loop directed graph. The blocks of the broken loops are
    evaluated in the order of their algebraic depth, and the boosters of the
    loop-closing connections update the values that close the loops.

    This is the one loop solver of 'Simulation' and 'Subsystem'.

    Parameters
    ----------
    graph : Graph
        assembled graph of the system
    boosters : list[ConnectionBooster]
        boosters of the loop-closing connections of 'graph'
    tracker : ConvergenceTracker
        tracker for the residuals of the boosters
    t : float
        evaluation time for system function, the boosters measure their
        residuals relative to their tolerances, converged at 1 or less
    iterations_max : int
        maximum number of fixed-point iterations

    Raises
    ------
    ConvergenceError
        if the loops do not converge within 'iterations_max', with the
        residual and the observed contraction rate of every loop-closing
        connection in the message and the connections that did not converge
    """

    #reset accelerators of loop closing connections and the residual history
    for con_booster in boosters:
        con_booster.reset()
    tracker.reset()

    #perform solver iterations on algebraic loops
    for iteration in range(1, iterations_max):

        #iterate DAG depths of broken loops
        for _, blocks_loop, connections_loop in graph.loop():

            #update blocks at algebraic depth
            for block in blocks_loop:
                if block: block.update(t)

            #update connenctions at algebraic depth (data transfer)
            for connection in connections_loop:
                if connection: connection.update()

        #step boosters of loop closing connections
        tracker.begin_iteration()
        for con_booster in boosters:
            tracker.record(con_booster, con_booster.update())

        #check convergence
        if tracker.converged():
            tracker.iterations = iteration
            return

    #not converged -> error with per-connection details
    tracker.iterations = iterations_max
    details = tracker.details(lambda b: str(b.connection))
    raise ConvergenceError(
        "algebraic loop not converged (iters: {}, err: {:.2e})\n{}".format(
            iterations_max, tracker.max_error, "\n".join(details)),
        connections=[b.connection for b in tracker.unconverged()]
        )
