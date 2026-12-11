########################################################################################
##
##                                  TESTS FOR
##                             'optim/convergence.py'
##
########################################################################################

# IMPORTS ==============================================================================

import unittest
import numpy as np

from pathsim import Simulation, Connection, Subsystem, Interface
from pathsim.blocks import (
    Constant, Adder, Amplifier, Switch, StateSpace, PID, DynamicalSystem, Scope
    )
from pathsim.solvers import EUB
from pathsim.exceptions import ConvergenceError


# HELPERS ==============================================================================

def _feedback(block, **kwargs):
    """'Constant -> Adder -> block -> Adder' with a scope downstream"""
    src, add, sco = Constant(1.0), Adder(), Scope()
    Sim = Simulation(
        blocks=[src, add, block, sco],
        connections=[
            Connection(src, add[0]),
            Connection(add, block, sco),
            Connection(block, add[1])
            ],
        log=False,
        **kwargs
        )
    return Sim, add


def _subsystem_feedback(block):
    """'Interface -> Adder -> block -> Adder' inside a subsystem, fed by a constant"""
    itf, add = Interface(), Adder()
    sub = Subsystem(
        blocks=[itf, add, block],
        connections=[
            Connection(itf, add[0]),
            Connection(add, block, itf),
            Connection(block, add[1])
            ]
        )
    src = Constant(1.0)
    Sim = Simulation(
        blocks=[src, sub],
        connections=[Connection(src, sub)],
        log=False,
        diagnostics=True
        )
    return Sim, add


def _coupled(dt, ss1=None, **kwargs):
    """Two first order blocks 'x1' = -x1 + 10 x2' and 'x2' = -x2 - 10 x1',
    coupled through connections, with backward Euler"""
    if ss1 is None:
        ss1 = StateSpace(A=-1.0, B=10.0, C=1.0, D=0.0, initial_value=1.0)
    ss2 = StateSpace(A=-1.0, B=-10.0, C=1.0, D=0.0, initial_value=0.0)
    Sim = Simulation(
        blocks=[ss1, ss2],
        connections=[Connection(ss1, ss2), Connection(ss2, ss1)],
        dt=dt,
        Solver=EUB,
        log=False,
        **kwargs
        )
    return Sim, ss1, ss2


# TESTS ================================================================================

class TestLoopAnalysis(unittest.TestCase):
    """
    Test the linearized analysis of the algebraic loop solve, one sweep of
    the loop solver over the values of the loop-closing connections
    """

    def test_single_loop_is_the_loop_gain(self):
        """a single loop maps the cut value through the product of its gains"""

        for k in [0.5, -2.0, 3.0]:
            amp = Amplifier(k)
            Sim, add = _feedback(amp)
            analysis = Sim.loop_analysis()

            self.assertEqual(len(analysis), 1)
            self.assertTrue(np.allclose(analysis[0].jacobian, [[k]]))
            self.assertAlmostEqual(analysis[0].radius, abs(k))
            self.assertAlmostEqual(analysis[0].distance, abs(1.0 - k))

            #the loop gain at the loop-closing connection, with its sign
            (con,) = Sim.graph.loop_closing_connections()
            self.assertTrue(np.allclose(analysis[0].gain[con], [k]))

            #the cycle holds the loop blocks only, not the scope downstream
            self.assertEqual(set(analysis[0].blocks), {add, amp})
            self.assertEqual(
                analysis[0].connections, Sim.graph.loop_closing_connections()
                )


    def test_loops_sharing_blocks_form_one_cycle(self):
        """two loops through one adder are iterated together, their gains add"""

        src, add, a1, a2 = Constant(1.0), Adder(), Amplifier(0.3), Amplifier(0.4)
        Sim = Simulation(
            blocks=[src, add, a1, a2],
            connections=[
                Connection(src, add[0]),
                Connection(add, a1, a2),
                Connection(a1, add[1]),
                Connection(a2, add[2])
                ],
            log=False
            )

        analysis = Sim.loop_analysis()

        self.assertEqual(len(analysis), 1)
        self.assertAlmostEqual(analysis[0].radius, 0.7)


    def test_singular_cycle_has_unity_gain_at_every_connection(self):
        """with 'k1 + k2 = 1' the loop equations are singular, the loop gain is 1
        at every loop-closing connection, wherever the loops are cut"""

        src, add, a1, a2 = Constant(1.0), Adder(), Amplifier(0.3), Amplifier(0.7)
        Sim = Simulation(
            blocks=[src, add, a1, a2],
            connections=[
                Connection(src, add[0]),
                Connection(add, a1, a2),
                Connection(a1, add[1]),
                Connection(a2, add[2])
                ],
            log=False
            )

        (analysis,) = Sim.loop_analysis()

        self.assertEqual(set(analysis.gain), set(analysis.connections))
        for gain in analysis.gain.values():
            self.assertTrue(np.allclose(gain, 1.0))


    def test_unity_gain_raises_with_analysis(self):
        """'y = 1 + y' has no solution, the loop equation is singular"""

        amp = Amplifier(1.0)
        Sim, add = _feedback(amp, diagnostics=True)

        with self.assertRaises(ConvergenceError) as ctx:
            Sim.run(0.1)

        #existing handlers for the loop solver keep working
        self.assertIsInstance(ctx.exception, RuntimeError)

        analysis = ctx.exception.analysis
        self.assertEqual(len(analysis), 1)
        self.assertEqual(analysis[0].kind, "loop")
        self.assertEqual(set(analysis[0].blocks), {add, amp})
        self.assertAlmostEqual(analysis[0].radius, 1.0)
        self.assertAlmostEqual(analysis[0].distance, 0.0)

        #the same analysis is in the diagnostics snapshot
        self.assertEqual(Sim.diagnostics.analysis, analysis)


    def test_gain_three_converges_without_analysis(self):
        """'y = 1 + 3 y' does not contract, but the anderson acceleration
        solves it, so there is nothing to analyse"""

        Sim, add = _feedback(Amplifier(3.0), diagnostics="history")
        Sim.run(0.1)

        self.assertAlmostEqual(add.outputs[0], -0.5)
        self.assertGreater(len(Sim.diagnostics_history), 0)
        for snapshot in Sim.diagnostics_history:
            self.assertEqual(snapshot.analysis, [])


    def test_non_linearizable_block_gives_reason(self):
        """a cycle through a block without linear model reports why"""

        sw = Switch(0)
        Sim, add = _feedback(sw)

        with self.assertRaises(ConvergenceError) as ctx:
            Sim.run(0.1)

        analysis = ctx.exception.analysis
        self.assertEqual(set(analysis[0].blocks), {add, sw})
        self.assertIsNone(analysis[0].radius)
        self.assertIsNone(analysis[0].jacobian)
        self.assertIn("Switch", analysis[0].error)


    def test_cycle_inside_subsystem(self):
        """the cycles inside of subsystems are part of the analysis"""

        amp = Amplifier(0.5)
        Sim, add = _subsystem_feedback(amp)

        (analysis,) = Sim.loop_analysis()
        self.assertEqual(set(analysis.blocks), {add, amp})
        self.assertAlmostEqual(analysis.radius, 0.5)
        for gain in analysis.gain.values():
            self.assertTrue(np.allclose(gain, 0.5))


    def test_subsystem_failure_raises_with_analysis(self):
        """a loop of a subsystem that does not converge raises with the analysis
        of the simulation, which also goes into the diagnostics snapshot"""

        amp = Amplifier(1.0)
        Sim, add = _subsystem_feedback(amp)

        with self.assertRaises(ConvergenceError) as ctx:
            Sim.run(0.1)

        analysis = ctx.exception.analysis
        self.assertEqual(len(analysis), 1)
        self.assertEqual(set(analysis[0].blocks), {add, amp})
        self.assertAlmostEqual(analysis[0].distance, 0.0)
        self.assertEqual(Sim.diagnostics.analysis, analysis)

        #the message carries the summary of the analysis
        self.assertIn(analysis[0].summary(), str(ctx.exception))


class TestSolveAnalysis(unittest.TestCase):
    """
    Test the linearized analysis of the implicit update equation, block local
    Newton steps coupled through the evaluation of the system
    """

    def test_iteration_matrix_of_coupled_blocks(self):
        """backward Euler with local Newton steps gives
        'M = (I - h D)^-1 h (A - D)' with eigenvalues '+-10i h / (1 + h)'"""

        for dt in [0.01, 0.1, 1.0]:
            Sim, ss1, ss2 = _coupled(dt)
            Sim.timestep()

            analysis = Sim.solve_analysis()
            radius = 10.0 * dt / (1.0 + dt)

            self.assertEqual(analysis.kind, "solve")
            self.assertEqual(analysis.blocks, [ss1, ss2])
            self.assertTrue(np.allclose(
                analysis.jacobian, [[0.0, radius], [-radius, 0.0]]
                ))
            self.assertAlmostEqual(analysis.radius, radius)
            self.assertAlmostEqual(analysis.distance, np.sqrt(1.0 + radius**2))

            #the mode is spread evenly over both blocks
            self.assertTrue(np.allclose(analysis.mode, [1.0, 1.0]))

            #local Newton matrix 'h A_b - I' of each block
            for cond in analysis.condition.values():
                self.assertAlmostEqual(cond, 1.0)


    def test_coupling_prevents_convergence(self):
        """with 'dt = 1' the coupling between the blocks has spectral radius 5,
        the fixed step solve does not converge and the snapshot has the analysis"""

        Sim, ss1, ss2 = _coupled(1.0, diagnostics=True)
        Sim.timestep()

        analysis = Sim.diagnostics.analysis
        self.assertGreater(len(analysis), 0)
        self.assertEqual(analysis[0].blocks, [ss1, ss2])
        self.assertAlmostEqual(analysis[0].radius, 5.0)


    def test_malformed_jacobian_does_not_stop_the_run(self):
        """a diagonal Jacobian as a vector is fine for the Newton step of the
        engine, but not a linear model, the analysis records why"""

        dyn = DynamicalSystem(
            func_dyn=lambda x, u, t: -x + 10.0 * u,
            func_alg=lambda x, u, t: x[0],
            initial_value=np.ones(2),
            jac_dyn=lambda x, u, t: -np.ones(2)
            )
        Sim, *_ = _coupled(1.0, ss1=dyn, diagnostics=True)
        Sim.timestep()

        self.assertAlmostEqual(Sim.time, 1.0)

        analysis = Sim.diagnostics.analysis
        self.assertGreater(len(analysis), 0)
        self.assertIsNone(analysis[0].jacobian)
        self.assertIsNone(analysis[0].radius)
        self.assertIn("ValueError", analysis[0].error)


    def test_converging_solve_has_no_analysis(self):
        """with 'dt = 0.01' the coupling contracts and there is nothing to analyse"""

        Sim, *_ = _coupled(0.01, diagnostics="history")
        Sim.run(0.1)

        self.assertGreater(len(Sim.diagnostics_history), 0)
        for snapshot in Sim.diagnostics_history:
            self.assertEqual(snapshot.analysis, [])


    def test_steadystate_set_by_the_loop(self):
        """the integrator state of a PID has no local Newton correction in the
        steady state solve, the iteration matrix has an eigenvalue at 1"""

        ref, err = Constant(1.0), Adder("+-")
        ctrl = PID(Kp=1.0, Ki=2.0, Kd=0.0, f_max=50)
        plant = DynamicalSystem(
            func_dyn=lambda x, u, t: -x**2 + u,
            func_alg=lambda x, u, t: x,
            initial_value=1.0,
            jac_dyn=lambda x, u, t: -2*x,
            )
        Sim = Simulation(
            blocks=[ref, err, ctrl, plant],
            connections=[
                Connection(ref, err[0]), Connection(plant, err[1]),
                Connection(err, ctrl), Connection(ctrl, plant)
                ],
            dt=0.01,
            log=False
            )

        with self.assertRaises(ConvergenceError) as ctx:
            Sim.steadystate()

        analysis = ctx.exception.analysis
        self.assertEqual(len(analysis), 1)
        self.assertEqual(analysis[0].blocks, [ctrl, plant])
        self.assertLess(analysis[0].distance, 1e-12)

        #the Newton matrix of the PID is singular
        cond = analysis[0].condition["PID_0"]
        self.assertGreater(cond, 1.0 / np.finfo(float).eps)


# RUN TESTS LOCALLY ====================================================================

if __name__ == '__main__':
    unittest.main(verbosity=2)
