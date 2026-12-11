########################################################################################
##
##                                  TESTS FOR
##                             'optim/convergence.py'
##
########################################################################################

# IMPORTS ==============================================================================

import unittest
import numpy as np

from itertools import islice
from unittest import mock

from pathsim import Simulation, Connection, Subsystem, Interface
from pathsim.blocks import (
    Constant, Adder, Amplifier, Switch, StateSpace, PID, DynamicalSystem, Scope
    )
from pathsim.solvers import EUB, ESDIRK43
from pathsim.optim import convergence
from pathsim.exceptions import ConvergenceError
from pathsim._constants import CNV_EIGENVALUES, CNV_EIGENVALUE_TOL, CNV_SUMMARY_ENTRIES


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


def _coupled(dt, ss1=None, Solver=EUB, **kwargs):
    """Two first order blocks 'x1' = -x1 + 10 x2' and 'x2' = -x2 - 10 x1',
    coupled through connections, with backward Euler by default"""
    if ss1 is None:
        ss1 = StateSpace(A=-1.0, B=10.0, C=1.0, D=0.0, initial_value=1.0)
    ss2 = StateSpace(A=-1.0, B=-10.0, C=1.0, D=0.0, initial_value=0.0)
    Sim = Simulation(
        blocks=[ss1, ss2],
        connections=[Connection(ss1, ss2), Connection(ss2, ss1)],
        dt=dt,
        Solver=Solver,
        log=False,
        **kwargs
        )
    return Sim, ss1, ss2


def _chain(n, c, dt):
    """'n' first order blocks 'x_i' = -x_i + c (x_{i-1} + x_{i+1})' in a chain,
    with backward Euler. The iteration matrix is 'h c / (1 + h)' times the
    adjacency of the path, with eigenvalues '2 h c / (1 + h) cos(pi j / (n + 1))'
    and eigenvectors 'sin(pi j i / (n + 1))'"""
    blocks = []
    for i in range(n):
        n_in = (i > 0) + (i < n - 1)
        blocks.append(StateSpace(
            A=-1.0, B=np.full((1, n_in), c), C=1.0, D=np.zeros((1, n_in)),
            initial_value=1.0
            ))
    connections = []
    for i in range(n):
        port = 0
        if i > 0:
            connections.append(Connection(blocks[i - 1], blocks[i][port]))
            port += 1
        if i < n - 1:
            connections.append(Connection(blocks[i + 1], blocks[i][port]))
    Sim = Simulation(blocks, connections, dt=dt, Solver=EUB, log=False)
    return Sim, blocks


def _ladder(k_left, k_right, n=4):
    """'n' adders in a row, each driven by a constant and by its neighbours
    through amplifiers, many loop-closing connections in one cycle"""
    src = Constant(1.0)
    nodes = [Adder() for _ in range(n)]
    blocks, connections = [src, *nodes], [Connection(src, *[nd[0] for nd in nodes])]
    for i in range(n):
        port = 1
        for j, k in [(i - 1, k_left), (i + 1, k_right)]:
            if 0 <= j < n:
                amp = Amplifier(k)
                blocks.append(amp)
                connections.append(Connection(nodes[j], amp))
                connections.append(Connection(amp, nodes[i][port]))
                port += 1
    return Simulation(blocks, connections, log=False)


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


    def test_gain_is_the_return_ratio(self):
        """the gain at every channel is 'J_ii + J_io (I - J_oo)^-1 J_oi' of the
        iteration matrix, for a cycle with many loop-closing connections"""

        for k_left, k_right in [(0.3, 0.2), (0.5, 0.5), (1.0, -0.7)]:
            Sim = _ladder(k_left, k_right)
            (analysis,) = Sim.loop_analysis()

            J = analysis.jacobian
            n = len(J)
            self.assertGreater(n, 1)

            expected = np.empty(n)
            for i in range(n):
                o = np.arange(n) != i
                closed = np.linalg.solve(np.eye(n - 1) - J[np.ix_(o, o)], J[o, i])
                expected[i] = J[i, i] + J[i, o] @ closed

            gains = np.concatenate(list(analysis.gain.values()))
            self.assertTrue(np.allclose(gains, expected, rtol=1e-10, atol=1e-12))

            #all eigenvalues of the dense iteration matrix
            self.assertEqual(len(analysis.eigenvalues), n)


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


    def test_failure_analyses_the_failing_cycle(self):
        """of two independent cycles only the one that does not converge is
        analysed, the message has the contraction rate of its connection"""

        src = Constant(1.0)
        add1, amp1, add2, amp2 = Adder(), Amplifier(0.5), Adder(), Amplifier(1.0)
        Sim = Simulation(
            blocks=[src, add1, amp1, add2, amp2],
            connections=[
                Connection(src, add1[0], add2[0]),
                Connection(add1, amp1), Connection(amp1, add1[1]),
                Connection(add2, amp2), Connection(amp2, add2[1])
                ],
            log=False
            )

        self.assertEqual(len(Sim.loop_analysis()), 2)

        with self.assertRaises(ConvergenceError) as ctx:
            Sim.run(0.1)

        (analysis,) = ctx.exception.analysis
        self.assertEqual(set(analysis.blocks), {add2, amp2})
        self.assertIn("rate", str(ctx.exception))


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
                analysis.jacobian @ np.eye(2), [[0.0, radius], [-radius, 0.0]]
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
        the fixed step solve does not converge and the analysis on demand says why"""

        Sim, ss1, ss2 = _coupled(1.0, diagnostics=True)
        Sim.timestep()

        #the snapshot has the observed contraction rates of the blocks
        self.assertEqual(set(Sim.diagnostics.solve_rates), {ss1, ss2})

        analysis = Sim.solve_analysis(dt=1.0)
        self.assertEqual(analysis.blocks, [ss1, ss2])
        self.assertAlmostEqual(analysis.radius, 5.0)


    def test_arnoldi_matches_the_spectrum_of_a_chain(self):
        """above 'CNV_EIGENVALUES + 1' states the eigenvalues come from the
        Arnoldi iteration, the radius, the distance from 1 and the dominant mode
        match the closed form of a chain of coupled blocks within the accuracy
        'CNV_EIGENVALUE_TOL' of the eigenvalues"""

        n, c, dt = 50, 0.5, 1.0
        self.assertGreater(n, CNV_EIGENVALUES + 1)

        Sim, blocks = _chain(n, c, dt)
        analysis = Sim.solve_analysis(dt=dt)

        #the largest eigenvalue is the one closest to 1
        eigvals = 2.0 * dt * c / (1.0 + dt) * np.cos(np.pi * np.arange(1, n + 1) / (n + 1))
        radius = eigvals[0]
        mode = np.sin(np.pi * np.arange(1, n + 1) / (n + 1))

        self.assertEqual(len(analysis.eigenvalues), CNV_EIGENVALUES)
        self.assertLess(abs(analysis.radius - radius), CNV_EIGENVALUE_TOL * radius)
        self.assertLess(abs(analysis.distance - (1.0 - radius)), CNV_EIGENVALUE_TOL * radius)

        #the eigenvector is accurate to the eigenvalue accuracy over the relative gap
        gap = (eigvals[0] - eigvals[1]) / eigvals[0]
        self.assertTrue(np.allclose(
            analysis.mode, mode / np.max(mode), rtol=0.0, atol=CNV_EIGENVALUE_TOL / gap
            ))


    def test_no_analysis_while_stepping(self):
        """fixed steps whose solve does not converge and adaptive steps that are
        rejected for it compute no linearized analysis, only an error does"""

        for Solver, adaptive in [(EUB, False), (ESDIRK43, True)]:

            Sim, *_ = _coupled(0.1, Solver=Solver, diagnostics="history")
            failed = (False, 1, Sim.iterations_max)

            with mock.patch.object(convergence, "solve_analysis") as solve, \
                 mock.patch.object(convergence, "loop_analysis") as loop, \
                 mock.patch.object(Sim, "_solve", return_value=failed):
                Sim.timestep(adaptive=adaptive)

            solve.assert_not_called()
            loop.assert_not_called()
            for snapshot in Sim.diagnostics_history:
                self.assertEqual(snapshot.analysis, [])


    def test_adaptive_solve_at_dt_min_raises_with_analysis(self):
        """an adaptive implicit solve that does not converge at 'dt_min' ends
        the run with the analysis of the solve, the implicit stage of ESDIRK43
        with 'h = dt / 4' has the radius '10 h / (1 + h) = 2' at 'dt = 1'"""

        dt = 1.0
        Sim, ss1, ss2 = _coupled(dt, Solver=ESDIRK43, dt_min=dt, diagnostics=True)

        #at most 'steps' timesteps, a run that retries the same timestep fails
        steps = 100
        with self.assertRaises(ConvergenceError) as ctx:
            for _ in islice(Sim._run_loop(1.0, reset=False, adaptive=True), steps):
                pass

        h = dt * ESDIRK43().BT[1][1]
        (analysis,) = ctx.exception.analysis
        self.assertEqual(analysis.kind, "solve")
        self.assertEqual(analysis.blocks, [ss1, ss2])
        self.assertAlmostEqual(analysis.radius, 10.0 * h / (1.0 + h))
        self.assertEqual(Sim.diagnostics.analysis, [analysis])
        self.assertIn(analysis.summary(), str(ctx.exception))

        #the run ends at the time and in the state of the last accepted timestep
        self.assertEqual(Sim.time, 0.0)
        self.assertEqual(ss1.state, 1.0)
        self.assertEqual(ss2.state, 0.0)


    def test_malformed_jacobian_does_not_stop_the_run(self):
        """a diagonal Jacobian as a vector is fine for the Newton step of the
        engine, but not a linear model, the analysis records why"""

        dyn = DynamicalSystem(
            func_dyn=lambda x, u, t: -x + 10.0 * u,
            func_alg=lambda x, u, t: x[0],
            initial_value=np.ones(2),
            jac_dyn=lambda x, u, t: -np.ones(2)
            )
        Sim, *_ = _coupled(1.0, ss1=dyn)
        Sim.timestep()

        self.assertAlmostEqual(Sim.time, 1.0)

        analysis = Sim.solve_analysis(dt=1.0)
        self.assertIsNone(analysis.jacobian)
        self.assertIsNone(analysis.radius)
        self.assertIn("ValueError", analysis.error)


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


class TestAnalysisSummary(unittest.TestCase):

    def test_summary_shows_largest_entries(self):
        #a mode over many unknowns lists only the largest entries and the number of the others
        n = CNV_SUMMARY_ENTRIES + 5
        M = np.diag(np.linspace(0.1, 0.9, n)) + np.diag(np.full(n - 1, 0.05), 1)
        labels = [f"x{i}" for i in range(n)]
        analysis = convergence.ConvergenceAnalysis("solve", 0.0, [], labels=labels, jacobian=M)
        lines = analysis.summary().splitlines()
        self.assertIn("    ... and 5 more", lines)
        listed = [line for line in lines if line.startswith("    x")]
        self.assertEqual(len(listed), CNV_SUMMARY_ENTRIES)
        #the first listed unknown is the one with the largest weight
        self.assertEqual(listed[0].split(":")[0].strip(), analysis.dominant()[0][0])


class TestSpectrumRestarts(unittest.TestCase):

    def _operator(self, n):
        return convergence.LinearOperator((n, n), matvec=lambda v: 0.5 * np.ravel(v), dtype=float)

    def test_partial_eigenvalues_after_restarts(self):
        #the eigenvalues that converged within the restarts are used
        n = 2 * CNV_EIGENVALUES
        partial = convergence.ArpackNoConvergence("no convergence", np.array([0.5]), np.ones((n, 1)))
        with mock.patch.object(convergence, "eigs", side_effect=partial):
            eigvals, eigvecs = convergence._spectrum(self._operator(n))
        np.testing.assert_array_equal(eigvals, [0.5])
        self.assertEqual(eigvecs.shape, (n, 1))

    def test_no_eigenvalues_after_restarts(self):
        #without any converged eigenvalue the error reaches the analysis, which records it
        n = 2 * CNV_EIGENVALUES
        none = convergence.ArpackNoConvergence("no convergence", np.array([]), np.zeros((n, 0)))
        with mock.patch.object(convergence, "eigs", side_effect=none):
            with self.assertRaises(convergence.ArpackNoConvergence):
                convergence._spectrum(self._operator(n))


# RUN TESTS LOCALLY ====================================================================

if __name__ == '__main__':
    unittest.main(verbosity=2)
