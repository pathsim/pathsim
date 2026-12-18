########################################################################################
##
##                                  TESTS FOR
##                            'blocks.constraint.py'
##
########################################################################################

# IMPORTS ==============================================================================

import unittest
import numpy as np

from pathsim.blocks.constraint import AlgebraicConstraint
from pathsim.exceptions import ConvergenceError

from tests.pathsim.blocks._embedding import Embedding


# TESTS ================================================================================

class TestAlgebraicConstraint(unittest.TestCase):
    """
    Test the implementation of the 'AlgebraicConstraint' block class
    """

    def test_init(self):

        def func(x, u): return x**2 - u

        AC = AlgebraicConstraint(func, x0=1.0)

        #residual stored and callable
        self.assertEqual(AC.func(2.0, 4.0), 0.0)

        #initial guess as float array
        np.testing.assert_array_equal(AC.x0, np.array([1.0]))
        np.testing.assert_array_equal(AC._x, np.array([1.0]))

        #output pre-sized to unknown dimension
        self.assertEqual(len(AC.outputs), 1)

        #input validation
        for v in [2, 0.3, 1j, np.ones(3)]:
            with self.assertRaises(ValueError):
                AlgebraicConstraint(func=v)


    def test_algebraic_path(self):
        #purely algebraic block -> length 1 when active
        AC = AlgebraicConstraint(lambda x, u: x**2 - u, x0=1.0)
        self.assertEqual(len(AC), 1)
        AC.off()
        self.assertEqual(len(AC), 0)


    def test_scalar_constraint(self):
        #solve x**2 - u = 0 -> x = sqrt(u)
        AC = AlgebraicConstraint(lambda x, u: x**2 - u, x0=1.0)

        def src(t): return 2.0 + t          #positive input
        def ref(t): return np.sqrt(2.0 + t)

        E = Embedding(AC, src, ref)
        for t in range(5):
            out, exp = E.check_SISO(t)
            self.assertAlmostEqual(float(out), exp, places=8)


    def test_scalar_constraint_with_jac(self):
        #same problem with analytical jacobian d/dx (x**2 - u) = 2x
        AC = AlgebraicConstraint(
            func=lambda x, u: x**2 - u,
            x0=1.0,
            jac=lambda x, u: 2.0 * x
            )

        def src(t): return 3.0 + t
        def ref(t): return np.sqrt(3.0 + t)

        E = Embedding(AC, src, ref)
        for t in range(5):
            out, exp = E.check_SISO(t)
            self.assertAlmostEqual(float(out), exp, places=8)


    def test_vector_constraint(self):
        #reversible reaction equilibrium with mass conservation:
        #   k_f*xA - k_r*xB = 0,  xA + xB = u  ->  xA = u*k_r/(k_f+k_r)
        k_f, k_r = 2.0, 1.0

        def func(x, u):
            return np.array([k_f*x[0] - k_r*x[1], x[0] + x[1] - u[0]])

        AC = AlgebraicConstraint(func, x0=[0.5, 0.5])

        u = 6.0
        AC.inputs[0] = u
        AC.update(0.0)

        xA = u * k_r / (k_f + k_r)
        xB = u * k_f / (k_f + k_r)
        np.testing.assert_allclose(AC.outputs.to_array(), [xA, xB], atol=1e-8)


    def test_warmstart_and_reset(self):
        AC = AlgebraicConstraint(lambda x, u: x**2 - u, x0=1.0)

        #solve at u=4 -> x=2, warm-start advances
        AC.inputs[0] = 4.0
        AC.update(0.0)
        self.assertAlmostEqual(float(AC._x[0]), 2.0, places=8)

        #reset restores the initial guess and output
        AC.reset()
        np.testing.assert_array_equal(AC._x, AC.x0)
        np.testing.assert_array_equal(AC.outputs.to_array(), AC.x0)


    def test_unconverged_solve_raises(self):
        #warm start at the zero slope of x**2 - u, the solve cannot leave it
        AC = AlgebraicConstraint(lambda x, u: x**2 - u, x0=0.0)
        AC.inputs[0] = 4.0
        AC.update(0)

        with self.assertRaises(ConvergenceError):
            AC.sample(0, 0.01)

        #no root of x**2 + 1 at all
        AC = AlgebraicConstraint(lambda x, u: x**2 + 1.0, x0=1.0)
        AC.update(0)
        with self.assertRaises(ConvergenceError):
            AC.sample(0, 0.01)

        #reset clears the residual
        AC.reset()
        AC.sample(0, 0.01)


    def test_converged_solve_with_large_values_does_not_raise(self):
        #rounding keeps the residual above the absolute tolerance at large values
        AC = AlgebraicConstraint(lambda x, u: x**2 - u, x0=1e5)
        AC.inputs[0] = 1e10 + 12345
        AC.update(0)
        AC.sample(0, 0.01)
        self.assertAlmostEqual(AC.outputs[0]**2 / (1e10 + 12345), 1.0, places=12)

    def test_sampling_does_not_change_outputs(self):
        #the residual check must not force a new evaluation after sampling
        AC = AlgebraicConstraint(lambda x, u: x**2 - u, x0=1.0)
        self.assertFalse(AC._samples_outputs)

    def test_sample_before_update(self):
        #a fresh block has no failed solve to report
        AC = AlgebraicConstraint(lambda x, u: x**2 - u, x0=1.0)
        AC.sample(0, 0.01)


    def test_info(self):
        #metadata introspection is available like for every block
        info = AlgebraicConstraint.info()
        self.assertEqual(info["type"], "AlgebraicConstraint")
        self.assertIn("func", info["parameters"])
        self.assertIn("x0", info["parameters"])
        self.assertIn("jac", info["parameters"])


    def test_simulation_steady_state(self):
        #drive the constraint with a constant source and integrate a bit:
        #the output must equal the implicit solution sqrt(u) throughout
        from pathsim import Simulation, Connection
        from pathsim.blocks import Constant, Scope

        src = Constant(2.0)
        ac = AlgebraicConstraint(lambda x, u: x**2 - u, x0=1.0)
        sco = Scope()

        sim = Simulation(
            blocks=[src, ac, sco],
            connections=[Connection(src, ac), Connection(ac, sco)],
            log=False
            )
        sim.run(1.0)

        time, [data] = sco.read()
        np.testing.assert_allclose(data, np.sqrt(2.0), atol=1e-6)


    def test_simulation_algebraic_loop_not_silent(self):
        #the loop of the constraint ends at a point with zero slope, the run
        #must raise instead of finishing with a residual of -5
        from pathsim import Simulation, Connection
        from pathsim.blocks import Constant, Adder

        source, error, total = Constant(10.0), Adder("+-"), Adder()
        root = AlgebraicConstraint(lambda x, u: x**2 - u, x0=1.0)

        sim = Simulation(
            blocks=[source, error, total, root],
            connections=[
                Connection(source, error),
                Connection(error, root, total),
                Connection(root, total[1]),
                Connection(total, error[1])
                ],
            dt=0.01,
            log=False
            )

        with self.assertRaises(ConvergenceError):
            sim.run(0.1)


    def test_simulation_loop_with_transient_unconverged_solve(self):
        #the inputs of the iterating loop have no root for the constraint at
        #first, the loop still ends at a valid one and the run must not raise
        from pathsim import Simulation, Connection
        from pathsim.blocks import Constant, Adder, Amplifier

        source, error = Constant(10.0), Adder("+-")
        root = AlgebraicConstraint(lambda x, u: x**2 - u, x0=1.0)
        gain = Amplifier(20.0)

        sim = Simulation(
            blocks=[source, error, root, gain],
            connections=[
                Connection(source, error),
                Connection(error, root),
                Connection(root, gain),
                Connection(gain, error[1])
                ],
            dt=0.01,
            log=False
            )
        sim.run(0.05)

        s, x = error.outputs[0], root.outputs[0]
        self.assertAlmostEqual(float(x**2 - s), 0.0, 6)


# RUN TESTS LOCALLY ====================================================================

if __name__ == '__main__':
    unittest.main(verbosity=2)
