########################################################################################
##
##                                     TESTS FOR 
##                                'optim/anderson.py'
##
##                                 Milan Rother 2024
##
########################################################################################

# IMPORTS ==============================================================================

import unittest
import numpy as np
import scipy.sparse as sp

from pathsim.optim.anderson import (
    Anderson,
    NewtonAnderson,
    solve_root,
    _factorize,
    _singular_step
    )
from pathsim.optim.jacobian import NewtonOperator


class TestAnderson(unittest.TestCase):
    """
    Extended tests for the 'Anderson' class.
    """

    def test_init(self):
        m = 5
        aa = Anderson(m)
        self.assertEqual(aa.m, m)
        self.assertFalse(aa.restart)
        self.assertEqual(len(aa.dx_buffer), 0)
        self.assertEqual(len(aa.dr_buffer), 0)
        self.assertIsNone(aa.x_prev)
        self.assertIsNone(aa.r_prev)

    def test_reset(self):
        aa = Anderson(5)
        # artificially add some entries
        aa.dx_buffer.append(np.array([1.0]))
        aa.dr_buffer.append(np.array([2.0]))
        aa.x_prev = np.array([1.0])
        aa.r_prev = np.array([2.0])
        aa.reset()
        self.assertEqual(len(aa.dx_buffer), 0)
        self.assertEqual(len(aa.dr_buffer), 0)
        self.assertIsNone(aa.x_prev)
        self.assertIsNone(aa.r_prev)

    def test_step_scalar(self):
        aa = Anderson(2)
        x, g = 1.0, 2.0
        result, residual = aa.step(x, g)
        self.assertEqual(result, g)
        self.assertEqual(residual, aa.error(x, g - x))

    def test_error_relative_to_tolerance(self):
        #every component of the residual is measured against tolerance_abs + tolerance_rel * |x|
        aa = Anderson(tolerance_abs=1e-10, tolerance_rel=1e-6)
        x = np.array([1e8, 1e-8, 0.0])
        res = np.array([50.0, 1e-10, 1e-11])
        self.assertAlmostEqual(aa.error(x, res), 1e-10 / (1e-10 + 1e-14))

    def test_solve_large_states(self):
        #x = cos(x) at the scale s, the absolute tolerance alone is below the
        #floating point resolution of the large states
        for s in [1.0, 1e6, 1e8, 1e10]:
            aa = Anderson(m=5, tolerance_abs=1e-10, tolerance_rel=1e-10)
            x, res, _ = aa.solve(lambda x: s * np.cos(x / s) - x, np.array([0.0]), iterations_max=200)
            self.assertAlmostEqual(x[0] / s, 0.7390851332151607, places=8)

    def test_step_vector(self):
        aa = Anderson(2)
        x = np.array([1.0, 2.0])
        g = np.array([2.0, 3.0])
        result, residual = aa.step(x, g)
        np.testing.assert_array_equal(result, g)
        self.assertAlmostEqual(residual, aa.error(x, g - x))

    def test_solve_converge_scalar(self):
        # Solve x = cos(x) using solve method
        def func_scalar(x):
            return np.cos(x) - x  # f(x)=0 => x=cos(x)
        aa = Anderson(m=5, tolerance_abs=1e-10, tolerance_rel=0.0)
        x0 = np.array([0.0])
        x_sol, res, iters = aa.solve(func_scalar, x0, iterations_max=200)
        self.assertAlmostEqual(x_sol[0], 0.7390851332151607, places=7)

    def test_solve_converge_vector(self):
        # Solve system: x = x / ||x||, so solution is any unit vector. Start from random point.
        def func_vec(x):
            norm = np.linalg.norm(x)
            return x / norm - x
        aa = Anderson(m=5, tolerance_abs=1e-10, tolerance_rel=0.0)
        x0 = np.array([1.0, 1.0])
        x_sol, res, iters = aa.solve(func_vec, x0, iterations_max=200)
        # Check unit circle solution
        self.assertAlmostEqual(np.linalg.norm(x_sol), 1.0, places=7)

    def test_restart_behavior(self):
        # Check if restart clears the buffers after they are full
        aa = Anderson(m=2, restart=True)
        x = np.array([1.0, 2.0])
        g = np.array([1.5, 2.5])
        # step 1
        aa.step(x, g)
        # step 2 (fills buffer)
        x, res = aa.step(g, g+0.1)
        # step 3 (trigger restart)
        x, res = aa.step(x, x+0.2)
        self.assertEqual(len(aa.dx_buffer), 0)
        self.assertEqual(len(aa.dr_buffer), 0)


    def test_vector_affine_fixed_point(self):
        #the residual must be able to leave the span of the first step
        A = np.array([[0.5, 0.2], [-0.1, 0.3]])
        b = np.array([1.0, 2.0])
        aa = Anderson(m=4, tolerance_abs=1e-12, tolerance_rel=0.0)
        x, res, _ = aa.solve(
            lambda x: A @ x + b - x,
            np.zeros(2), iterations_max=20
            )
        np.testing.assert_allclose(x, np.linalg.solve(np.eye(2) - A, b), atol=1e-12)
        self.assertLessEqual(res, 1.0)


class TestNewtonAnderson(unittest.TestCase):
    """
    Extended tests for the 'NewtonAnderson' class.
    """

    def test_init(self):
        m = 5
        naa = NewtonAnderson(m)
        self.assertEqual(naa.m, m)
        self.assertFalse(naa.restart)
        self.assertEqual(len(naa.dx_buffer), 0)
        self.assertEqual(len(naa.dr_buffer), 0)

    def test_step_no_jacobian(self):
        naa = NewtonAnderson(2)
        x = np.array([1.0, 2.0])
        g = np.array([2.0, 3.0])
        result, residual = naa.step(x, g)
        # same behavior as Anderson if no jac
        np.testing.assert_array_equal(result, g)
        self.assertAlmostEqual(residual, naa.error(x, g - x))

    def test_step_with_jacobian_scalar(self):
        # Solve a scalar equation quickly:
        # Suppose g(x)=cos(x), jac= -sin(x)
        naa = NewtonAnderson(2)
        x = 0.0
        g = np.cos(x)
        j = -np.sin(x)
        result, residual = naa.step(x, g, j)
        # Just ensure it runs without error and returns valid result
        # Result is now a 1D array of length 1 due to flatten()
        self.assertTrue(np.isscalar(result) or (isinstance(result, np.ndarray) and result.size == 1))
        self.assertTrue(np.isscalar(residual))

    def test_step_with_jacobian_vector(self):
        naa = NewtonAnderson(2)
        x = np.array([1.0, 2.0])
        g = np.array([2.0, 4.0])
        # jac of g(x)= [2,0;0,2] for a trivial linear system
        jac = np.array([[2.0, 0.0],[0.0, 2.0]])
        result, residual = naa.step(x, g, jac)
        self.assertEqual(result.shape, (2,))
        self.assertTrue(residual >= 0)

    def test_step_keeps_exact_newton_iterate(self):
        #affine map with exact jacobian: the newton step hits the fixed point,
        #the anderson step must not pull it back towards the previous 'g'
        A = np.array([[0.2, 0.5, 0.0], [-0.3, 0.1, 0.4], [0.0, 0.6, -0.2]])
        b = np.array([1.0, -2.0, 0.5])
        x_star = np.linalg.solve(np.eye(3) - A, b)
        naa = NewtonAnderson()
        x = np.zeros(3)
        for _ in range(3):
            x, _ = naa.step(x, A @ x + b, A)
        np.testing.assert_allclose(x, x_star, atol=1e-12)

    def test_first_step_keeps_newton_iterate(self):
        #without history the anderson step on the newton iterate returns it,
        #and not the fixed-point update 'g' of the previous iterate
        A = np.array([[-1e6, 0.5], [0.0, -2.0]])
        b = np.array([1e6, -2.0])
        x = np.zeros(2)
        for J in [A, A[:1, :1]]:
            n = len(J)
            y, _ = NewtonAnderson().step(x[:n], J @ x[:n] + b[:n], J)
            np.testing.assert_allclose(y, np.linalg.solve(np.eye(n) - J, b[:n]), rtol=1e-12)

    def test_solve_scalar_equation(self):
        # Solve x = cos(x)
        naa = NewtonAnderson(m=5, tolerance_abs=1e-10, tolerance_rel=0.0)
        def func_scalar(x):
            return np.cos(x) - x
        def jac_scalar(x):
            return -np.sin(x) - 1.0  # derivative of (cos(x)-x)
        x0 = np.array([0.0])
        x_sol, res, iters = naa.solve(func_scalar, x0, jac=jac_scalar, iterations_max=200)
        self.assertAlmostEqual(x_sol[0], 0.7390851332151607, places=7)

    def test_newton_lu_matches_direct_solve(self):
        # the cached LU path must match a direct solve of the Newton matrix (jac - I)
        naa = NewtonAnderson()
        x = np.array([1.0, -2.0, 0.5])
        g = np.array([0.3, 0.1, -0.4])
        jac = np.array([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0], [1.0, 0.0, 2.0]])
        y, _ = naa._newton(x, g, jac)
        expected = x - np.linalg.solve(jac - np.eye(3), g - x)
        np.testing.assert_allclose(y, expected, atol=1e-12)

    def test_newton_lu_cache_reuse(self):
        # unchanged Newton matrix -> factorization is reused, changed -> refactored
        naa = NewtonAnderson()
        x = np.array([1.0, 2.0])
        g = np.array([2.0, 4.0])
        jac = np.array([[2.0, 0.0], [0.0, 3.0]])

        naa._newton(x, g, jac)
        cached = naa._lu
        self.assertIsNotNone(cached)

        #same matrix -> same factorization object
        naa._newton(x, g, jac)
        self.assertIs(naa._lu, cached)

        #different matrix -> new factorization
        naa._newton(x, g, jac + np.eye(2))
        self.assertIsNot(naa._lu, cached)

    def test_error_is_newton_correction(self):
        #with a jacobian the deviation of the iterate is the newton correction,
        #in the dense, sparse, operator and scalar paths
        x = np.array([1.0, -2.0, 0.5])
        g = np.array([0.3, 0.1, -0.4])
        jac = np.array([[-2e6, 1.0, 0.0], [0.0, -3.0, 1.0], [1.0, 0.0, -2.0]])
        dx = np.linalg.solve(jac - np.eye(3), g - x)
        op = NewtonOperator(lambda c, r: np.linalg.solve(c * jac - np.eye(3), r), shape=(3, 3))
        for J in [jac, sp.csc_matrix(jac), op]:
            naa = NewtonAnderson()
            _, err = naa._newton(x, g, J)
            self.assertAlmostEqual(err / naa.error(x, dx), 1.0, places=12)
        naa = NewtonAnderson()
        _, err = naa._newton(x[:1], g[:1], jac[:1, :1])
        self.assertAlmostEqual(err / naa.error(x[:1], (g[:1] - x[:1]) / (jac[0, 0] - 1.0)), 1.0, places=12)

    def test_error_singular_newton_matrix_is_residual(self):
        #where the newton matrix is singular there is no correction and the
        #residual is measured, an integrator at steady state 'g = x + u' with
        #'u != 0' is not converged
        x = np.array([0.0, 0.0])
        g = np.array([1e-3, 1e-3])
        jac = np.array([[1.0 - 50.0, 0.0], [0.0, 1.0]])
        naa = NewtonAnderson()
        _, err = naa._newton(x, g, jac)
        self.assertAlmostEqual(err / naa.error(x, [0.0, 1e-3]), 1.0, places=12)
        _, err = naa._newton(x[:1], g[:1], np.array([[1.0]]))
        self.assertAlmostEqual(err / naa.error(x[:1], g[:1]), 1.0, places=12)

    def test_newton_cache_cleared_on_reset(self):
        naa = NewtonAnderson()
        jac = np.array([[2.0, 0.0], [0.0, 3.0]])
        naa._newton(np.array([1.0, 2.0]), np.array([2.0, 4.0]), jac)
        self.assertIsNotNone(naa._A)
        naa.reset()
        self.assertIsNone(naa._A)
        self.assertIsNone(naa._lu)


class TestSolveRoot(unittest.TestCase):
    """
    Tests for the 'solve_root' Anderson-accelerated damped Newton root solver.
    """

    def test_scalar_with_jac(self):
        # x^2 - 2 = 0 -> sqrt(2)
        x, res, it = solve_root(NewtonAnderson(), lambda x: x**2 - 2.0,
                                np.array([1.0]), jac=lambda x: 2.0*x, tolerance=1e-12)
        self.assertAlmostEqual(x[0], np.sqrt(2.0), places=10)
        self.assertLess(res, 1e-12)

    def test_scalar_numerical_jac(self):
        x, res, it = solve_root(NewtonAnderson(), lambda x: x**2 - 2.0,
                                np.array([1.0]), tolerance=1e-10)
        self.assertAlmostEqual(x[0], np.sqrt(2.0), places=8)

    def test_basin_preservation_cold_start(self):
        # x^2 - 4 = 0 has roots +-2; the damped Newton must stay in the basin
        # of the start, not jump across the root (the bug a raw fixed-point map
        # x + F would cause)
        func = lambda x: x**2 - 4.0
        x_pos, *_ = solve_root(NewtonAnderson(), func, np.array([1.0]), tolerance=1e-12)
        x_neg, *_ = solve_root(NewtonAnderson(), func, np.array([-1.0]), tolerance=1e-12)
        self.assertAlmostEqual(x_pos[0], 2.0, places=8)
        self.assertAlmostEqual(x_neg[0], -2.0, places=8)

    def test_near_zero_start(self):
        # F(x) = x - 3, x0 = 0 -> 3 (relies on the num_jac absolute step floor)
        x, res, it = solve_root(NewtonAnderson(), lambda x: x - 3.0,
                                np.array([0.0]), tolerance=1e-12)
        self.assertAlmostEqual(x[0], 3.0, places=10)

    def test_vector_nonlinear(self):
        # circle and line: x0^2 + x1^2 = 1, x1 = x0 -> (1/sqrt2, 1/sqrt2)
        def func(x):
            return np.array([x[0]**2 + x[1]**2 - 1.0, x[1] - x[0]])
        x, res, it = solve_root(NewtonAnderson(), func, np.array([0.5, 0.9]), tolerance=1e-12)
        np.testing.assert_allclose(x, [1/np.sqrt(2), 1/np.sqrt(2)], atol=1e-8)

    def test_warmstart_converges_immediately(self):
        func = lambda x: x**2 - 2.0
        x, *_ = solve_root(NewtonAnderson(), func, np.array([1.0]), tolerance=1e-12)
        _, _, it = solve_root(NewtonAnderson(), func, x, tolerance=1e-12)
        self.assertEqual(it, 0)

class TestSingularNewtonMatrix(unittest.TestCase):
    """
    Test the handling of a singular Newton matrix.

    The Newton matrix 'jac - I' is structurally singular whenever a state's
    derivative does not depend on that state: a 'PID's integrator has
    'dx/dt = u', so its Jacobian row is zero. 'scipy.linalg.lu_factor' does not
    raise on that, it warns and leaves a zero pivot, after which 'lu_solve'
    returns inf/nan. Those propagate into the block state and only surface many
    iterations later as an SVD failure inside the anderson least squares.
    """

    def test_factorize_rejects_singular(self):
        """a singular matrix yields no factorization"""

        self.assertIsNone(_factorize(np.array([[-50.0, 0.0], [0.0, 0.0]])))
        self.assertIsNone(_factorize(np.zeros((2, 2))))
        self.assertIsNone(_factorize(np.zeros((0, 0))))


    def test_factorize_accepts_regular(self):
        """a regular matrix factorizes and solves correctly"""

        from scipy.linalg import lu_solve

        A = np.array([[-50.0, 0.0], [0.0, -2.0]])
        lu = _factorize(A)

        self.assertIsNotNone(lu)
        self.assertTrue(np.allclose(lu_solve(lu, np.array([1.0, 4.0])), [-0.02, -2.0]))


    def test_singular_step_is_finite(self):
        """the correction stays finite where 'lu_solve' would give inf/nan"""

        A = np.array([[-50.0, 0.0], [0.0, 0.0]])
        dx, rest = _singular_step(A, np.array([1.0, 0.382]))

        self.assertTrue(np.all(np.isfinite(dx)))

        #newton on the range, no correction on the null space
        self.assertAlmostEqual(dx[0], 1.0 / -50.0, places=12)
        self.assertAlmostEqual(dx[1], 0.0, places=12)

        #the residual outside the range is left
        np.testing.assert_allclose(rest, [0.0, 0.382], atol=1e-15)


    def test_newton_step_survives_singular_jacobian(self):
        """the vector path does not produce inf/nan"""

        opt = NewtonAnderson()
        x = np.array([0.0, 0.0])
        g = np.array([1.0, 0.382])
        jac = np.eye(2) + np.array([[-50.0, 0.0], [0.0, 0.0]])

        y, res = opt._newton(x, g, jac)

        self.assertTrue(np.all(np.isfinite(y)), f"got {y}")
        self.assertTrue(np.isfinite(res))


    def test_newton_step_survives_zero_scalar_jacobian(self):
        """the scalar path does not divide by zero

        'jac - 1 == 0' is the scalar face of the same singularity, and an
        'Integrator' ('dx/dt = u') hits it exactly.
        """

        opt = NewtonAnderson()
        y, res = opt._newton(np.array([0.0]), np.array([1.0]), np.array([[1.0]]))

        self.assertTrue(np.all(np.isfinite(y)), f"got {y}")
        self.assertTrue(np.isfinite(res))


# RUN TESTS LOCALLY ====================================================================

if __name__ == '__main__':
    unittest.main(verbosity=2)
