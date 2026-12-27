########################################################################################
##
##                     Testing systems with discontinuities at events
##
########################################################################################

# IMPORTS ==============================================================================

import unittest
import numpy as np

from pathsim import Simulation, Connection
from pathsim.blocks import StepSource, Constant, Integrator, Adder, PID, PT1
from pathsim.events import ScheduleList

from pathsim.solvers import (
    RKCK54, ESDIRK43,
    GEAR21, GEAR32, GEAR43, GEAR54, GEAR52A,
    BDF2, BDF3, BDF4, BDF5, BDF6
    )


# TESTCASE =============================================================================

class TestPiecewiseLinearSystem(unittest.TestCase):
    """Integrators of piecewise constant right hand sides, one with an input
    step at t=1 and one with a state reset at t=2.5. Every solver integrates
    a linear solution exactly, the solution is only piecewise linear, so a
    solver is exact only if no step uses the solution from before an event.

    The bound allows the local error of the tolerances in every step, which
    is far above rounding. The tolerances are the defaults and tight ones.
    """

    checkpoints = [0.5, 1.5, 2.0, 3.0, 5.0]

    tolerances = [(1e-4, 1e-8), (0.0, 1e-10)]

    def check(self, Solver, adaptive, tolerance_lte_rel, tolerance_lte_abs):
        stp = StepSource(1.0, 1.0)
        one = Constant(1.0)
        int_step = Integrator()
        int_reset = Integrator()

        def reset(t):
            int_reset.state = 0.0

        sim = Simulation(
            [stp, one, int_step, int_reset],
            [Connection(stp, int_step), Connection(one, int_reset)],
            events=[ScheduleList([2.5], func_act=reset)],
            dt=0.01,
            Solver=Solver,
            tolerance_lte_rel=tolerance_lte_rel,
            tolerance_lte_abs=tolerance_lte_abs,
            log=False
            )

        #states at the checkpoints and number of accepted steps
        x, steps = [], 0
        for t in self.checkpoints:
            steps += sim.run(t - sim.time, adaptive=adaptive)["successful_steps"]
            x.append([int_step.state[0], int_reset.state[0]])

        #exact solution
        t = np.array(self.checkpoints)
        x_ref = np.column_stack([np.maximum(t - 1.0, 0.0), np.where(t < 2.5, t, t - 2.5)])

        bound = steps * (tolerance_lte_abs + tolerance_lte_rel * np.abs(x_ref))
        self.assertTrue(np.all(np.abs(np.array(x) - x_ref) <= bound))


    def test_adaptive_solvers(self):
        for Solver in [RKCK54, ESDIRK43, GEAR21, GEAR32, GEAR43, GEAR54, GEAR52A]:
            for rel, abs_ in self.tolerances:
                with self.subTest(Solver=Solver.__name__, rel=rel, abs=abs_):
                    self.check(Solver, True, rel, abs_)


    def test_fixed_step_solvers(self):
        for Solver in [BDF2, BDF3, BDF4, BDF5, BDF6, GEAR32, GEAR52A]:
            for rel, abs_ in self.tolerances:
                with self.subTest(Solver=Solver.__name__, rel=rel, abs=abs_):
                    self.check(Solver, False, rel, abs_)


class TestPIDStepSystem(unittest.TestCase):
    """PID loop with a step of the setpoint at t=1 from issue #319, the GEAR
    solvers against a RKCK54 reference at tight tolerances.

    The local error of an accepted step is within the tolerances, for this
    stable loop the global error is within the sum of the local errors of
    the solver and of the reference.
    """

    def solve(self, Solver, tolerance_lte_rel, tolerance_lte_abs):
        src = StepSource(1.0, 1.0)
        add = Adder("+-")
        pid = PID(1.0, 0.5, 0.1)
        pt1 = PT1(1.0, 0.5)
        sim = Simulation(
            [src, add, pid, pt1],
            [Connection(src, add[0]), Connection(add, pid), Connection(pid, pt1), Connection(pt1, add[1])],
            dt=0.01,
            Solver=Solver,
            tolerance_lte_rel=tolerance_lte_rel,
            tolerance_lte_abs=tolerance_lte_abs,
            log=False
            )
        steps = sim.run(5)["successful_steps"]
        return np.concatenate([pid.state, pt1.state]), steps


    def test_gear_solvers(self):
        rel_ref, abs_ref = 1e-12, 1e-14
        x_ref, steps_ref = self.solve(RKCK54, rel_ref, abs_ref)

        #default tolerances of issue #319 and tight tolerances
        for rel, abs_ in [(1e-4, 1e-8), (1e-6, 1e-8)]:
            for Solver in [GEAR21, GEAR32, GEAR43, GEAR54, GEAR52A]:
                with self.subTest(Solver=Solver.__name__, rel=rel):
                    x, steps = self.solve(Solver, rel, abs_)
                    bound = (
                        steps * (abs_ + rel * np.abs(x_ref))
                        + steps_ref * (abs_ref + rel_ref * np.abs(x_ref))
                        )
                    self.assertTrue(np.all(np.abs(x - x_ref) <= bound))


# RUN TESTS LOCALLY ====================================================================

if __name__ == '__main__':
    unittest.main(verbosity=2)
