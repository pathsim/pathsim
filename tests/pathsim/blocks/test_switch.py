########################################################################################
##
##                                  TESTS FOR 
##                              'blocks.switch.py'
##
##                              Milan Rother 2025
##
########################################################################################

# IMPORTS ==============================================================================

import unittest
import numpy as np

from pathsim import Simulation, Connection
from pathsim.blocks import Source, Constant, Amplifier, Adder, Scope
from pathsim.blocks.switch import Switch
from pathsim.events import Schedule


# TESTS ================================================================================

class TestSwitch(unittest.TestCase):
    """
    Test the implementation of the 'Switch' block class
    """

    def test_init(self):

        #test default initialization
        S = Switch()
        self.assertEqual(S.switch_state, None)

        #test special initialization
        S = Switch(1)
        self.assertEqual(S.switch_state, 1)

        S = Switch(switch_state=0)
        self.assertEqual(S.switch_state, 0)


    def test_len(self):

        #has no direct passthrough
        S = Switch()
        self.assertEqual(len(S), 0)

        #has direct passthrough
        S = Switch(0)
        self.assertEqual(len(S), 1)


    def test_select(self):

        #test the switch state selector
        S = Switch()
        self.assertEqual(S.switch_state, None)

        S.select(0)
        self.assertEqual(S.switch_state, 0)

        S.select(1)
        self.assertEqual(S.switch_state, 1)

        S.select(3)
        self.assertEqual(S.switch_state, 3)


    def test_update(self):

        #test default initialization
        S = Switch()
        self.assertEqual(S.switch_state, None)

        S.inputs[0] = 3
        S.update(0)

        #test if no passthrough
        self.assertEqual(S.outputs[0], 0.0)

        #test switch setting
        S = Switch(3)
        self.assertEqual(S.switch_state, 3)

        S.inputs[0] = 3
        S.inputs[1] = 4
        S.inputs[2] = 5
        S.inputs[3] = 6
        S.inputs[4] = 7

        S.update(0)

        self.assertEqual(S.outputs[0], 6)

        S.select(1)
        S.update(0)

        self.assertEqual(S.outputs[0], 4)


    def test_select_during_run_passes_input_through(self):

        #selecting a port during a run makes the switch a passthrough, the
        #graph has to follow, otherwise the output lags the input by a step
        Src = Source(lambda t: t)
        A = Amplifier(1.0)
        S = Switch()
        Sco = Scope()
        E = Schedule(t_start=0.5, t_period=100, func_act=lambda t: S.select(0))
        Sim = Simulation(
            [S, Sco, A, Src],
            [Connection(Src, A), Connection(A, S), Connection(S, Sco)],
            events=[E],
            dt=0.1,
            log=False
            )
        Sim.run(1.0)

        t, y = Sco.read()
        after = t > 0.55
        self.assertTrue(np.allclose(y[0][after], t[after]))


    def test_select_closes_algebraic_loop(self):

        #y = 1 + 0.5 y through the switch -> y = 2 once the port is selected
        C = Constant(1.0)
        Add = Adder()
        A = Amplifier(0.5)
        S = Switch()
        Sim = Simulation(
            [S, A, Add, C],
            [Connection(C, Add[0]), Connection(Add, S), Connection(S, A), Connection(A, Add[1])],
            dt=0.1,
            log=False
            )
        Sim.run(0.2)
        self.assertEqual(Add.outputs[0], 1.0)

        S.select(0)
        Sim.run(0.2)
        self.assertAlmostEqual(Add.outputs[0], 2.0, places=8)

    def test_detached_select_preserves_other_graph_inputs(self):

        source, amp, scope = Constant(7), Amplifier(1), Scope()
        connection = Connection(source, amp)
        sim = Simulation(
            [source, amp, scope], [connection, Connection(amp, scope)],
            dt=0.1, log=False
        )
        sim.run(0.2)
        connection.off()
        Switch().select(0)
        sim.run(0.2)
        _, data = scope.read()
        self.assertTrue(np.all(data[0] == 7))


# RUN TESTS LOCALLY ====================================================================

if __name__ == '__main__':
    unittest.main(verbosity=2)
