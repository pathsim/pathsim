########################################################################################
##
##                                  TESTS FOR
##                             'blocks.relay.py'
##
########################################################################################

# IMPORTS ==============================================================================

import unittest
import numpy as np

from pathsim import Simulation, Connection
from pathsim.blocks import Constant, Scope, StepSource
from pathsim.blocks.relay import Relay
from pathsim.events.zerocrossing import ZeroCrossingUp, ZeroCrossingDown
from pathsim.exceptions import ConvergenceError


# TESTS ================================================================================

class TestRelay(unittest.TestCase):
    """
    Test the implementation of the 'Relay' block class
    """

    def test_init_default(self):

        R = Relay()

        self.assertEqual(R.threshold_up, 1.0)
        self.assertEqual(R.threshold_down, 0.0)
        self.assertEqual(R.value_up, 1.0)
        self.assertEqual(R.value_down, 0.0)

        #check events are created
        self.assertEqual(len(R.events), 3)
        self.assertIsInstance(R.events[0], ZeroCrossingUp)
        self.assertIsInstance(R.events[1], ZeroCrossingDown)


    def test_initial_output_is_a_relay_state(self):

        #a two-state relay must start in one of its two states, not at the
        #register default -> 'value_down' before any threshold crossing
        R = Relay(threshold_up=0.5, threshold_down=-0.5, value_up=1.0, value_down=-1.0)
        self.assertEqual(R.outputs[0], -1.0)

        #and it must return there after a reset, not fall back to zero
        R.events[0].func_act(0)
        self.assertEqual(R.outputs[0], 1.0)
        R.reset()
        self.assertEqual(R.outputs[0], -1.0)


    def test_init_custom(self):

        R = Relay(
            threshold_up=21.0,
            threshold_down=19.0,
            value_up=0.0,
            value_down=1.0
        )

        self.assertEqual(R.threshold_up, 21.0)
        self.assertEqual(R.threshold_down, 19.0)
        self.assertEqual(R.value_up, 0.0)
        self.assertEqual(R.value_down, 1.0)


    def test_len(self):

        R = Relay()
        self.assertEqual(len(R), 0)


    def test_update(self):

        #update is a no-op for relay (events handle switching)
        R = Relay()
        R.inputs[0] = 5.0
        R.update(0)

        #output unchanged since update is a no-op
        self.assertEqual(R.outputs[0], 0.0)


    def test_event_functions(self):

        R = Relay(threshold_up=2.0, threshold_down=-1.0)

        #check up-crossing event function: input - threshold_up
        R.inputs[0] = 5.0
        evt_up = R.events[0].func_evt(0)
        self.assertEqual(evt_up, 3.0)  # 5 - 2

        R.inputs[0] = 0.0
        evt_up = R.events[0].func_evt(0)
        self.assertEqual(evt_up, -2.0)  # 0 - 2

        #check down-crossing event function: input - threshold_down
        R.inputs[0] = 0.0
        evt_down = R.events[1].func_evt(0)
        self.assertEqual(evt_down, 1.0)  # 0 - (-1)

        R.inputs[0] = -5.0
        evt_down = R.events[1].func_evt(0)
        self.assertEqual(evt_down, -4.0)  # -5 - (-1)


    def test_event_actions(self):

        R = Relay(
            threshold_up=1.0,
            threshold_down=-1.0,
            value_up=10.0,
            value_down=-10.0
        )

        #trigger up action
        R.events[0].func_act(0)
        self.assertEqual(R.outputs[0], 10.0)

        #trigger down action
        R.events[1].func_act(0)
        self.assertEqual(R.outputs[0], -10.0)


    def test_thermostat_scenario(self):

        #thermostat: heater on below 19, off above 21
        R = Relay(
            threshold_up=21.0,
            threshold_down=19.0,
            value_up=0.0,
            value_down=1.0
        )

        #temperature rises above 21 -> heater off
        R.events[0].func_act(0)
        self.assertEqual(R.outputs[0], 0.0)

        #temperature drops below 19 -> heater on
        R.events[1].func_act(0)
        self.assertEqual(R.outputs[0], 1.0)


    def test_port_labels(self):

        R = Relay()
        self.assertEqual(R.input_port_labels, {"in": 0})
        self.assertEqual(R.output_port_labels, {"out": 0})


    def test_state_at_run_start_follows_input(self):

        #an input that is already past a threshold at the start never crosses
        #it, the state has to follow it from the start (same as Simulink)
        for u, expected in [(5.0, 1.0), (1.0, 1.0), (0.5, -1.0), (-3.0, -1.0)]:
            with self.subTest(u=u):
                C = Constant(u)
                R = Relay(threshold_up=1.0, threshold_down=0.0, value_up=1.0, value_down=-1.0)
                S = Scope()
                Sim = Simulation([S, R, C], [Connection(C, R), Connection(R, S)], dt=0.1, log=False)
                Sim.run(1)
                _, y = S.read()
                self.assertTrue(np.all(y[0] == expected))


    def test_state_between_thresholds_kept_over_runs(self):

        #between the thresholds the relay keeps its state from the last run
        C = Constant(5.0)
        R = Relay(threshold_up=1.0, threshold_down=0.0)
        Sim = Simulation([C, R], [Connection(C, R)], dt=0.1, log=False)
        Sim.run(1)
        self.assertEqual(R.outputs[0], 1.0)

        C.value = 0.5
        Sim.run(1)
        self.assertEqual(R.outputs[0], 1.0)

        C.value = -1.0
        Sim.run(1)
        self.assertEqual(R.outputs[0], 0.0)

    def test_startup_hysteresis_is_independent_of_block_order(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                source = Constant(5)
                first = Relay(value_down=2, value_up=0.5)
                last = Relay()
                chain = [source, first, last]
                sim = Simulation(
                    list(reversed(chain)) if reverse else chain,
                    [Connection(source, first), Connection(first, last)],
                    dt=0.1, log=False
                )
                sim.run(0.3)
                self.assertEqual(first.outputs[0], 0.5)
                self.assertEqual(last.outputs[0], 0)

    def test_initial_step_propagates_through_relays(self):

        for count in (1, 2):
            with self.subTest(count=count):
                source = StepSource(amplitude=5, tau=0)
                relays = [Relay() for _ in range(count)]
                scope = Scope()
                chain = [source, *relays, scope]
                sim = Simulation(
                    list(reversed(chain)),
                    [Connection(a, b) for a, b in zip(chain, chain[1:])],
                    dt=0.1, log=False
                )
                sim.run(0.3)
                _, data = scope.read()
                self.assertTrue(np.all(data[0] == 1.0))


    def test_start_event_not_detected_during_run(self):

        #only the zero crossings switch the relay during a run
        C = Constant(5.0)
        R = Relay(threshold_up=1.0, threshold_down=0.0)
        Sim = Simulation([C, R], [Connection(C, R)], dt=0.1, log=False)
        Sim.run(1)
        self.assertEqual(list(R.events[2]), [0.0])

    def test_inconsistent_startup_state_raises(self):

        relay = Relay(value_up=-1, value_down=2)
        sim = Simulation([relay], [Connection(relay, relay)],
                         dt=0.1, iterations_max=4, log=False)
        with self.assertRaisesRegex(ConvergenceError, "startup state"):
            sim.run(0.3)


# RUN TESTS LOCALLY ====================================================================

if __name__ == '__main__':
    unittest.main(verbosity=2)
