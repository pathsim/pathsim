########################################################################################
##
##                                  TESTS FOR 
##                              'blocks.delay.py'
##
##                              Milan Rother 2024
##
########################################################################################

# IMPORTS ==============================================================================

import os
import tempfile
import unittest
import numpy as np

from pathsim.blocks.delay import Delay
from pathsim.utils.adaptivebuffer import AdaptiveBuffer
from pathsim import Simulation, Connection
from pathsim.blocks import Adder, Amplifier, Constant, Scope, Source
from pathsim.solvers import EUF, RK4, RKBS32, SSPRK22

from tests.pathsim.blocks._embedding import Embedding


# TESTS ================================================================================

class TestDelay(unittest.TestCase):
    """
    Test the implementation of the 'Delay' block class
    """

    def test_init(self):

        #test specific initialization
        D = Delay(tau=1)

        self.assertTrue(isinstance(D._buffer, AdaptiveBuffer))
        self.assertEqual(D.tau, 1)


    def test_embedding(self):

        D = Delay(tau=10)
        E = Embedding(D, np.sin, lambda t: np.sin(t-10) if t>10 else 0.0)
        for t in range(100): self.assertEqual(*E.check_SISO(t))


    def test_len(self):
        
        D = Delay()

        #no passthrough
        self.assertEqual(len(D), 0)


    def test_reset(self):

        D = Delay(tau=100)

        for t in range(10):
            D.sample(t, 1.0)

        self.assertEqual(len(D._buffer), 10)

        D.reset()

        #test if reset worked
        self.assertEqual(len(D._buffer), 0)  
        

    def test_sample(self):

        D = Delay(tau=100)

        for t in range(10):

            #test internal buffer length
            self.assertEqual(len(D._buffer), t)

            D.sample(t, None)


    def test_update(self):

        #test delay without interpolation
        D = Delay(tau=10)

        for t in range(100):

            D.inputs[0] = t
            D.sample(t, None)

            D.update(t)

            #test if delay is correctly applied
            self.assertEqual(D.outputs[0], max(0, t-10))

        #test delay with local interpolation
        D = Delay(tau=10.5)

        for t in range(100):

            D.inputs[0] = t
            D.sample(t, None)

            D.update(t)

            #test if delay is correctly applied
            self.assertEqual(D.outputs[0], max(0, t-10.5))


class TestDelayDiscrete(unittest.TestCase):
    """
    Test the discrete-time (sampling_period) mode of the 'Delay' block class
    """

    def test_init_discrete(self):

        D = Delay(tau=0.01, sampling_period=0.001)

        self.assertEqual(D._n, 10)
        self.assertEqual(len(D._ring), 10)
        self.assertTrue(hasattr(D, 'events'))
        self.assertEqual(len(D.events), 1)


    def test_n_computation(self):

        #exact multiple
        D = Delay(tau=0.05, sampling_period=0.01)
        self.assertEqual(D._n, 5)

        #rounding
        D = Delay(tau=0.015, sampling_period=0.01)
        self.assertEqual(D._n, 2)

        #minimum of 1
        D = Delay(tau=0.001, sampling_period=0.01)
        self.assertEqual(D._n, 1)


    def test_len(self):

        D = Delay(tau=0.01, sampling_period=0.001)

        #no passthrough
        self.assertEqual(len(D), 0)


    def test_reset(self):

        D = Delay(tau=0.01, sampling_period=0.001)

        #push some values
        D._sample_next_timestep = True
        D.inputs[0] = 42.0
        D.sample(0, 0.001)

        D.reset()

        #ring buffer should be all zeros
        self.assertTrue(all(v == 0.0 for v in D._ring))
        self.assertEqual(len(D._ring), D._n)


    def test_discrete_delay(self):

        n = 3
        D = Delay(tau=0.003, sampling_period=0.001)

        self.assertEqual(D._n, n)

        #push values through the ring buffer
        outputs = []
        for k in range(10):
            D.inputs[0] = float(k)
            D._sample_next_timestep = True
            D.sample(k * 0.001, 0.001)
            D.update(k * 0.001)
            outputs.append(D.outputs[0])

        #first n outputs should be 0 (initial buffer fill)
        for k in range(n):
            self.assertEqual(outputs[k], 0.0, f"output[{k}] should be 0.0")

        #after that, output should be delayed by n samples
        for k in range(n, 10):
            self.assertEqual(outputs[k], float(k - n), f"output[{k}] should be {k-n}")


    def test_no_sample_without_flag(self):

        D = Delay(tau=0.003, sampling_period=0.001)

        #push a value without the flag set
        D.inputs[0] = 42.0
        D.sample(0, 0.001)

        #ring buffer should be unchanged (all zeros)
        self.assertTrue(all(v == 0.0 for v in D._ring))


    def test_event_publishes_sample_before_input_is_latched(self):

        for n in [1, 3]:
            with self.subTest(n=n):
                D = Delay(tau=n, sampling_period=1)

                for k in range(8):
                    D.events[0].resolve(k)
                    D.update(k)
                    expected = float(k - n + 1) if k >= n else 0.0
                    self.assertEqual(D.outputs[0], expected)

                    D.inputs[0] = float(k + 1)
                    D.sample(k, 1)

                    #latching the current input must not advance the output
                    D.update(k + 0.5)
                    self.assertEqual(D.outputs[0], expected)


    def test_feedback_delay(self):

        ts = 0.001
        values = np.array([1.0, 0.0, -0.5, 2.0, 0.25, -1.0, 0.5, 0.0])

        for solver in [RKBS32, SSPRK22, RK4, EUF]:
            for adaptive in [True, False]:
                for n, gain in [(1, 1.0), (3, 0.5)]:
                    with self.subTest(solver=solver, adaptive=adaptive, n=n):
                        src = Source(lambda t: values[min(
                            int(np.floor(t / ts + 1e-9)), len(values) - 1)])
                        add = Adder()
                        delay = Delay(tau=n * ts, sampling_period=ts)
                        amp = Amplifier(gain)
                        scope = Scope(sampling_period=ts, t_wait=0.5 * ts)

                        sim = Simulation(
                            [src, add, delay, amp, scope],
                            [Connection(src, add[0]), Connection(delay, amp),
                             Connection(amp, add[1]), Connection(add, delay, scope)],
                            dt=ts / 4, dt_max=ts / 4, Solver=solver, log=False,
                            )
                        sim.run(len(values) * ts, adaptive=adaptive)

                        expected = values.copy()
                        for k in range(n, len(values)):
                            expected[k] += gain * expected[k - n]

                        _, data = scope.read()
                        np.testing.assert_allclose(data[0], expected, atol=1e-12)


class TestDelayInitialValue(unittest.TestCase):
    """
    Test the initial value of the 'Delay' block in both modes
    """

    def _simulate(self, y0, sampling_period, duration, tau=0.5, dt=0.01, checkpoint_at=None):
        """Delay of a two channel ramp, returns the recorded delay output. With
        'checkpoint_at', the run is saved at that time and continued in a newly
        constructed simulation that loads the checkpoint."""

        def build():
            src1 = Source(lambda t: 1.0 + t)
            src2 = Source(lambda t: -1.0 - 2.0 * t)
            delay = Delay(tau=tau, sampling_period=sampling_period, initial_value=y0)
            scope = Scope()
            sim = Simulation(
                [src1, src2, delay, scope],
                [Connection(src1, delay[0]), Connection(src2, delay[1]),
                 Connection(delay[0], scope[0]), Connection(delay[1], scope[1])],
                dt=dt, log=False
                )
            return sim, scope

        sim, scope = build()

        if checkpoint_at is None:
            sim.run(duration)
            return scope.read()

        sim.run(checkpoint_at)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "cp")
            sim.save_checkpoint(path)
            sim, scope = build()
            sim.load_checkpoint(path)
        sim.run(duration - checkpoint_at, reset=False)
        return scope.read()


    def test_default_is_zero(self):

        for sampling_period in [None, 0.1]:
            with self.subTest(sampling_period=sampling_period):
                D = Delay(tau=10, sampling_period=sampling_period)
                D.update(0.0)
                self.assertEqual(D.outputs[0], 0.0)


    def test_scalar(self):

        y0 = 3.0

        for sampling_period in [None, 0.1]:
            with self.subTest(sampling_period=sampling_period):
                D = Delay(tau=1.0, sampling_period=sampling_period, initial_value=y0)
                src = Source(lambda t: 5.0)
                scope = Scope()
                sim = Simulation(
                    [src, D, scope],
                    [Connection(src, D), Connection(D, scope)],
                    dt=0.01, log=False
                    )
                sim.run(2.0)

                t, (y,) = scope.read()
                np.testing.assert_array_equal(y[t < 0.95], y0)
                np.testing.assert_array_equal(y[t > 1.05], 5.0)


    def test_continuous_first_sample_arrives_at_delay(self):

        source = Source(lambda t: 5.0)
        delay = Delay(tau=0.5, initial_value=-1.0)
        scope = Scope()
        sim = Simulation(
            [source, delay, scope],
            [Connection(source, delay), Connection(delay, scope)],
            dt=0.25, log=False
            )
        sim.run(1.0, adaptive=False)

        times, (values,) = scope.read()
        np.testing.assert_array_equal(times, [0.0, 0.25, 0.5, 0.75, 1.0])
        np.testing.assert_array_equal(values, [-1.0, -1.0, 5.0, 5.0, 5.0])


    def test_first_sample_arrival_for_delay_added_after_start(self):

        for start in (0.1, 0.2, 0.6):
            with self.subTest(start=start):
                source = Constant(5.0)
                sim = Simulation([source], dt=0.1, log=False)
                sim.run(start, adaptive=False)

                delay = Delay(tau=0.4, initial_value=-1.0)
                scope = Scope()
                sim.add_block(delay)
                sim.add_block(scope)
                sim.add_connection(Connection(source, delay))
                sim.add_connection(Connection(delay, scope))
                sim.run(0.5, adaptive=False)

                times, (values,) = scope.read()
                np.testing.assert_allclose(times[-3:], [start + dt for dt in (0.3, 0.4, 0.5)])
                np.testing.assert_array_equal(values[-3:], [-1.0, 5.0, 5.0])


    def test_vector(self):

        y0 = np.array([-1.0, 1.0])

        for sampling_period in [None, 0.1]:
            with self.subTest(sampling_period=sampling_period):
                t, (y1, y2) = self._simulate(y0, sampling_period, duration=1.0)

                #initial value before the delayed input arrives
                mask = t < 0.45
                np.testing.assert_array_equal(y1[mask], y0[0])
                np.testing.assert_array_equal(y2[mask], y0[1])

                #delayed input afterwards
                mask = t > 0.55
                self.assertTrue(np.all(y1[mask] >= 1.0))
                self.assertTrue(np.all(y2[mask] <= -1.0))


    def test_no_state(self):

        #the initial value is an output, not a state of the block
        for sampling_period in [None, 0.1]:
            with self.subTest(sampling_period=sampling_period):
                D = Delay(tau=1.0, sampling_period=sampling_period, initial_value=[1.0, 2.0])
                sim = Simulation([D], log=False)
                self.assertIsNone(D.engine)
                self.assertEqual(sim.size[1], 0)


    def test_reset(self):

        y0 = np.array([4.0, -1.0])

        for sampling_period in [None, 0.1]:
            with self.subTest(sampling_period=sampling_period):
                first = self._simulate(y0, sampling_period, duration=1.0)

                D = Delay(tau=0.5, sampling_period=sampling_period, initial_value=y0)
                D.inputs.update_from_array([7.0, 7.0])
                for k in range(20):
                    if sampling_period is not None:
                        D.events[0].resolve(0.1 * k)
                    D.sample(0.1 * k, 0.1)
                D.reset()
                D.update(0.6)
                np.testing.assert_array_equal(D.outputs.to_array(), y0)

                #a reset simulation reproduces the first run
                np.testing.assert_array_equal(
                    self._simulate(y0, sampling_period, duration=1.0)[1], first[1])


    def test_checkpoint(self):

        for y0 in [2.0, np.array([1.0, 3.0])]:
            for sampling_period in [None, 0.1]:
                with self.subTest(y0=y0, sampling_period=sampling_period):

                    reference = self._simulate(y0, sampling_period, duration=1.0)

                    #checkpoint before and after the delayed input arrives
                    for checkpoint_at in [0.3, 0.7]:
                        t, y = self._simulate(
                            y0, sampling_period, duration=1.0, checkpoint_at=checkpoint_at)

                        #continued run matches the uninterrupted run after the checkpoint
                        n = len(t)
                        np.testing.assert_allclose(t, reference[0][-n:])
                        np.testing.assert_allclose(y, reference[1][:, -n:])


# RUN TESTS LOCALLY ====================================================================

if __name__ == '__main__':
    unittest.main(verbosity=2)
