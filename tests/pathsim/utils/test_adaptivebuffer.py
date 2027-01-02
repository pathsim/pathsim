########################################################################################
##
##                                     TESTS FOR 
##                             'utils/adaptivebuffer.py'
##
##                                 Milan Rother 2024
##
########################################################################################

# IMPORTS ==============================================================================

import unittest
import numpy as np

from pathsim.utils.adaptivebuffer import (
    AdaptiveBuffer
    )


# TESTS ================================================================================

class TestAdaptiveBuffer(unittest.TestCase):
    """
    test the implementation of the 'AdaptiveBuffer' class 
    """

    def test_init(self):

        d = 100

        buffer = AdaptiveBuffer(d)

        #test initialization
        self.assertEqual(buffer.delay, d)
        self.assertEqual(len(buffer.buffer_t), 0)
        self.assertEqual(len(buffer.buffer_v), 0)


    def test_add(self):

        d = 100

        buffer = AdaptiveBuffer(d)

        for i in range(10*d):

            buffer.add(i, i)

            #test the counter
            self.assertLessEqual(len(buffer.buffer_t), min(i+1, d+buffer.ns+1))

            


    def test_get_empty(self):

        d = 100

        buffer = AdaptiveBuffer(d)

        #test default empty buffer
        self.assertEqual(buffer.get(123), 0)


    def test_get(self):

        d = 100

        buffer = AdaptiveBuffer(d)

        for i in range(10*d):

            buffer.add(i, i)

            #test buffer readout
            self.assertEqual(buffer.get(i), 0 if i < d else i-d)


    def test_get_initial_value(self):

        d = 10

        for y0 in [2.5, np.array([1.0, -3.0])]:

            buffer = AdaptiveBuffer(d, initial_value=y0)

            #empty buffer returns the initial value
            np.testing.assert_array_equal(buffer.get(5), y0)

            for i in range(3*d):

                buffer.add(i, i * np.ones_like(y0))

                #initial value until the delayed data arrives
                expected = y0 if i < d else (i-d) * np.ones_like(y0)
                np.testing.assert_array_equal(buffer.get(i), expected)

            #clearing restores the initial value
            buffer.clear()
            np.testing.assert_array_equal(buffer.get(5*d), y0)


    def test_interp_at_first_sample(self):

        buffer = AdaptiveBuffer(0.4, initial_value=-1)
        self.assertEqual(buffer.interp(0.2), -1)

        buffer.add(0.2, 5)
        buffer.add(0.4, 7)
        self.assertEqual(buffer.interp(0.1), -1)
        self.assertEqual(buffer.interp(0.2), 5)


    def test_first_arrival_roundoff(self):

        for scale in (1e-12, 1.0, 1e6):
            with self.subTest(scale=scale):
                buffer = AdaptiveBuffer(0.4 * scale, initial_value=-1)
                buffer.add(0.2 * scale, 5)
                buffer.add(0.4 * scale, 7)
                self.assertEqual(buffer.get(0.5999999999 * scale), -1)
                self.assertEqual(buffer.get(0.6 * scale), 5)
                self.assertAlmostEqual(buffer.get(0.7 * scale), 6)


    def test_accumulated_roundoff_at_first_arrival(self):

        buffer = AdaptiveBuffer(10.0, initial_value=-1)
        time = 0.1
        for i in range(100):
            buffer.add(time, i)
            self.assertEqual(buffer.get(time), -1)
            time += 0.1

        self.assertEqual(buffer.get(time - 1e-10), -1)
        self.assertEqual(buffer.get(time), 0)


    def test_independently_computed_arrival(self):

        # The clock and the delay can be converted from different units.
        buffer = AdaptiveBuffer(110 * 1e-9, initial_value=-1)
        buffer.add(11.0, 5)
        self.assertEqual(buffer.get(11.0 + 109e-9), -1)
        self.assertEqual(buffer.get(np.nextafter(11.00000011, -np.inf)), 5)


    def test_short_delay_at_large_time(self):

        buffer = AdaptiveBuffer(1e-6, initial_value=-1)
        buffer.add(1e9, 5)
        self.assertEqual(buffer.get(1e9 + 0.5e-6), -1)
        self.assertEqual(buffer.get(1e9 + 1e-6), 5)


    def test_positive_delay_smaller_than_clock_resolution(self):

        start = 1e9
        buffer = AdaptiveBuffer(1e-9, initial_value=-1)
        buffer.add(start, 5)
        self.assertEqual(buffer.get(start), -1)
        self.assertEqual(buffer.get(np.nextafter(start, np.inf)), 5)

        immediate = AdaptiveBuffer(0, initial_value=-1)
        immediate.add(start, 5)
        self.assertEqual(immediate.get(start), 5)


    def test_get_too_large(self):

        d = 100

        buffer = AdaptiveBuffer(d)

        for i in range(10*d):

            buffer.add(i, i)

            #test buffer readout out of bounds (most recent value)
            self.assertEqual(buffer.get(100*d), i)


    def test_clear(self):

        d = 100

        buffer = AdaptiveBuffer(d)

        for i in range(10*d):

            buffer.add(i, i)

        buffer.clear()

        #test buffer clearing
        self.assertEqual(len(buffer.buffer_t), 0)
        self.assertEqual(len(buffer.buffer_v), 0)


# RUN TESTS LOCALLY ====================================================================

if __name__ == '__main__':
    unittest.main(verbosity=2)