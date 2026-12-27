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
                expected = y0 if i <= d else (i-d) * np.ones_like(y0)
                np.testing.assert_array_equal(buffer.get(i), expected)

            #clearing restores the initial value
            buffer.clear()
            np.testing.assert_array_equal(buffer.get(5*d), y0)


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