########################################################################################
##
##                                  TESTS FOR 
##                             'blocks.filters.py'
##
########################################################################################

# IMPORTS ==============================================================================

import unittest
import numpy as np

from pathsim.blocks.filters import (
    ButterworthLowpassFilter,
    ButterworthHighpassFilter,
    ButterworthBandpassFilter,
    AllpassFilter
    )

# TESTS ================================================================================

class TestButterworthLowpassFilter(unittest.TestCase):
    """
    Test the implementation of the base 'ButterworthLowpassFilter' class
    """

    def test_init(self):

        flt = ButterworthLowpassFilter(Fc=100, n=2)

        self.assertEqual(flt.A.shape, (2, 2))


class TestButterworthHighpassFilter(unittest.TestCase):
    """
    Test the implementation of the base 'ButterworthHighpassFilter' class
    """

    def test_init(self):

        flt = ButterworthHighpassFilter(Fc=100, n=2)

        self.assertEqual(flt.A.shape, (2, 2))


class TestButterworthBandpassFilter(unittest.TestCase):
    """
    Test the implementation of the base 'ButterworthBandpassFilter' class
    """

    def test_init(self):

        flt = ButterworthBandpassFilter(Fc=[10, 100], n=4)
        
        self.assertEqual(flt.A.shape, (8, 8))

        with self.assertRaises(ValueError):
            flt = ButterworthBandpassFilter(Fc=[100], n=4)


class TestAllpassFilter(unittest.TestCase):
    """
    Test the implementation of the base 'AllpassFilter' class
    """

    def test_init(self):

        flt = AllpassFilter(fs=200)
        
        self.assertEqual(flt.A.shape, (1, 1))

    def test_transfer_function(self):
        """statespace model against H(s) = ((w_s - s)/(s + w_s))^n"""

        fs = 200
        w_s = 2*np.pi*fs

        for n in [1, 2, 3]:
            flt = AllpassFilter(fs=fs, n=n)
            for f in [0, 0.1*fs, fs, 10*fs]:
                s = 2j*np.pi*f
                H = flt.C @ np.linalg.solve(s*np.eye(n) - flt.A, flt.B) + flt.D
                self.assertAlmostEqual(H.item(), ((w_s - s)/(s + w_s))**n, places=10)

        #unity gain at DC and -90 deg phase shift at fs
        flt = AllpassFilter(fs=fs)
        H = lambda s: (flt.C @ np.linalg.solve(s*np.eye(1) - flt.A, flt.B) + flt.D).item()
        self.assertAlmostEqual(H(0), 1.0, places=12)
        self.assertAlmostEqual(np.angle(H(1j*w_s), deg=True), -90.0, places=10)

        



# RUN TESTS LOCALLY ====================================================================

if __name__ == '__main__':
    unittest.main(verbosity=2)