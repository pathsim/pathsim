########################################################################################
##
##                                     TESTS FOR 
##                                 'optim/booster.py'
##
########################################################################################

# IMPORTS ==============================================================================

import unittest

from pathsim import Connection
from pathsim.blocks import Amplifier
from pathsim.optim.booster import ConnectionBooster


# TESTS ================================================================================

class TestConnectionBooster(unittest.TestCase):
    """
    Tests for the 'ConnectionBooster' class.
    """

    def test_bool_follows_connection(self):
        con = Connection(Amplifier(), Amplifier())
        cb = ConnectionBooster(con)

        self.assertTrue(cb)

        con.off()
        self.assertFalse(cb)

        con.on()
        self.assertTrue(cb)


# RUN TESTS LOCALLY ====================================================================

if __name__ == '__main__':
    unittest.main(verbosity=2)
