########################################################################################
##
##                                  TESTS FOR
##                               'utils/icons.py'
##
########################################################################################

# IMPORTS ==============================================================================

import unittest
import xml.etree.ElementTree as ET

from pathlib import Path

import pathsim
import pathsim.blocks
import pathsim.events

from pathsim.blocks._block import Block
from pathsim.events._event import Event


# TESTS ================================================================================

class TestShippedIcons(unittest.TestCase):
    """
    Test the icons that pathsim ships for its blocks and events
    """

    def test_shipped_icons(self):
        """every shipped icon is valid SVG in the shared geometry and belongs to a block or an event"""

        classes = {
            name: obj
            for module in (pathsim.blocks, pathsim.events)
            for name, obj in vars(module).items()
            if isinstance(obj, type) and issubclass(obj, (Block, Event))
            }
        classes.update(Subsystem=pathsim.Subsystem, Interface=pathsim.Interface)

        icons = sorted((Path(pathsim.__file__).parent / "icons").glob("*.svg"))
        self.assertGreater(len(icons), 0)

        for path in icons:
            with self.subTest(icon=path.stem):
                root = ET.fromstring(path.read_text(encoding="utf-8"))
                self.assertEqual(root.get("viewBox"), "0 0 96 64")
                self.assertFalse([e for e in root.iter() if e.tag.endswith("script")])
                self.assertIn(path.stem, classes)
                self.assertIsNotNone(classes[path.stem].icon())


# RUN TESTS LOCALLY ====================================================================

if __name__ == '__main__':
    unittest.main(verbosity=2)
