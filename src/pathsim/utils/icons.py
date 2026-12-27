#########################################################################################
##
##                          Icons of Blocks and Events
##                            (pathsim/utils/icons.py)
##
#########################################################################################

# IMPORTS ===============================================================================

import sys

from pathlib import Path
from functools import lru_cache


# FUNCTIONS =============================================================================

@lru_cache()
def icon(cls):
    """SVG icon of a block or event class for graphical editors such as PathView.

    The icon is read from 'icons/<ClassName>.svg' in the top level package
    that defines the class, so toolboxes ship icons for their blocks and
    events by placing them in their own 'icons' directory. Subclasses dont
    inherit the icon of their parent class.

    Icons use a '0 0 96 64' viewBox and draw with 'currentColor', so the
    editor sets their color.

    Parameters
    ----------
    cls : type
        block or event class

    Returns
    -------
    icon : str | None
        SVG markup of the icon, 'None' if the package has no icon for the class
    """
    package = sys.modules.get(cls.__module__.split(".")[0])
    path = getattr(package, "__file__", None)
    if path is None:
        return None
    icon_file = Path(path).parent / "icons" / f"{cls.__name__}.svg"
    if not icon_file.is_file():
        return None
    return icon_file.read_text(encoding="utf-8")
