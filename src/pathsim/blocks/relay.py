#########################################################################################
##
##                                  RELAY BLOCK
##                               (blocks/relay.py)
##
#########################################################################################

# IMPORTS ===============================================================================

import numpy as np

from ._block import Block
from ..utils.register import Register
from ..events._event import Event
from ..events.zerocrossing import ZeroCrossingUp, ZeroCrossingDown


# INTERNAL EVENTS =======================================================================

class _RunStart(Event):
    """Event that can only be detected at the start of a run, where the
    simulation buffers the events and detects them at the same time. A
    timestep detects them after the time has advanced, so this event
    does not take part in locating events during the run.
    """

    run_start = True

    def __init__(self, func_state, **kwargs):
        super().__init__(**kwargs)
        self.func_state = func_state
        self.initial_value = func_state()

    def buffer(self, t):
        self.initial_value = self.func_state()
        super().buffer(t)

    def detect(self, t):
        _, _t = self._history
        if t == _t and self.func_evt(t):
            return True, True, 1.0
        return False, False, 1.0


# MIXED SIGNAL BLOCKS ===================================================================

class Relay(Block):
    """Relay block with hysteresis (Schmitt trigger).
    
    Switches output between two values based on input crossing upper and lower 
    thresholds. The hysteresis prevents rapid switching when input is noisy.
    
    When input rises above `threshold_up`, output switches to `value_up`.
    When input falls below `threshold_down`, output switches to `value_down`.

    After initial events propagate at the start of a run, the state follows the
    input: `value_up` if it is at or above `threshold_up`, `value_down` if it is
    at or below `threshold_down`, and the current state (initially `value_down`) if the
    input is between the thresholds. Startup settling retains the state from
    the beginning of the run in that band, not a transient startup value.

    Examples
    --------
    Basic thermostat that turns heater on below 19°C, off above 21°C:
    
    .. code-block:: python
    
        from pathsim.blocks import Relay
        
        thermostat = Relay(
            threshold_up=21.0, 
            threshold_down=19.0,
            value_up=0.0, 
            value_down=1.0
            )

    Parameters
    ----------
    threshold_up : float
        threshold for transitioning to upper relay state `value_up` (default: 1.0)
    threshold_down : float
        threshold for transitioning to lower relay state `value_down` (default: 0.0)
    value_up : float
        value for upper relay state (default: 1.0)
    value_down : float
        value for lower relay state (default: 0.0)

    Attributes
    ----------
    events : list[ZeroCrossingUp, ZeroCrossingDown, Event]
        internal zero crossing events for relay state transitions and an
        event that sets the state from the input at the start of a run
    """

    input_port_labels = {"in":0}
    output_port_labels = {"out":0}

    #discontinuous switching characteristic -> no linear model
    linearizable = False

    def __init__(
        self, 
        threshold_up=1.0, 
        threshold_down=0.0, 
        value_up=1.0, 
        value_down=0.0
        ):
        super().__init__()

        # block params
        self.threshold_up = threshold_up 
        self.threshold_down = threshold_down 
        self.value_up = value_up 
        self.value_down = value_down 

        # internal event function factories
        def _check(val):
            return lambda t: self.inputs[0] - val
        def _set(val):
            def __set(t):
                self.outputs[0] = val
            return __set 

        # relay state at the start of a run, the input can already be past
        # a threshold there, which no zero crossing would detect
        def _start_value():
            if self.inputs[0] >= self.threshold_up:
                return self.value_up
            if self.inputs[0] <= self.threshold_down:
                return self.value_down
            return start_event.initial_value
        def _start_check(t):
            return _start_value() != self.outputs[0]
        def _start_set(t):
            self.outputs[0] = _start_value()

        start_event = _RunStart(
            func_state=lambda: self.outputs[0],
            func_evt=_start_check,
            func_act=_start_set
        )

        # internal events for transition detection
        self.events = [
            ZeroCrossingUp(
                func_evt=_check(self.threshold_up),
                func_act=_set(self.value_up)
                ),
            ZeroCrossingDown(
                func_evt=_check(self.threshold_down),
                func_act=_set(self.value_down)
                ),
            start_event,
            ]

        # start in the lower relay state
        self.outputs[0] = self.value_down


    def __len__(self):
        """This block has no direct passthrough"""
        return 0


    def reset(self):
        """Reset the block and return to the lower relay state.

        The base reset zeroes the outputs, which is not a relay state -- the
        output must land back on `value_down`, same as after construction.
        """
        super().reset()
        self.outputs[0] = self.value_down


    def update(self, t):
        """update system equation for fixed point loop, 
        here just setting the outputs
    
        Note
        ----
        No pasthrough, setting block outputs is done 
        by the internal events.
        
        Parameters
        ----------
        t : float
            evaluation time
        """
        pass
