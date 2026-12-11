#########################################################################################
##
##                             TIME DOMAIN DELAY BLOCK
##                                (blocks/delay.py)
##
#########################################################################################

# IMPORTS ===============================================================================

import numpy as np

from collections import deque

from ._block import Block

from ..utils.adaptivebuffer import AdaptiveBuffer
from ..events.schedule import Schedule
from ..utils.mutable import mutable


# BLOCKS ================================================================================

@mutable
class Delay(Block):
    """Delays the input signal by a time constant 'tau' in seconds.

    Supports two modes of operation:

    **Continuous mode** (default, ``sampling_period=None``):
    Uses an adaptive interpolating buffer for continuous-time delay.

    .. math::

        y(t) =
        \\begin{cases}
        x(t - \\tau) & , t \\geq \\tau \\\\
        y_0          & , t < \\tau
        \\end{cases}

    **Discrete mode** (``sampling_period`` provided):
    Uses a ring buffer with scheduled sampling events for N-sample delay,
    where ``N = round(tau / sampling_period)``.

    .. math::

        y[k] =
        \\begin{cases}
        x[k - N] & , k \\geq N \\\\
        y_0      & , k < N
        \\end{cases}

    In both modes, ``y_0`` is the initial value of the block.

    Note
    ----
    In continuous mode, the internal adaptive buffer uses interpolation for
    the evaluation. This is required to be compatible with variable step solvers.
    It has a drawback however. The order of the ode solver used will degrade
    when this block is used, due to the interpolation.


    Note
    ----
    This block supports vector input, meaning we can have multiple parallel
    delay paths through this block. The initial value then has one entry
    per delay path.


    Example
    -------
    Continuous-time delay:

    .. code-block:: python

        #5 time units delay
        D = Delay(tau=5)

        #5 time units delay, output 1.0 until the delayed input arrives
        D = Delay(tau=5, initial_value=1.0)

    Discrete-time N-sample delay (10 samples):

    .. code-block:: python

        D = Delay(tau=0.01, sampling_period=0.001)

    Parameters
    ----------
    tau : float
        delay time constant in seconds
    sampling_period : float, None
        sampling period for discrete mode, default is continuous mode
    initial_value : float, array
        initial value of the delay, which is the output before the
        delayed input arrives

    Attributes
    ----------
    _buffer : AdaptiveBuffer
        internal interpolatable adaptive rolling buffer (continuous mode)
    _ring : deque
        internal ring buffer for N-sample delay (discrete mode)
    """

    #time delay is not finite dimensional -> no linear model
    linearizable = False


    def __init__(self, tau=1e-3, sampling_period=None, initial_value=0.0):
        super().__init__()

        #time delay in seconds
        self.tau = tau

        #output before the delayed input arrives
        self.initial_value = initial_value

        #params for sampling
        self.sampling_period = sampling_period

        if sampling_period is None:

            #continuous mode: adaptive buffer with interpolation
            self._buffer = AdaptiveBuffer(self.tau, self.initial_value)

        else:

            #discrete mode: ring buffer with N-sample delay
            self._n = max(1, round(self.tau / self.sampling_period))
            self._ring = deque([self.initial_value] * self._n, maxlen=self._n + 1)

            #flag to indicate this is a timestep to sample
            self._sample_next_timestep = False

            #internal scheduled event for periodic sampling
            def _sample(t):
                #publish the delayed sample before evaluating the new input
                if len(self._ring) > self._n:
                    self._ring.popleft()
                self._sample_next_timestep = True

            self.events = [
                Schedule(
                    t_start=0,
                    t_period=sampling_period,
                    func_act=_sample
                    )
            ]


    def __len__(self):
        #no passthrough by definition
        return 0


    def set_solver(self, Solver, parent, **solver_args):
        """The delay has no integration engine. Its 'initial_value' is the
        output before the delayed input arrives and not an initial state,
        so this overrides 'Block.set_solver', which creates an engine for
        every block that has an 'initial_value'.
        """
        pass


    def reset(self):
        super().reset()

        if self.sampling_period is None:
            #clear the adaptive buffer
            self._buffer.clear()
        else:
            #clear the ring buffer
            self._ring.clear()
            self._ring.extend([self.initial_value] * self._n)


    def to_checkpoint(self, prefix, recordings=False):
        """Serialize Delay state including buffer data."""
        json_data, npz_data = super().to_checkpoint(prefix, recordings=recordings)

        json_data["sampling_period"] = self.sampling_period

        if self.sampling_period is None:
            #continuous mode: adaptive buffer
            npz_data.update(self._buffer.to_checkpoint(f"{prefix}/buffer"))
        else:
            #discrete mode: ring buffer
            samples = list(self._ring)
            if len(self.inputs) > 1:
                #pad scalar initial values and any narrower channel history
                samples = [np.pad(np.atleast_1d(u), (0, len(self.inputs) - np.size(u)))
                           for u in samples]
            npz_data[f"{prefix}/ring"] = np.array(samples)
            json_data["_sample_next_timestep"] = self._sample_next_timestep

        return json_data, npz_data


    def load_checkpoint(self, prefix, json_data, npz):
        """Restore Delay state including buffer data."""
        super().load_checkpoint(prefix, json_data, npz)

        if self.sampling_period is None:
            #continuous mode
            self._buffer.load_checkpoint(npz, f"{prefix}/buffer")
        else:
            #discrete mode
            ring_key = f"{prefix}/ring"
            if ring_key in npz:
                self._ring.clear()
                self._ring.extend(npz[ring_key].tolist())
            self._sample_next_timestep = json_data.get("_sample_next_timestep", False)


    def update(self, t):
        """Evaluation of the buffer at different times
        via interpolation (continuous) or ring buffer lookup (discrete).

        Parameters
        ----------
        t : float
            evaluation time
        """

        if self.sampling_period is None:
            #continuous mode: retrieve value from buffer
            y = self._buffer.get(t)
            self.outputs.update_from_array(y)
        else:
            #discrete mode: output the oldest value in the ring buffer
            self.outputs.update_from_array(self._ring[0])


    def sample(self, t, dt):
        """Sample input values and time of sampling
        and add them to the buffer.

        Parameters
        ----------
        t : float
            evaluation time for sampling
        dt : float
            integration timestep
        """

        if self.sampling_period is None:
            #continuous mode: add new value to buffer
            self._buffer.add(t, self.inputs.to_array())
        else:
            #discrete mode: only sample on scheduled events
            if self._sample_next_timestep:
                u = self.inputs[0] if len(self.inputs) == 1 else self.inputs.to_array()
                self._ring.append(u)
                self._sample_next_timestep = False
