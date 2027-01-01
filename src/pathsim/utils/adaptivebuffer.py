
########################################################################################
##
##                         ADAPTIV BUFFER CLASS DEFINITION 
##                            (utils/adaptivebuffer.py)
##
##                                Milan Rother 2024
##
########################################################################################

# IMPORTS ==============================================================================

import numpy as np

from sys import float_info
from collections import deque
from bisect import bisect_left


# HELPER CLASS =========================================================================

class AdaptiveBuffer:
    """A class that manages an adaptive buffer for delay modeling which is primarily 
    used in the pathsim 'Delay' block but might have future applications aswell.

    It implements a linear interpolation for arbitrary time lookup.
    
    Parameters
    ----------
    delay : float
        time delay in seconds
    initial_value : float, array
        value of the buffer for lookup times before the first datapoint

    Attributes
    ----------
    buffer_t : deque
        deque that collects the time data for buffering
    buffer_v : deque
        deque that collects the value data for buffering
    ns : int
        safety for buffer truncation
    """

    def __init__(self, delay, initial_value=0.0):

        #the buffer uses a double ended queue
        self.delay = delay
        self.initial_value = initial_value
        self.buffer_t = deque()
        self.buffer_v = deque()
        
        #safety for buffer truncation
        self.ns = 5


    def __len__(self):
        return len(self.buffer_t)


    def add(self, t, value):
        """adding a new datapoint to the buffer

        Parameters
        ----------
        t : float
            time to add
        value : float, int, complex
            numerical value to add
        """

        #add the time-value tuple
        self.buffer_t.append(t)
        self.buffer_v.append(value)
        
        #remove values after safety from buffer -> enable interpolation
        if len(self.buffer_t) > self.ns:
            while t - self.buffer_t[self.ns] > self.delay:
                self.buffer_t.popleft()
                self.buffer_v.popleft()


    def interp(self, t):
        """interpolate buffer at defined lookup time
    
        Parameters
        ----------
        t : float
            time for interpolation

        Returns
        -------
        out : float, array
            interpolated value
        """

        #empty or before the first sample -> return initial value
        if not self.buffer_t or t < self.buffer_t[0]:
            return self.initial_value
        if t == self.buffer_t[0]:
            return self.buffer_v[0]
        
        #requested time too large -> return last value
        if t >= self.buffer_t[-1]:
            return self.buffer_v[-1]

        #find buffer index for requested time
        i = bisect_left(self.buffer_t, t)
        t0, t1 = self.buffer_t[i], self.buffer_t[i-1]
        y0, y1 = self.buffer_v[i], self.buffer_v[i-1]
    
        #linear interpolation
        return y0 + (y1 - y0) * (t - t0) / (t1 - t0)


    def get(self, t):
        """lookup datapoint from buffer with 
        delay at `t_lookup = t - delay`
    
        Parameters
        ----------
        t : float
            time for lookup with delay
        """
        if not self.buffer_t:
            return self.initial_value

        first_time = self.buffer_t[0]
        # A positive delay can round away entirely on a large clock.
        if t <= first_time and self.delay > 0:
            return self.initial_value

        arrival = first_time + self.delay
        if t <= arrival:
            # Repeated steps can fall short of first_time + delay (e.g.
            # 0.6 vs 0.2 + 0.4). Budget one rounding error per stored step
            # plus the addition, capped relative to the delay for large clocks.
            scale = max(abs(first_time), abs(arrival), self.delay)
            roundoff = (len(self.buffer_t) + 1) * float_info.epsilon * scale
            tolerance = min(roundoff, 4 * float_info.epsilon ** 0.5 * self.delay)
            if arrival - t > tolerance:
                return self.initial_value
            return self.buffer_v[0]

        # Subtracting the delay can also round below the first timestamp.
        return self.interp(max(first_time, t - self.delay))


    def clear(self):
        """clear the buffer, lookups return the initial value again"""
        self.buffer_t.clear()
        self.buffer_v.clear()


    def to_checkpoint(self, prefix):
        """Serialize buffer state for checkpointing.

        Parameters
        ----------
        prefix : str
            NPZ key prefix

        Returns
        -------
        npz_data : dict
            numpy arrays keyed by path
        """
        npz_data = {}
        if self.buffer_t:
            npz_data[f"{prefix}/buffer_t"] = np.array(list(self.buffer_t))
            npz_data[f"{prefix}/buffer_v"] = np.array(list(self.buffer_v))
        return npz_data


    def load_checkpoint(self, npz, prefix):
        """Restore buffer state from checkpoint.

        Parameters
        ----------
        npz : dict-like
            numpy arrays from checkpoint NPZ
        prefix : str
            NPZ key prefix
        """
        self.clear()
        t_key = f"{prefix}/buffer_t"
        v_key = f"{prefix}/buffer_v"
        if t_key in npz and v_key in npz:
            times = npz[t_key]
            values = npz[v_key]
            for t, v in zip(times, values):
                self.buffer_t.append(float(t))
                self.buffer_v.append(v)
