#########################################################################################
##
##                     CONVERGENCE TRACKING AND DIAGNOSTICS
##                            (utils/diagnostics.py)
##
##         Convergence tracker classes for the simulation solver loops
##         and optional per-timestep diagnostics snapshot.
##
#########################################################################################

# IMPORTS ===============================================================================

import numpy as np

from collections import deque
from dataclasses import dataclass, field

from .._constants import CNV_RATE_WINDOW


# HELPERS ===============================================================================

def _slowest(rates):
    """Object with the largest observed contraction rate.

    Parameters
    ----------
    rates : dict
        object -> float, observed contraction rates

    Returns
    -------
    object or None
        slowest object, None if no rate is known
    """
    known = {obj: rate for obj, rate in rates.items() if not np.isnan(rate)}
    if not known:
        return None
    return max(known, key=known.get)


def _residual_lines(errors, rates, label_fn):
    """Lines with the residual and the observed contraction rate per object,
    and the object with the slowest contraction.

    Parameters
    ----------
    errors : dict
        object -> float, residuals
    rates : dict
        object -> float, observed contraction rates
    label_fn : callable
        obj -> str, produces a human-readable label

    Returns
    -------
    list[str]
        formatted lines like "Integrator: 1.23e-04 (rate 0.981)"
    """
    lines = [
        f"{label_fn(obj)}: {err:.2e} (rate {rates.get(obj, np.nan):.3f})"
        for obj, err in errors.items()
        ]
    slowest = _slowest(rates)
    if slowest is not None:
        lines.append(f"slowest contraction: {label_fn(slowest)}")
    return lines


# CONVERGENCE TRACKER ===================================================================

class ConvergenceTracker:
    """Tracks per-object scalar errors and convergence for fixed-point loops.

    Used by the algebraic loop solver (keyed by ConnectionBooster) and
    the implicit ODE solver (keyed by Block).

    The errors of the last 'CNV_RATE_WINDOW' iterations of a solve are kept,
    so the observed contraction rate of every object is known when the solve
    fails, without any extra evaluation.

    Attributes
    ----------
    errors : dict
        object -> float, per-object error from most recent iteration
    history : deque[dict]
        per-object errors of the previous iterations of the current solve,
        at most 'CNV_RATE_WINDOW'
    max_error : float
        maximum error across all objects in current iteration
    iterations : int
        number of iterations taken
    """

    __slots__ = ('errors', 'history', 'max_error', 'iterations')

    def __init__(self):
        self.errors = {}
        self.history = deque(maxlen=CNV_RATE_WINDOW)
        self.max_error = 0.0
        self.iterations = 0


    def reset(self):
        """Clear all state, called at the start of every solve."""
        self.errors = {}
        self.history.clear()
        self.max_error = 0.0
        self.iterations = 0


    def begin_iteration(self):
        """Move the errors of the previous iteration into the history and
        reset the per-iteration state before sweeping objects."""
        if self.errors:
            self.history.append(self.errors)
            self.errors = {}
        self.max_error = 0.0


    def record(self, obj, error):
        """Record a single object's error and update the running max."""
        self.errors[obj] = error
        if error > self.max_error:
            self.max_error = error


    def converged(self, tolerance):
        """Check if max error is within tolerance."""
        return self.max_error <= tolerance


    def unconverged(self, tolerance):
        """Objects whose error of the most recent iteration is not within
        tolerance.

        Parameters
        ----------
        tolerance : float
            tolerance of the errors, as for 'converged'

        Returns
        -------
        list
            objects that did not converge
        """
        return [obj for obj, err in self.errors.items() if err > tolerance]


    def rates(self):
        """Observed contraction rate of every object, the geometric mean of the
        ratio of successive errors over the iterations in the history.

        It is a ratio of errors, so it does not depend on their scale. A rate
        at or above 1 means that the error of the object does not decrease.

        Returns
        -------
        dict
            object -> float, 'nan' without an error in the history to compare
        """
        if not self.history:
            return {obj: np.nan for obj in self.errors}

        first, steps = self.history[0], len(self.history)
        with np.errstate(divide="ignore", invalid="ignore"):
            return {
                obj: float((np.float64(err) / first.get(obj, np.nan)) ** (1.0 / steps))
                for obj, err in self.errors.items()
                }


    def details(self, label_fn):
        """Format per-object error breakdown with the observed contraction
        rates for error messages.

        Parameters
        ----------
        label_fn : callable
            obj -> str, produces a human-readable label

        Returns
        -------
        list[str]
            formatted lines like "  Integrator: 1.23e-04 (rate 0.981)",
            and the object with the slowest contraction
        """
        return [f"  {line}" for line in _residual_lines(self.errors, self.rates(), label_fn)]


# STEP TRACKER ==========================================================================

class StepTracker:
    """Tracks per-block adaptive step results.

    Used by the adaptive error control loop. Each block produces a tuple
    (success, err_norm, scale) and this tracker aggregates them.

    Attributes
    ----------
    errors : dict
        block -> (success, err_norm, scale) from most recent step
    success : bool
        AND of all block successes
    max_error : float
        maximum error norm across all blocks
    min_scale : float | None
        minimum scale factor (None if no block provides one)
    """

    __slots__ = ('errors', 'success', 'max_error', 'min_scale')

    def __init__(self):
        self.errors = {}
        self.success = True
        self.max_error = 0.0
        self.min_scale = None


    def reset(self):
        """Clear state for a new step."""
        self.errors.clear()
        self.success = True
        self.max_error = 0.0
        self.min_scale = None


    def record(self, block, success, err_norm, scale):
        """Record a single block's step result."""
        self.errors[block] = (success, err_norm, scale)
        if not success:
            self.success = False
        if err_norm > self.max_error:
            self.max_error = err_norm
        if scale is not None:
            if self.min_scale is None or scale < self.min_scale:
                self.min_scale = scale


    @property
    def scale(self):
        """Effective scale factor (1.0 when no block provides one)."""
        return self.min_scale if self.min_scale is not None else 1.0


# DIAGNOSTICS SNAPSHOT ==================================================================

@dataclass
class Diagnostics:
    """Per-timestep convergence diagnostics snapshot.

    Populated by the simulation engine after each successful timestep
    from the three convergence trackers, and when a fixed-point iteration
    fails with an error. Provides read-only accessors for the worst
    offending block or connection.

    Attributes
    ----------
    time : float
        simulation time
    loop_residuals : dict
        per-booster algebraic loop residuals (booster -> residual)
    loop_rates : dict
        per-booster observed contraction rate of the algebraic loop solve
        (booster -> rate), see 'ConvergenceTracker.rates'
    loop_iterations : int
        number of algebraic loop iterations taken
    solve_residuals : dict
        per-block implicit solver residuals (block -> residual)
    solve_rates : dict
        per-block observed contraction rate of the implicit solve
        (block -> rate), see 'ConvergenceTracker.rates'
    solve_iterations : int
        number of implicit solver iterations taken
    step_errors : dict
        per-block adaptive step data (block -> (success, err_norm, scale))
    analysis : list[ConvergenceAnalysis]
        linearized analysis of the fixed-point iteration that failed with an
        error, see 'optim.convergence'
    """
    time: float = 0.0
    loop_residuals: dict = field(default_factory=dict)
    loop_rates: dict = field(default_factory=dict)
    loop_iterations: int = 0
    solve_residuals: dict = field(default_factory=dict)
    solve_rates: dict = field(default_factory=dict)
    solve_iterations: int = 0
    step_errors: dict = field(default_factory=dict)
    analysis: list = field(default_factory=list)


    @staticmethod
    def _label(obj):
        """Human-readable label for a block or booster."""
        if hasattr(obj, 'connection'):
            return str(obj.connection)
        return obj.__class__.__name__


    def worst_block(self):
        """Block with the highest residual across solve and step errors.

        Returns
        -------
        tuple[str, float] or None
            (label, error) or None if no data
        """
        worst, worst_err = None, -1.0

        for obj, err in self.solve_residuals.items():
            if err > worst_err:
                worst, worst_err = obj, err

        for obj, (_, err_norm, _) in self.step_errors.items():
            if err_norm > worst_err:
                worst, worst_err = obj, err_norm

        if worst is None:
            return None
        return self._label(worst), worst_err


    def worst_booster(self):
        """Connection booster with the highest algebraic loop residual.

        Returns
        -------
        tuple[str, float] or None
            (label, residual) or None if no data
        """
        if not self.loop_residuals:
            return None

        worst = max(self.loop_residuals, key=self.loop_residuals.get)
        return self._label(worst), self.loop_residuals[worst]


    def summary(self):
        """Formatted summary of this diagnostics snapshot.

        Returns
        -------
        str
            human-readable diagnostics summary
        """
        lines = [f"Diagnostics at t = {self.time:.6f}"]

        if self.step_errors:
            lines.append(f"\n  Adaptive step errors:")
            for obj, (suc, err, scl) in self.step_errors.items():
                status = "OK" if suc else "FAIL"
                scl_str = f"{scl:.3f}" if scl is not None else "N/A"
                lines.append(f"    {status}  {self._label(obj)}: err={err:.2e}, scale={scl_str}")

        if self.solve_residuals:
            lines.append(f"\n  Implicit solver residuals ({self.solve_iterations} iterations):")
            for line in _residual_lines(self.solve_residuals, self.solve_rates, self._label):
                lines.append(f"    {line}")

        if self.loop_residuals:
            lines.append(f"\n  Algebraic loop residuals ({self.loop_iterations} iterations):")
            for line in _residual_lines(self.loop_residuals, self.loop_rates, self._label):
                lines.append(f"    {line}")

        for analysis in self.analysis:
            lines.append("\n" + analysis.summary())

        return "\n".join(lines)
