##################################################################################
##
##                  GLOBAL CONSTANTS AND TOLERANCES FOR PATHSIM
##                               (_constants.py)
##
##################################################################################

# global floating point tolerance ------------------------------------------------

TOLERANCE = 1e-16


# simulation default constants ---------------------------------------------------

SIM_TIMESTEP = 0.01         # transient simulation timestep (initial) 
SIM_TIMESTEP_MIN = 1e-16    # min allowed transient timestep
SIM_TIMESTEP_MAX =  None    # max allowed transient timestep
SIM_TOLERANCE_FPI = 1e-10       # absolute tolerance for optimizer / alg. loop solver
SIM_TOLERANCE_FPI_REL = 1e-10   # relative tolerance for optimizer / alg. loop solver
SIM_ITERATIONS_MAX = 200    # max number of optimizer / alg. loop solver iterations


# solver default constants -------------------------------------------------------

SOL_TOLERANCE_LTE_ABS = 1e-8   # absolute local truncation error (adaptive solvers)
SOL_TOLERANCE_LTE_REL = 1e-4   # relative local truncation error (adaptive solvers)
SOL_TOLERANCE_FPI = 1e-9       # absolute tolerance for optimizer convergence (implicit solvers)
SOL_TOLERANCE_FPI_REL = 1e-9   # relative tolerance for optimizer convergence (implicit solvers)
SOL_ITERATIONS_MAX = 200       # max number of optimizer iterations (for standalone implicit solvers)
SOL_SCALE_MIN = 0.1            # min allowed timestep rescale factor (adaptive solvers)
SOL_SCALE_MAX = 10             # max allowed timestep rescale factor (adaptive solvers)
SOL_BETA = 0.9                 # safety for timestep control (adaptive solvers)


# optimizer default constants ----------------------------------------------------

OPT_RESTART = False    # enable restart of anderson acceleration
OPT_HISTORY = 4        # max history length for anderson acceleration


# convergence analysis default constants -----------------------------------------

CNV_RATE_WINDOW = 2 * OPT_HISTORY   # iterations of the observed contraction rate (two anderson histories)
CNV_EIGENVALUES = 6                 # eigenvalues of largest magnitude from the arnoldi iteration (scipy default)

# relative accuracy of these eigenvalues. A chain of 10000 identical blocks, whose
# largest eigenvalues are 2e-7 apart, does not converge in 20000 restarts at 1e-8 and
# takes 66k products (19 s) with a radius error of 3e-10 at 1e-6. A chain of 10000
# blocks with random coefficients converges at every accuracy in less than 700 products.
CNV_EIGENVALUE_TOL = 1e-6

# restarts of the arnoldi iteration, about 14 products each. The random chain above
# needs less than 100. A non-normal chain of 10000 unknowns (diagonal 0.5 + 0.4 r,
# subdiagonal 0.4) does not converge in 1.4 million products (154 s), with this
# limit it stops after 14000 products (1.6 s) with the eigenvalues converged until then
CNV_EIGENVALUE_MAXITER = 1000

CNV_SUMMARY_ENTRIES = 10   # largest entries per list in the summary of an analysis


# event default constants --------------------------------------------------------

EVT_TOLERANCE = 1e-4   # tolerance for event detection (zero-crossing, condition)


# logging default constants ------------------------------------------------------

LOG_ENABLE = True        # logging is enabled by default  
LOG_MIN_INTERVAL = 1.0   # logging interval in seconds for progress, etc.
LOG_UPDATE_EVERY = 0.2   # logging update milestone every 0.2 -> every 20%


# colors for visualization -------------------------------------------------------

COLOR_RED = "#e41a1c"
COLOR_BLUE = "#377eb8"
COLOR_GREEN = "#4daf4a"
COLOR_PURPLE = "#984ea3"
COLOR_ORANGE = "#ff7f00"
COLORS_ALL = [
	COLOR_RED, 
	COLOR_BLUE, 
	COLOR_GREEN, 
	COLOR_PURPLE, 
	COLOR_ORANGE
	]
