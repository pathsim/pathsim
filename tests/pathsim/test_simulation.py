########################################################################################
##
##                                  TESTS FOR 
##                               'simulation.py'
##
##                              Milan Rother 2024
##
########################################################################################

# IMPORTS ==============================================================================

import unittest
import numpy as np

from itertools import islice

from pathsim.simulation import Simulation

#for testing
from pathsim.blocks._block import Block
from pathsim.connection import Connection

#modules from pathsim for test case
from pathsim.blocks import (
    Integrator,
    Amplifier,
    Scope,
    Adder,
    Function,
    Constant,
    ODE,
    )

from pathsim._constants import (
    SIM_TIMESTEP,
    SIM_TIMESTEP_MIN,
    SIM_TIMESTEP_MAX,
    SIM_TOLERANCE_FPI,
    SIM_TOLERANCE_FPI_REL,
    SIM_ITERATIONS_MAX,
    SOL_TOLERANCE_LTE_ABS
    )

from pathsim.blocks import Source, Relay, Counter
from pathsim.events.schedule import Schedule
from pathsim.events._event import Event
from pathsim.exceptions import StopSimulation, TimestepError
from pathsim.events import ZeroCrossing
from pathsim.blocks import WhiteNoise, Spectrum
from pathsim.solvers import RKDP54, EUF, EUB, RK4, BDF2, BDF3, GEAR32, GEAR52A, DIRK3, ESDIRK32, ESDIRK43, ESDIRK54, RKCK54


# TESTS ================================================================================

class TestSimulation(unittest.TestCase):
    """
    Test the implementation of the 'Simulation' class

    only very minimal functonality
    """

    def test_algebraic_loop_downstream_chain(self):
        """Evaluate acyclic descendants of a converged algebraic loop."""
        a = Function(lambda b: 0.5 * b + 1)
        b = Function(lambda a: 0.5 * a)
        c = Function(lambda a: a + 10)
        d = Function(lambda c: 2 * c)
        simulation = Simulation(
            blocks=[d, c, b, a],
            connections=[
                Connection(a, b), Connection(b, a),
                Connection(a, c), Connection(c, d),
            ],
            log=False,
        )
        simulation.run(0.01)

        self.assertAlmostEqual(a.outputs[0], 4 / 3)
        self.assertAlmostEqual(b.outputs[0], 2 / 3)
        self.assertAlmostEqual(c.outputs[0], 4 / 3 + 10)
        self.assertAlmostEqual(d.outputs[0], 2 * (4 / 3 + 10))


    def test_algebraic_loop_downstream_merge(self):
        """Propagate both branches before evaluating their merged output."""
        a = Function(lambda a: 0.5 * a + 1)
        short = Function(lambda a: a + 10)
        long = Function(lambda a: 3 * a)
        end = Function(lambda value: value + 20)
        merge = Adder()
        simulation = Simulation(
            blocks=[merge, end, long, short, a],
            connections=[
                Connection(a, a), Connection(a, short), Connection(a, long),
                Connection(long, end),
                Connection(short, merge[0]), Connection(end, merge[1]),
            ],
            log=False,
        )
        simulation.run(0.01)

        self.assertAlmostEqual(a.outputs[0], 2)
        self.assertAlmostEqual(short.outputs[0], 12)
        self.assertAlmostEqual(end.outputs[0], 26)
        self.assertAlmostEqual(merge.outputs[0], 38)


    def test_connected_algebraic_loops_with_downstream_blocks(self):
        """Evaluate a second feedback loop after its upstream loop and bridge."""
        a = Function(lambda b: 0.5 * b + 1)
        b = Function(lambda a: 0.5 * a)
        bridge = Function(lambda a: a)
        c = Function(lambda upstream, d: upstream + 0.5 * d)
        d = Function(lambda c: 0.5 * c)
        tail = Function(lambda c: c + 10)
        simulation = Simulation(
            blocks=[tail, d, c, bridge, b, a],
            connections=[
                Connection(a, b), Connection(b, a), Connection(a, bridge),
                Connection(bridge, c[0]), Connection(c, d), Connection(d, c[1]),
                Connection(c, tail),
            ],
            log=False,
        )
        simulation.run(0.01)

        self.assertAlmostEqual(a.outputs[0], 4 / 3)
        self.assertAlmostEqual(bridge.outputs[0], 4 / 3)
        self.assertAlmostEqual(c.outputs[0], 16 / 9)
        self.assertAlmostEqual(d.outputs[0], 8 / 9)
        self.assertAlmostEqual(tail.outputs[0], 16 / 9 + 10)


    def test_init_default(self):

        #test default initialization
        Sim = Simulation(log=False)
        self.assertEqual(Sim.blocks, [])
        self.assertEqual(Sim.connections, [])
        self.assertEqual(Sim.events, [])
        self.assertEqual(Sim.dt, SIM_TIMESTEP)
        self.assertEqual(Sim.dt_min, SIM_TIMESTEP_MIN)
        self.assertEqual(Sim.dt_max, SIM_TIMESTEP_MAX)
        self.assertEqual(str(Sim.Solver()), "SSPRK22")
        self.assertEqual(Sim.solver_kwargs["tolerance_fpi"], SIM_TOLERANCE_FPI)
        self.assertEqual(Sim.iterations_max, SIM_ITERATIONS_MAX)
        self.assertFalse(Sim.log)


    def test_init_sepecific(self):

        #test specific initialization
        B1, B2, B3 = Block(), Block(), Block()
        C1 = Connection(B1, B2)
        C2 = Connection(B2, B3)
        C3 = Connection(B3, B1)
        Sim = Simulation(
            blocks=[B1, B2, B3], 
            connections=[C1, C2, C3], 
            dt=0.02, 
            dt_min=0.001, 
            dt_max=0.1, 
            tolerance_fpi=1e-9, 
            tolerance_lte_rel=1e-4, 
            tolerance_lte_abs=1e-6, 
            iterations_max=100, 
            log=False
            )
        self.assertEqual(len(Sim.blocks), 3)
        self.assertEqual(len(Sim.connections), 3)
        self.assertEqual(Sim.dt, 0.02)
        self.assertEqual(Sim.dt_min, 0.001)
        self.assertEqual(Sim.dt_max, 0.1)
        self.assertEqual(Sim.solver_kwargs, {
            "tolerance_fpi":1e-9, "tolerance_fpi_rel":SIM_TOLERANCE_FPI_REL,
            "tolerance_lte_rel":1e-4, "tolerance_lte_abs":1e-6
            })
        self.assertEqual(Sim.iterations_max, 100)

        #test specific initialization with connection override
        B1, B2, B3 = Block(), Block(), Block()
        C1 = Connection(B1, B2)
        C2 = Connection(B2, B3)
        C3 = Connection(B3, B2) # <-- overrides B2
        with self.assertRaises(ValueError):
            Sim = Simulation(
                blocks=[B1, B2, B3], 
                connections=[C1, C2, C3],
                log=False
                )


    def test_contains(self):

        B1, B2, B3 = Block(), Block(), Block()
        C1 = Connection(B1, B2)
        C2 = Connection(B2, B3)
        C3 = Connection(B3, B1)
        Sim = Simulation(
            blocks=[B1, B2, B3], 
            connections=[C1, C3],
            log=False
            )

        self.assertTrue(B1 in Sim)
        self.assertTrue(B2 in Sim)
        self.assertTrue(B3 in Sim)

        self.assertTrue(C1 in Sim)
        self.assertTrue(C2 not in Sim)
        self.assertTrue(C3 in Sim)


    def test_add_block(self):
        
        Sim = Simulation(log=False)

        self.assertEqual(Sim.blocks, [])

        #test adding a block
        B1 = Block()
        Sim.add_block(B1)
        self.assertEqual(Sim.blocks, [B1])

        #test adding the same block again
        with self.assertRaises(ValueError):
            Sim.add_block(B1)


    def test_add_connection(self): 

        B1, B2, B3 = Block(), Block(), Block()
        C1 = Connection(B1, B2)

        Sim = Simulation(
            blocks=[B1, B2, B3], 
            connections=[C1],
            log=False
            )

        self.assertEqual(Sim.connections, [C1])

        #test adding a connection
        C2 = Connection(B2, B3)
        Sim.add_connection(C2)
        self.assertEqual(Sim.connections, [C1, C2])

        #test adding the same connection again
        with self.assertRaises(ValueError):
            Sim.add_connection(C2)
        self.assertEqual(Sim.connections, [C1, C2])


    def test_set_solver(self): 

        from pathsim.solvers import SSPRK22, RKCK54
        

        B1, B2 = Block(), Block()
        I1, I2 = Integrator(), Integrator()
        C1 = Connection(B1, B2)

        #check no solvers yet
        self.assertEqual(I1.engine, None)
        self.assertEqual(I2.engine, None)
        self.assertEqual(B1.engine, None)
        self.assertEqual(B2.engine, None)

        Sim = Simulation(
            blocks=[B1, B2, I1, I2], 
            connections=[C1],
            log=False
            )

        #check solvers initialized correctly
        self.assertTrue(isinstance(I1.engine, SSPRK22))
        self.assertTrue(isinstance(I2.engine, SSPRK22))
        self.assertEqual(B1.engine, None)
        self.assertEqual(B2.engine, None)

        Sim._set_solver(RKCK54)

        #check solvers are correctly updated
        self.assertTrue(isinstance(I1.engine, RKCK54))
        self.assertTrue(isinstance(I2.engine, RKCK54))
        self.assertEqual(B1.engine, None)
        self.assertEqual(B2.engine, None)


    def test_size(self):    

        #test 3 alg. blocks
        B1, B2, B3 = Block(), Block(), Block()
        C1 = Connection(B1, B2)
        C2 = Connection(B2, B3)
        C3 = Connection(B3, B1)
        Sim = Simulation(
            blocks=[B1, B2, B3], 
            connections=[C1, C2, C3],
            log=False
            )  

        n, nx = Sim.size
        self.assertEqual(n, 3)
        self.assertEqual(nx, 0)

        #test 1 dyn, 1 alg block
        B1, B2 = Block(), Integrator()
        C1 = Connection(B1, B2)
        Sim = Simulation(
            blocks=[B1, B2], 
            connections=[C1],
            log=False
            )  

        n, nx = Sim.size
        self.assertEqual(n, 2)
        self.assertEqual(nx, 1)


    def test_update(self): 

        B1, B2, B3 = Block(), Block(), Block()
        C1 = Connection(B1, B2)
        C2 = Connection(B2, B3)
        C3 = Connection(B3, B1)
        Sim = Simulation(
            blocks=[B1, B2, B3], 
            connections=[C1, C2, C3],
            log=False
            )   

        Sim._update(1)


    def test_step(self): 

        B1, B2, B3 = Block(), Block(), Block()
        C1 = Connection(B1, B2)
        C2 = Connection(B2, B3)
        C3 = Connection(B3, B1)
        Sim = Simulation(
            blocks=[B1, B2, B3], 
            connections=[C1, C2, C3],
            log=False
            )   

        self.assertEqual(Sim.time, 0.0)

        #check stepping stats
        suc, err, scl, evl, its = Sim.step(0.1)

        self.assertTrue(suc)
        self.assertEqual(err, 0.0)
        self.assertEqual(scl, 1.0)
        self.assertEqual(evl, 1)
        self.assertEqual(its, 0)
        self.assertEqual(Sim.time, 0.1)

        Sim.reset()
        self.assertEqual(Sim.time, 0.0)
            
        #test time progression
        for i in range(1, 10):

            stats = Sim.step(0.1)
            self.assertAlmostEqual(Sim.time, 0.1*i, 10)


    def test_stop(self):
        """Test that stop() method sets _active flag to False"""
        B1, B2, B3 = Block(), Block(), Block()
        C1 = Connection(B1, B2)
        Sim = Simulation(
            blocks=[B1, B2, B3], 
            connections=[C1],
            log=False
        )
        
        # Initially active
        self.assertTrue(Sim._active)
        self.assertTrue(bool(Sim))  # __bool__ should return _active
        
        # Stop the simulation
        Sim.stop()
        
        # Should be inactive
        self.assertFalse(Sim._active)
        self.assertFalse(bool(Sim))


    def test_run(self): 

        B1, B2, B3 = Block(), Block(), Block()
        C1 = Connection(B1, B2)
        C2 = Connection(B2, B3)
        C3 = Connection(B3, B1)
        Sim = Simulation(
            blocks=[B1, B2, B3], 
            connections=[C1, C2, C3],
            log=False
            )   

        self.assertEqual(Sim.time, 0.0)

        stats = Sim.run(10)

        #check stats
        self.assertEqual(stats["total_steps"], 1000)
            
        #check internal time progression stops at the requested endpoint
        self.assertAlmostEqual(Sim.time, 10.0)





class TestSimulationIVP(unittest.TestCase):
    """
    special test case:
    linear feedback initial value problem with default solver (SSPRK22)
    """

    def setUp(self):

        #blocks that define the system
        self.Int = Integrator(1.0)
        self.Amp = Amplifier(-1)
        self.Add = Adder()
        self.Sco = Scope(labels=["response"])

        blocks = [self.Int, self.Amp, self.Add, self.Sco]

        #the connections between the blocks
        connections = [
            Connection(self.Amp, self.Add[1]),
            Connection(self.Add, self.Int),
            Connection(self.Int, self.Amp, self.Sco)
            ]

        #initialize simulation with the blocks, connections, timestep and logging enabled
        self.Sim = Simulation(blocks, connections, dt=0.02, log=False)


    def test_init(self):

        from pathsim.solvers import SSPRK22

        #test initialization of simulation
        self.assertEqual(len(self.Sim.blocks), 4)
        self.assertEqual(len(self.Sim.connections), 3)
        self.assertEqual(self.Sim.dt, 0.02)
        self.assertTrue(isinstance(self.Sim.engine, SSPRK22))
        self.assertTrue(self.Sim.engine.is_explicit)
        self.assertFalse(self.Sim.engine.is_adaptive)

        #test if engine setup was correct
        self.assertTrue(isinstance(self.Int.engine, SSPRK22)) # <-- only the Integrator needs an engine
        self.assertTrue(self.Amp.engine is None)
        self.assertTrue(self.Add.engine is None)
        self.assertTrue(self.Sco.engine is None)


    def test_set_solver(self):

        from pathsim.solvers import BDF2, SSPRK22

        #reset first
        self.Sim.reset()
    
        #set to implicit solver
        self.Sim._set_solver(BDF2)
        self.assertTrue(isinstance(self.Sim.engine, BDF2))

        #run with implicit solver
        self.test_run()

        #set to explicit solver
        self.Sim._set_solver(SSPRK22)
        self.assertTrue(isinstance(self.Sim.engine, SSPRK22))

        #run with explicit solver
        self.test_run()


    def test_step(self):

        #reset first
        self.Sim.reset()

        #check if reset was sucecssful
        self.assertEqual(self.Sim.time, 0.0)
        self.assertEqual(self.Int.outputs[0], self.Int.initial_value)

        #step using global timestep
        success, err, scl, te, ts = self.Sim.timestep()
        self.assertEqual(self.Sim.time, self.Sim.dt)
        self.assertEqual(err, 0.0) #fixed solver
        self.assertEqual(scl, 1.0) #fixed solver
        self.assertEqual(ts, 0) #no implicit solver
        
        #step again using custom timestep
        self.Sim.step(dt=2.2*self.Sim.dt)
        self.assertEqual(self.Sim.time, 3.2*self.Sim.dt)
        self.assertLess(self.Int.outputs[0], self.Int.initial_value)

        #test if scope recorded correctly
        time, data = self.Sco.read()
        for a, b in zip(time, [self.Sim.dt, 3.2*self.Sim.dt]):
            self.assertEqual(a, b)

        #reset again
        self.Sim.reset()

        #check if reset was successful
        self.assertEqual(self.Sim.time, 0.0)
        self.assertEqual(self.Int.outputs[0], self.Int.initial_value)


    def test_run(self):

        #reset first
        self.Sim.reset()

        #check if reset was successful
        self.assertEqual(self.Sim.time, 0.0)
        self.assertEqual(self.Int.outputs[0], self.Int.initial_value)

        #test running for some time
        self.Sim.run(duration=2, reset=True)
        self.assertAlmostEqual(self.Sim.time, 2, 5)
        
        time, data = self.Sco.read()
        _time = np.arange(0, 2.02, 0.02)

        #time recording matches and solution decays
        self.assertLess(np.linalg.norm(time - _time), 1e-13) 
        self.assertTrue(np.all(np.diff(data) < 0.0))

        #test running for some time with reset
        self.Sim.run(duration=1, reset=True)
        self.assertAlmostEqual(self.Sim.time, 1, 5)

        time, data = self.Sco.read()
        _time = np.arange(0, 1.02, 0.02)

        #time recording matches and solution decays
        self.assertLess(np.linalg.norm(time - _time), 1e-13) 

        #test running for some time without reset
        self.Sim.run(duration=2, reset=False)
        self.assertAlmostEqual(self.Sim.time, 3, 5)

        time, data = self.Sco.read()
        _time = np.arange(0, 3.02, 0.02)

        #time recording matches and solution decays
        self.assertLess(np.linalg.norm(time - _time), 1e-13) 






class TestSimulationRunBoundaries(unittest.TestCase):

    def test_fixed_run_stops_at_aligned_endpoint(self):
        for dt, duration, steps in [(0.1, 1.0, 10), (0.01, 10.0, 1000),
                                    (0.2, 2.0, 10)]:
            with self.subTest(dt=dt, duration=duration):
                source = Constant(1.0)
                integrator = Integrator()
                scope = Scope()
                simulation = Simulation(
                    [source, integrator, scope],
                    [Connection(source, integrator), Connection(integrator, scope)],
                    dt=dt, log=False
                    )

                simulation.run(duration, adaptive=False)

                self.assertAlmostEqual(simulation.time / duration, 1.0)
                self.assertAlmostEqual(integrator.outputs[0] / duration, 1.0)
                times, _ = scope.read()
                self.assertEqual(len(times), steps + 1)
                self.assertEqual(simulation.dt, dt)


    def test_fixed_run_shortens_last_step_for_non_aligned_endpoint(self):
        for dt, duration, steps in [(0.3, 1.0, 4), (2.0, 1.0, 1),
                                    (0.1, 0.05, 1)]:
            with self.subTest(dt=dt, duration=duration):
                source = Constant(1.0)
                integrator = Integrator()
                scope = Scope()
                simulation = Simulation(
                    [source, integrator, scope],
                    [Connection(source, integrator), Connection(integrator, scope)],
                    dt=dt, log=False
                    )

                simulation.run(duration, adaptive=False)

                self.assertAlmostEqual(simulation.time, duration)
                self.assertAlmostEqual(integrator.outputs[0], duration)
                times, _ = scope.read()
                self.assertEqual(len(times), steps + 1)
                self.assertAlmostEqual(times[-1], duration)
                self.assertEqual(simulation.dt, dt)


    def test_initial_adaptive_noise_sample_uses_actual_step(self):
        outputs = []
        for dt in (0.1, 0.025):
            noise = WhiteNoise(spectral_density=1, seed=42)
            integrator = Integrator()
            simulation = Simulation(
                [noise, integrator], [Connection(noise, integrator)],
                Solver=RKCK54, dt=dt, log=False
            )
            simulation.run(0.025)
            self.assertAlmostEqual(simulation.time, 0.025)
            outputs.append(integrator.outputs[0])
        self.assertAlmostEqual(outputs[0], outputs[1], places=12)

    def test_adaptive_run_stops_at_requested_endpoint(self):
        for duration, dt_min, event_time in [(0.025, 1e-8, None), (0.105, 0.01, 0.106)]:
            with self.subTest(duration=duration, dt_min=dt_min):
                source = Constant(1.0)
                integrator = Integrator()
                ticks = []
                events = [] if event_time is None else [Schedule(t_start=event_time, func_act=ticks.append)]
                simulation = Simulation(
                    [source, integrator], [Connection(source, integrator)],
                    events=events, Solver=RKCK54, dt=0.1, dt_min=dt_min, log=False
                    )

                simulation.run(duration)

                self.assertAlmostEqual(simulation.time, duration)
                self.assertAlmostEqual(integrator.outputs[0], duration)
                self.assertEqual(ticks, [])
                self.assertEqual(simulation.dt, 0.1)


    def test_streaming_run_stops_at_requested_endpoint(self):
        simulation = Simulation(dt=0.1, log=False)
        list(simulation.run_streaming(1.0, adaptive=False))
        self.assertAlmostEqual(simulation.time, 1.0)


    def test_fixed_split_runs_match_single_run(self):
        source = Constant(1.0)
        integrator = Integrator()
        ticks = []

        def sample(time):
            ticks.append(time)
            source.value = 2.0 * integrator.outputs[0] + 1.0

        simulation = Simulation(
            [source, integrator], [Connection(source, integrator)],
            events=[Schedule(t_start=0.0, t_period=1.0, func_act=sample)],
            dt=0.1, log=False
            )

        simulation.run(1.0, adaptive=False)
        self.assertAlmostEqual(simulation.time, 1.0)
        simulation.run(1.0, adaptive=False)
        self.assertAlmostEqual(simulation.time, 2.0)
        self.assertEqual(ticks, [0.0, 1.0, 2.0])
        split_output = integrator.outputs[0]

        ticks.clear()
        simulation.run(2.0, reset=True, adaptive=False)
        self.assertAlmostEqual(simulation.time, 2.0)
        self.assertEqual(ticks, [0.0, 1.0, 2.0])
        self.assertAlmostEqual(integrator.outputs[0], split_output)


    def test_fixed_split_runs_match_single_run_for_non_aligned_durations(self):
        #the shortened last steps also restart the multistep BDF history
        for Solver in [EUF, RK4, BDF2, BDF3, GEAR32]:
            with self.subTest(Solver=Solver.__name__):
                source = Constant(1.0)
                integrator = Integrator()
                simulation = Simulation(
                    [source, integrator], [Connection(source, integrator)],
                    dt=0.1, Solver=Solver, log=False
                    )

                for duration in [0.25, 0.5, 0.35]:
                    simulation.run(duration, adaptive=False)
                self.assertAlmostEqual(simulation.time, 1.1)
                self.assertAlmostEqual(integrator.outputs[0], 1.1)

                simulation.run(1.1, reset=True, adaptive=False)
                self.assertAlmostEqual(simulation.time, 1.1)
                self.assertAlmostEqual(integrator.outputs[0], 1.1)


class TestSimulationEvents(unittest.TestCase):
    """Test event management and event handling during simulation"""

    def test_add_event(self):
        """Test adding events to simulation"""

        Sim = Simulation(log=False)

        evt = Event(func_evt=lambda t: t - 1.0, func_act=lambda t: None)
        Sim.add_event(evt)
        self.assertEqual(len(Sim.events), 1)
        self.assertIn(evt, Sim.events)

        #adding same event again raises ValueError
        with self.assertRaises(ValueError):
            Sim.add_event(evt)


    def test_contains_event(self):
        """Test __contains__ for events"""

        evt = Event(func_evt=lambda t: t - 1.0)
        evt2 = Event(func_evt=lambda t: t - 2.0)

        B1, B2 = Block(), Block()
        C1 = Connection(B1, B2)
        Sim = Simulation(
            blocks=[B1, B2],
            connections=[C1],
            events=[evt],
            log=False
            )

        self.assertIn(evt, Sim)
        self.assertNotIn(evt2, Sim)


    def test_run_with_schedule_event(self):
        """Test simulation with schedule event covering event system paths"""

        #simple system: integrator with source
        Src = Source(lambda t: 1.0)
        Int = Integrator(0.0)
        Sco = Scope(labels=["output"])

        #schedule event that fires periodically
        counter = [0]
        def count_action(t):
            counter[0] += 1

        evt = Schedule(t_start=0.0, t_period=0.5, func_act=count_action)

        Sim = Simulation(
            blocks=[Src, Int, Sco],
            connections=[
                Connection(Src, Int),
                Connection(Int, Sco)
                ],
            events=[evt],
            dt=0.01,
            log=False
            )

        Sim.run(duration=2.0, reset=True)

        #schedule should have fired multiple times
        self.assertGreater(counter[0], 0)
        self.assertAlmostEqual(Sim.time, 2.0, 2)


    def test_run_with_relay_block(self):
        """Test simulation with Relay block that has internal events"""

        #ramp source crosses relay thresholds
        Src = Source(lambda t: t - 1.0)  # crosses 0 at t=1
        Rly = Relay(threshold_up=0.5, threshold_down=-0.5, value_up=10.0, value_down=-10.0)
        Sco = Scope(labels=["relay"])

        Sim = Simulation(
            blocks=[Src, Rly, Sco],
            connections=[
                Connection(Src, Rly),
                Connection(Rly, Sco)
                ],
            dt=0.01,
            log=False
            )

        Sim.run(duration=3.0, reset=True)
        self.assertAlmostEqual(Sim.time, 3.0, 1)


    def test_reset_with_events(self):
        """Test that reset clears event state"""

        counter = [0]
        evt = Schedule(t_start=0, t_period=1.0, func_act=lambda t: None)

        B1 = Block()
        Sim = Simulation(blocks=[B1], events=[evt], log=False)

        Sim.run(duration=3.0)
        events_before = len(evt)

        #reset should clear event times
        Sim.reset()
        self.assertEqual(len(evt), 0)
        self.assertEqual(Sim.time, 0.0)


    def test_event_of_last_timestep_is_resolved_once(self):
        """a zero crossing in the last timestep of a run is resolved once,
        also when a second run continues the simulation"""

        t_evt = 0.995
        Src = Source(lambda t: t - t_evt)
        Cnt = Counter()
        Sim = Simulation(
            blocks=[Src, Cnt],
            connections=[Connection(Src, Cnt)],
            dt=0.01,
            Solver=RK4,
            log=False
            )

        Sim.run(duration=1.0)
        Sim.run(duration=1.0)

        self.assertEqual(len(Cnt.E), 1)
        self.assertAlmostEqual(list(Cnt.E)[0], t_evt)
        self.assertEqual(Cnt.outputs[0], 1)


class TestSimulationAdvanced(unittest.TestCase):
    """Test advanced simulation features"""

    def setUp(self):
        """Set up a simple feedback system for reuse"""
        self.Int = Integrator(1.0)
        self.Amp = Amplifier(-1)
        self.Add = Adder()
        self.Sco = Scope(labels=["response"])

        blocks = [self.Int, self.Amp, self.Add, self.Sco]
        connections = [
            Connection(self.Amp, self.Add[1]),
            Connection(self.Add, self.Int),
            Connection(self.Int, self.Amp, self.Sco)
            ]

        self.Sim = Simulation(blocks, connections, dt=0.02, log=False)


    def test_linearize_delinearize(self):
        """Test linearize and delinearize methods"""

        self.Sim.reset()

        #linearize should not raise
        self.Sim.linearize()

        #run a few steps with linearized system
        self.Sim.timestep()
        self.Sim.timestep()

        #delinearize should not raise
        self.Sim.delinearize()

        #system should still work after delinearization
        self.Sim.timestep()


    def test_steadystate(self):
        """Test steady state solving"""

        self.Sim.reset()

        #for dx/dt = -x, steady state is x=0
        self.Sim.steadystate(reset=True)

        #state should be close to zero (steady state of dx/dt = -x)
        self.assertAlmostEqual(self.Int.outputs[0], 0.0, 4)


    def test_run_adaptive(self):
        """Test run with adaptive explicit solver"""

        from pathsim.solvers import RKCK54

        self.Sim._set_solver(RKCK54)
        self.Sim.reset()

        #run with adaptive stepping
        stats = self.Sim.run(duration=2.0, reset=True, adaptive=True)

        self.assertAlmostEqual(self.Sim.time, 2.0, 2)

        #solution should still decay
        time, data = self.Sco.read()
        self.assertTrue(np.all(np.diff(data) < 0.0))


    def test_run_adaptive_with_events(self):
        """Test adaptive solver with scheduled events to cover event estimation"""

        from pathsim.solvers import RKCK54

        self.Sim._set_solver(RKCK54)

        #add schedule event
        counter = [0]
        evt = Schedule(t_start=0.5, t_period=0.5, func_act=lambda t: counter[0].__add__(1) or None)
        self.Sim.add_event(evt)

        self.Sim.run(duration=2.0, reset=True, adaptive=True)
        self.assertAlmostEqual(self.Sim.time, 2.0, 2)


    def test_run_adaptive_implicit(self):
        """Test run with adaptive implicit solver"""

        from pathsim.solvers import ESDIRK32

        self.Sim._set_solver(ESDIRK32)
        self.Sim.reset()

        stats = self.Sim.run(duration=2.0, reset=True, adaptive=True)
        self.assertAlmostEqual(self.Sim.time, 2.0, 2)


    def test_run_streaming(self):
        """Test run_streaming generator"""

        self.Sim.reset()

        results = []
        for result in self.Sim.run_streaming(
            duration=1.0,
            reset=True,
            tickrate=100,
            func_callback=lambda: self.Sim.time
            ):
            results.append(result)

        #should have yielded at least one result
        self.assertGreater(len(results), 0)

        #last result should be close to end time
        self.assertAlmostEqual(self.Sim.time, 1.0, 2)


    def test_run_streaming_no_callback(self):
        """Test run_streaming without callback returns None"""

        self.Sim.reset()

        results = []
        for result in self.Sim.run_streaming(
            duration=0.5,
            reset=True,
            tickrate=100
            ):
            results.append(result)

        #without callback, results should be None
        for r in results:
            self.assertIsNone(r)


    def test_collect(self):
        """Test deprecated collect method"""

        self.Sim.run(duration=1.0, reset=True)

        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            result = self.Sim.collect()

        #should have scopes key with data
        self.assertIn("scopes", result)
        self.assertIn("spectra", result)
        self.assertGreater(len(result["scopes"]), 0)


    def test_stop_interrupts_run(self):
        """Test that stop() interrupts an active run"""

        #use schedule event to stop simulation at t=0.5
        def stop_action(t):
            self.Sim.stop()

        evt = Schedule(t_start=0.5, t_period=100, func_act=stop_action)
        self.Sim.add_event(evt)
        self.Sim.run(duration=5.0, reset=True)

        #simulation should have stopped early
        self.assertLess(self.Sim.time, 5.0)


    def test_stop_simulation_exception_stops_run(self):
        """StopSimulation raised by a block stops run() without propagating"""

        threshold = 0.5  # Int state starts at 1 and decays — stop when below this

        def guard(x):
            if x < threshold:
                raise StopSimulation(f"value dropped below {threshold}")
            return x

        guard_block = Function(guard)
        self.Sim.add_block(guard_block)
        self.Sim.add_connection(Connection(self.Int, guard_block))

        # should not raise, and should stop before duration=5
        self.Sim.run(duration=5.0, reset=True)

        self.assertFalse(self.Sim._active)
        self.assertLess(self.Sim.time, 5.0)


    def test_stop_simulation_at_first_step(self):
        """StopSimulation raised immediately leaves sim.time at start"""

        call_count = [0]

        def always_stop(x):
            call_count[0] += 1
            raise StopSimulation("stop immediately")

        guard_block = Function(always_stop)
        self.Sim.add_block(guard_block)
        self.Sim.add_connection(Connection(self.Int, guard_block))

        start_time = self.Sim.time
        self.Sim.run(duration=5.0, reset=False)

        self.assertFalse(self.Sim._active)
        self.assertEqual(self.Sim.time, start_time)


    def test_stop_simulation_exception_stops_run_streaming(self):
        """StopSimulation raised by a block terminates run_streaming cleanly"""

        threshold = 0.5

        def guard(x):
            if x < threshold:
                raise StopSimulation("streaming stop")
            return x

        guard_block = Function(guard)
        self.Sim.add_block(guard_block)
        self.Sim.add_connection(Connection(self.Int, guard_block))

        results = list(self.Sim.run_streaming(
            duration=5.0,
            reset=True,
            tickrate=100,
            func_callback=lambda: self.Sim.time
        ))

        self.assertFalse(self.Sim._active)
        self.assertLess(self.Sim.time, 5.0)
        self.assertGreater(len(results), 0)


    def test_stop_simulation_in_event_time_matches_states(self):
        """StopSimulation of an event action ends the run at the end of the
        timestep, the time belongs to the states"""

        def stop(t):
            raise StopSimulation("stop")

        for Solver in [RK4, RKDP54, BDF2]:
            with self.subTest(solver=Solver.__name__):
                src, integ = Constant(1.0), Integrator(0.0)
                sim = Simulation(
                    blocks=[src, integ],
                    connections=[Connection(src, integ)],
                    events=[Schedule(t_start=0.255, func_act=stop)],
                    dt=0.01, Solver=Solver, log=False
                    )
                sim.run(1.0)

                self.assertFalse(sim._active)
                self.assertLess(sim.time, 1.0)

                #the state of x'=1 from zero is the time
                self.assertAlmostEqual(float(integ.engine.state[0]), sim.time, 10)

                #a following run continues from the same instant
                sim.run(0.1)
                self.assertAlmostEqual(float(integ.engine.state[0]), sim.time, 10)


    def test_stop_simulation_in_event_restarts_multistep_solver(self):
        """An event that changes a state and then stops the simulation
        restarts the solver, a following run does not use the old history"""

        for Solver in [RK4, BDF2]:
            with self.subTest(solver=Solver.__name__):
                src, integ = Constant(1.0), Integrator(0.0)

                def reset_and_stop(t):
                    integ.engine.set(0.0)
                    raise StopSimulation("stop")

                sim = Simulation(
                    blocks=[src, integ],
                    connections=[Connection(src, integ)],
                    events=[Schedule(t_start=0.255, func_act=reset_and_stop)],
                    dt=0.01, Solver=Solver, log=False
                    )
                sim.run(1.0)
                self.assertAlmostEqual(float(np.ravel(integ.engine.state)[0]), 0.0, 10)

                t_stop = sim.time
                sim.run(0.24)
                self.assertAlmostEqual(float(np.ravel(integ.engine.state)[0]), sim.time - t_stop, 8)


    def test_stop_simulation_in_stage_reverts_to_start(self):
        """StopSimulation of a block update in a stage ends the run at the
        start of the timestep with the solvers reverted"""

        for Solver in [RK4, RKDP54]:
            with self.subTest(solver=Solver.__name__):
                src, integ = Constant(1.0), Integrator(0.0)

                def guard(x):
                    if x > 0.2:
                        raise StopSimulation("stop")
                    return x

                blk = Function(guard)
                sim = Simulation(
                    blocks=[src, integ, blk],
                    connections=[Connection(src, integ), Connection(integ, blk)],
                    dt=0.01, Solver=Solver, log=False
                    )
                sim.run(1.0)

                self.assertFalse(sim._active)
                self.assertLess(sim.time, 1.0)
                self.assertAlmostEqual(float(integ.engine.state[0]), sim.time, 10)


    def test_stop_simulation_no_exception_normal_run(self):
        """Regression: normal run without StopSimulation completes fully"""

        self.Sim.run(duration=2.0, reset=True)

        self.assertAlmostEqual(self.Sim.time, 2.0, 5)
        self.assertTrue(self.Sim._active)


    def test_deprecated_timestep_methods(self):
        """Test deprecated timestep methods still work"""

        self.Sim.reset()

        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)

            result = self.Sim.timestep_fixed_explicit(dt=0.01)
            self.assertEqual(len(result), 5)

            result = self.Sim.timestep_fixed_implicit(dt=0.01)
            self.assertEqual(len(result), 5)

            result = self.Sim.timestep_adaptive_explicit(dt=0.01)
            self.assertEqual(len(result), 5)

            result = self.Sim.timestep_adaptive_implicit(dt=0.01)
            self.assertEqual(len(result), 5)


    def test_run_realtime(self):
        """Test run_realtime generator"""

        self.Sim.reset()

        results = []
        for result in self.Sim.run_realtime(
            duration=0.2,
            reset=True,
            tickrate=50,
            speed=100.0,  #run 100x faster than real time
            func_callback=lambda: self.Sim.time
            ):
            results.append(result)

        #should have yielded results
        self.assertGreater(len(results), 0)
        self.assertAlmostEqual(self.Sim.time, 0.2, 1)


    def test_run_realtime_reset_after_run(self):
        """Test run_realtime with reset is paced from the time of the reset"""

        import time

        self.Sim.run(5.0)

        speed, duration = 2.0, 0.2
        start = time.perf_counter()
        for _ in self.Sim.run_realtime(duration=duration, reset=True, speed=speed):
            pass
        elapsed = time.perf_counter() - start

        #the last timestep starts when the paced time has passed its start
        self.assertAlmostEqual(self.Sim.time, duration, 10)
        self.assertGreaterEqual(elapsed, (duration - self.Sim.dt) / speed)


class TestSimulationRuntimeMutation(unittest.TestCase):
    """Test runtime mutation of simulation components (add/remove blocks,
    connections, events) and lazy graph rebuild via _graph_dirty flag."""

    def setUp(self):
        """Set up a simple system: Src -> Int -> Sco"""
        self.Src = Source(lambda t: 1.0)
        self.Int = Integrator(0.0)
        self.Sco = Scope(labels=["output"])

        self.C1 = Connection(self.Src, self.Int)
        self.C2 = Connection(self.Int, self.Sco)

        self.Sim = Simulation(
            blocks=[self.Src, self.Int, self.Sco],
            connections=[self.C1, self.C2],
            dt=0.01,
            log=False
        )

    def test_other_simulation_mutation_preserves_nested_graph_inputs(self):
        from pathsim import Interface, Subsystem

        for depth in (0, 1, 2):
            with self.subTest(depth=depth):
                source, amp, scope = Constant(7), Amplifier(1), Scope()
                connection = Connection(source, amp)
                blocks = [source, amp]
                connections = [connection]
                output = amp
                for _ in range(depth):
                    interface = Interface()
                    subsystem = Subsystem(
                        [interface, *blocks],
                        [*connections, Connection(output, interface)]
                    )
                    blocks, connections, output = [subsystem], [], subsystem
                sim = Simulation(
                    [*blocks, scope], [*connections, Connection(output, scope)],
                    dt=0.1, log=False
                )
                other_source, other_amp = Constant(3), Amplifier(1)
                other = Simulation(
                    [other_source, other_amp], [Connection(other_source, other_amp)],
                    dt=0.1, log=False
                )
                sim.run(0.2)
                connection.off()
                other_amp.gain = 2
                sim.run(0.2)
                other.run(0.2)
                _, data = scope.read()
                self.assertTrue(np.all(data[0] == 7))
                self.assertEqual(other_amp.outputs[0], 6)

    def test_graph_dirty_after_add_block(self):
        """Adding a block after init marks graph dirty"""
        self.assertFalse(self.Sim._graph_dirty)

        B = Block()
        self.Sim.add_block(B)

        self.assertTrue(self.Sim._graph_dirty)
        self.assertIn(B, self.Sim.blocks)

    def test_graph_dirty_after_remove_block(self):
        """Removing a block marks graph dirty"""
        B = Block()
        self.Sim.add_block(B)

        # Clear dirty flag by stepping
        self.Sim.step(0.01)
        self.assertFalse(self.Sim._graph_dirty)

        self.Sim.remove_block(B)
        self.assertTrue(self.Sim._graph_dirty)
        self.assertNotIn(B, self.Sim.blocks)

    def test_graph_dirty_after_add_connection(self):
        """Adding a connection marks graph dirty"""
        B = Block()
        self.Sim.add_block(B)

        # Clear dirty flag
        self.Sim.step(0.01)
        self.assertFalse(self.Sim._graph_dirty)

        C = Connection(self.Sco, B)
        self.Sim.add_connection(C)
        self.assertTrue(self.Sim._graph_dirty)

    def test_graph_dirty_after_remove_connection(self):
        """Removing a connection marks graph dirty"""
        self.Sim.step(0.01)
        self.assertFalse(self.Sim._graph_dirty)

        self.Sim.remove_connection(self.C2)
        self.assertTrue(self.Sim._graph_dirty)
        self.assertNotIn(self.C2, self.Sim.connections)

    def test_lazy_rebuild_on_update(self):
        """Graph is rebuilt lazily when _update is called"""
        B = Block()
        self.Sim.add_block(B)
        self.assertTrue(self.Sim._graph_dirty)

        # step triggers _update which should rebuild graph
        self.Sim.step(0.01)
        self.assertFalse(self.Sim._graph_dirty)

    def test_remove_block_error(self):
        """Removing a block not in simulation raises ValueError"""
        B = Block()
        with self.assertRaises(ValueError):
            self.Sim.remove_block(B)

    def test_remove_connection_error(self):
        """Removing a connection not in simulation raises ValueError"""
        B1, B2 = Block(), Block()
        C = Connection(B1, B2)
        with self.assertRaises(ValueError):
            self.Sim.remove_connection(C)

    def test_remove_connection_zeroes_inputs(self):
        """Removing a connection zeroes target inputs on next graph rebuild"""
        # Run a step so the connection pushes data
        self.Src.function = lambda t: 5.0
        self.Sim.step(0.01)

        # Int should have received input from Src
        self.assertNotEqual(self.Int.inputs[0], 0.0)

        # Remove the connection — graph is dirty but not rebuilt yet
        self.Sim.remove_connection(self.C1)
        self.assertTrue(self.Sim._graph_dirty)

        # Next step triggers graph rebuild which resets inputs
        self.Sim.step(0.01)
        self.assertEqual(self.Int.inputs[0], 0.0)

    def test_remove_event(self):
        """Adding and removing events works"""
        evt = Event(func_evt=lambda t: t - 1.0, func_act=lambda t: None)
        self.Sim.add_event(evt)
        self.assertIn(evt, self.Sim.events)

        self.Sim.remove_event(evt)
        self.assertNotIn(evt, self.Sim.events)

    def test_remove_event_error(self):
        """Removing an event not in simulation raises ValueError"""
        evt = Event(func_evt=lambda t: t - 1.0, func_act=lambda t: None)
        with self.assertRaises(ValueError):
            self.Sim.remove_event(evt)

    def test_add_block_during_run(self):
        """Add a block mid-simulation and continue running"""
        # Run for a bit
        self.Sim.run(duration=0.5, reset=True)
        t_before = self.Sim.time

        # Add a new block
        Amp = Amplifier(2)
        self.Sim.add_block(Amp)
        self.assertTrue(self.Sim._graph_dirty)

        # Continue running - graph should rebuild and work
        self.Sim.run(duration=0.5, reset=False)
        self.assertGreater(self.Sim.time, t_before)

    def test_remove_block_during_run(self):
        """Remove a block mid-simulation and continue running"""
        # Run for a bit
        self.Sim.run(duration=0.5, reset=True)

        # Remove scope (leaf node, safe to remove)
        self.Sim.remove_connection(self.C2)
        self.Sim.remove_block(self.Sco)

        # Continue running
        self.Sim.run(duration=0.5, reset=False)
        self.assertAlmostEqual(self.Sim.time, 1.0, 1)

    def test_add_connection_during_run(self):
        """Add a connection mid-simulation and continue"""
        Sco2 = Scope(labels=["extra"])
        self.Sim.add_block(Sco2)

        self.Sim.run(duration=0.5, reset=True)

        C_new = Connection(self.Int, Sco2)
        self.Sim.add_connection(C_new)

        self.Sim.run(duration=0.5, reset=False)
        self.assertAlmostEqual(self.Sim.time, 1.0, 1)

        # Sco2 should have recorded data from the second half
        time, data = Sco2.read()
        self.assertGreater(len(time), 0)

    def test_remove_connection_during_run(self):
        """Remove a connection mid-simulation and continue"""
        self.Sim.run(duration=0.5, reset=True)

        self.Sim.remove_connection(self.C2)

        self.Sim.run(duration=0.5, reset=False)
        self.assertAlmostEqual(self.Sim.time, 1.0, 1)

    def test_multiple_mutations_single_rebuild(self):
        """Multiple mutations only trigger one rebuild"""
        B1, B2 = Block(), Block()
        C = Connection(B1, B2)

        self.Sim.add_block(B1)
        self.Sim.add_block(B2)
        self.Sim.add_connection(C)

        # Should still be dirty (not rebuilt yet)
        self.assertTrue(self.Sim._graph_dirty)

        # Single step triggers single rebuild
        self.Sim.step(0.01)
        self.assertFalse(self.Sim._graph_dirty)

    def test_dynamic_block_tracking(self):
        """Dynamically added integrators get solver and are tracked"""
        new_int = Integrator(0.0)
        self.Sim.add_block(new_int)

        # Should have been given a solver
        self.assertIsNotNone(new_int.engine)
        self.assertIn(new_int, self.Sim._blocks_dyn)

    def test_remove_dynamic_block_tracking(self):
        """Removing a dynamic block removes it from _blocks_dyn"""
        new_int = Integrator(0.0)
        self.Sim.add_block(new_int)
        self.assertIn(new_int, self.Sim._blocks_dyn)

        self.Sim.remove_block(new_int)
        self.assertNotIn(new_int, self.Sim._blocks_dyn)

    def test_streaming_with_mutations(self):
        """Add blocks between streaming generator steps using run_streaming"""
        # Use a longer duration + high tickrate to get many yields
        gen = self.Sim.run_streaming(
            duration=10.0, reset=True, tickrate=1000
        )

        # Consume a few ticks
        first_result = next(gen)

        # Mutate mid-stream: add a new scope
        Sco2 = Scope(labels=["live"])
        self.Sim.add_block(Sco2)
        C_new = Connection(self.Int, Sco2)
        self.Sim.add_connection(C_new)

        # Continue streaming — should rebuild graph and keep going
        results = list(gen)
        self.assertGreater(len(results), 0)

        # New scope should have data from after connection was added
        time_data, data = Sco2.read()
        self.assertGreater(len(time_data), 0)

    def test_parameter_mutation_during_run(self):
        """Change block parameters mid-simulation"""
        self.Sim.run(duration=0.5, reset=True)

        # Change amplifier gain-equivalent by modifying source
        # Integrator initial value is immutable at runtime, but we can
        # change the source function
        self.Src.function = lambda t: 2.0  # double the input

        self.Sim.run(duration=0.5, reset=False)
        self.assertAlmostEqual(self.Sim.time, 1.0, 1)

        # Integration result should reflect the change
        time, data = self.Sco.read()
        self.assertGreater(len(time), 0)

    def test_enabled_child_preserves_parent_loop_after_len(self):
        from pathsim import Interface, Subsystem

        for depth in (1, 2):
            for inspect_child in (False, True):
                with self.subTest(depth=depth, inspect_child=inspect_child):
                    amp = Amplifier(1)
                    amp.off()
                    nested = amp
                    subsystems = []
                    for _ in range(depth):
                        interface = Interface()
                        nested = Subsystem(
                            [interface, nested],
                            [Connection(interface, nested), Connection(nested, interface)]
                        )
                        subsystems.append(nested)
                    source, adder, half = Constant(1), Adder(), Amplifier(0.5)
                    sim = Simulation(
                        [source, adder, nested, half],
                        [Connection(source, adder[0]), Connection(adder, nested),
                         Connection(nested, half), Connection(half, adder[1])],
                        dt=0.1, log=False
                    )
                    sim.run(0.2)
                    amp.on()
                    if inspect_child:
                        for subsystem in subsystems:
                            self.assertEqual(len(subsystem), 1)
                    sim.run(0.2)
                    self.assertTrue(sim.graph.has_loops)
                    self.assertAlmostEqual(adder.outputs[0], 2.0, places=7)

    def test_block_on_during_run_passes_input_through(self):
        """A block switched on by an event is scheduled with its passthrough"""
        Src = Source(lambda t: t)
        Pre = Amplifier(1.0)
        Amp = Amplifier(1.0)
        Sco = Scope()
        Amp.off()
        E = Schedule(t_start=0.5, t_period=100, func_act=lambda t: Amp.on())
        Sim = Simulation(
            [Amp, Sco, Pre, Src],
            [Connection(Src, Pre), Connection(Pre, Amp), Connection(Amp, Sco)],
            events=[E],
            dt=0.1,
            log=False
            )
        Sim.run(1.0)

        t, y = Sco.read()
        after = t > 0.55
        self.assertTrue(np.allclose(y[0][after], t[after]))

    def test_detached_off_preserves_other_graph_inputs(self):

        source, amp, scope = Constant(7), Amplifier(1), Scope()
        connection = Connection(source, amp)
        sim = Simulation(
            [source, amp, scope], [connection, Connection(amp, scope)],
            dt=0.1, log=False
        )
        sim.run(0.2)
        connection.off()
        Amplifier(1).off()
        sim.run(0.2)
        _, data = scope.read()
        self.assertTrue(np.all(data[0] == 7))

    def test_disabled_dynamical_system_resolves_ports_before_enable(self):
        from pathsim.blocks import DynamicalSystem

        block = DynamicalSystem(func_alg=lambda x, u, t: u[1])
        block.off()
        source, scope = Source(lambda t: t), Scope()
        sim = Simulation(
            [scope, block, source],
            [Connection(source, block[1]), Connection(block, scope)],
            events=[Schedule(t_start=0.2, t_period=100,
                             func_act=lambda t: block.on())],
            dt=0.1, log=False
        )
        sim.run(0.4)
        times, data = scope.read()
        self.assertTrue(np.all(data[0][times < 0.2] == 0))
        self.assertTrue(np.allclose(data[0][times >= 0.2], times[times >= 0.2]))

    def test_block_on_closes_algebraic_loop(self):
        """Switching on a block that closes a loop makes it an algebraic loop"""
        #y = 1 + 0.5 y -> y = 2 once the amplifier in the loop is on
        C = Constant(1.0)
        Add = Adder()
        Amp = Amplifier(1.0)
        Half = Amplifier(0.5)
        Amp.off()
        Sim = Simulation(
            [Amp, Half, Add, C],
            [Connection(C, Add[0]), Connection(Add, Amp), Connection(Amp, Half), Connection(Half, Add[1])],
            dt=0.1,
            log=False
            )
        Sim.run(0.2)
        self.assertEqual(Add.outputs[0], 1.0)

        Amp.on()
        Sim.run(0.2)
        self.assertAlmostEqual(Add.outputs[0], 2.0, places=8)


class TestSimulationAlgebraicLoop(unittest.TestCase):
    """Regression tests for algebraic-loop port resolution.

    In an algebraic loop the iteration order is block.update() ->
    connection.update(). Without eager port resolution during graph
    assembly the first iteration would see input registers still at
    their Block.__init__ default size, and any block accessing inputs
    by position (Function splatting into a multi-arg lambda) would
    raise TypeError.
    """

    def test_function_in_algebraic_loop_runs(self):
        """Function with multi-arg lambda inside algebraic loop must run."""

        c = Constant(value=1.0)
        A = Function(lambda u, fb: u + 0.1 * fb)
        B = Function(lambda x: 0.5 * x)

        blocks = [c, A, B]
        connections = [
            Connection(c, A[0]),
            Connection(A, B),
            Connection(B, A[1]),    # closes the loop
            ]

        Sim = Simulation(blocks, connections, dt=0.01, log=False)

        #without eager resolution this would raise TypeError on the first
        #step ("missing 1 required positional argument: 'fb'")
        Sim.run(duration=0.05)

        #fixed point: A = 1 + 0.1 * 0.5 * A  ->  A = 1 / 0.95
        self.assertAlmostEqual(float(A.outputs[0]), 1.0 / 0.95, 6)


    def test_assemble_graph_resolves_all_connections(self):
        """After Simulation init every connection's registers are sized."""

        c = Constant(value=1.0)
        A = Function(lambda u, fb: u + fb)
        B = Function(lambda x: x)

        blocks = [c, A, B]
        connections = [
            Connection(c, A[0]),
            Connection(A, B),
            Connection(B, A[1]),
            ]

        Simulation(blocks, connections, dt=0.01, log=False)

        #all registers must reach their final size during _assemble_graph
        self.assertGreaterEqual(len(A.inputs), 2)
        self.assertGreaterEqual(len(B.inputs), 1)
        self.assertGreaterEqual(len(c.outputs), 1)
        self.assertGreaterEqual(len(A.outputs), 1)
        self.assertGreaterEqual(len(B.outputs), 1)


class TestSteadyStateSingularJacobian(unittest.TestCase):
    """
    Regression test for a crash in 'steadystate' on systems whose blocks have a
    singular Newton matrix.

    A 'PID' has 'dx/dt = u' for its integrator state and a 'DynamicalSystem'
    with 'dx/dt = -x**2 + u' has a zero Jacobian at 'x = 0'. Both make the
    Newton matrix 'jac - I' singular, which used to produce inf/nan silently and
    surface many iterations later, in an unrelated place, as
    'LinAlgError: SVD did not converge in Linear Least Squares'.
    """

    def _closed_loop(self):
        from pathsim.blocks import DynamicalSystem
        from pathsim.blocks.ctrl import PID

        ref, err = Constant(1.0), Adder("+-")
        ctrl = PID(Kp=1.0, Ki=2.0, Kd=0.0, f_max=50)
        plant = DynamicalSystem(
            func_dyn=lambda x, u, t: -x**2 + u,
            func_alg=lambda x, u, t: x,
            initial_value=1.0,
            jac_dyn=lambda x, u, t: -2*x
            )
        Sim = Simulation(
            blocks=[ref, err, ctrl, plant, Scope()],
            connections=[
                Connection(ref, err[0]),
                Connection(plant, err[1]),
                Connection(err, ctrl),
                Connection(ctrl, plant),
                Connection(plant, Scope())
                ],
            dt=0.01, log=False
            )
        return Sim, ctrl, plant


    def test_no_linalg_error(self):
        """the failure mode is a truthful convergence report, not an SVD crash

        This system is not solvable by the block-local steady-state scheme, so
        it is expected to report non-convergence. What it must not do is crash
        somewhere unrelated.
        """
        Sim, _, _ = self._closed_loop()

        try:
            Sim.steadystate()
        except np.linalg.LinAlgError as exc:
            self.fail(f"singular Newton matrix crashed the solve: {exc}")
        except RuntimeError:
            pass


    def test_states_stay_finite(self):
        """no inf/nan leaks into the block states"""
        Sim, ctrl, plant = self._closed_loop()

        try:
            Sim.steadystate()
        except RuntimeError:
            pass

        self.assertTrue(np.all(np.isfinite(np.atleast_1d(ctrl.state))))
        self.assertTrue(np.all(np.isfinite(np.atleast_1d(plant.state))))


    def test_integrator_loop_still_converges(self):
        """a solvable system with the same singularity is unaffected

        An 'Integrator' has a zero Jacobian too, so it takes the same code path;
        closing a stable loop around it must still reach its equilibrium.
        """
        src, add, integ, gain = (
            Constant(2.0), Adder("+-"), Integrator(0.0), Amplifier(1.0)
            )
        Sim = Simulation(
            blocks=[src, add, integ, gain],
            connections=[
                Connection(src, add[0]),
                Connection(integ, gain),
                Connection(gain, add[1]),
                Connection(add, integ)
                ],
            dt=0.01, log=False
            )

        Sim.steadystate()

        #dx/dt = u - x -> x = u = 2
        self.assertAlmostEqual(float(np.atleast_1d(integ.state)[0]), 2.0, places=4)


class TestSimulationStageReuse(unittest.TestCase):
    """The evaluation that ends a timestep is the first stage of the next one
    for explicit solvers, unless something changed the blocks in between."""

    def build(self, Solver, blocks=()):
        src = Source(lambda t: np.sin(t))
        amp = Amplifier(2.0)
        itg = Integrator(0.0)
        sco = Scope()
        extra = list(blocks)
        conns = [Connection(src, amp), Connection(amp, itg), Connection(itg, sco)]
        sim = Simulation([src, amp, itg, sco, *extra], conns, dt=0.1, Solver=Solver, log=False)
        return sim, amp, sco

    def test_reuse_saves_one_evaluation(self):
        for Solver, stages in ((EUF, 1), (RK4, 4)):
            sim, *_ = self.build(Solver)
            sim._timestep(0.1)
            _, _, _, evals, _ = sim._timestep(0.1)
            #stages plus the evaluation at the end, the first stage reused
            self.assertEqual(evals, stages)

    def test_public_timestep_evaluates(self):
        sim, *_ = self.build(EUF)
        sim.timestep(0.1)
        _, _, _, evals, _ = sim.timestep(0.1)
        self.assertEqual(evals, 2)

    def test_same_result(self):
        #a run with reuse against timesteps without
        sim_a, _, sco_a = self.build(RK4)
        sim_a.run(2.0)
        sim_b, _, sco_b = self.build(RK4)
        while sim_b.time < 2.0 - 1e-12:
            sim_b.timestep(0.1)
        #the run records the initial point in addition
        np.testing.assert_array_equal(sco_a.read()[1][:, 1:], sco_b.read()[1])

    def test_sampling_block_disables_reuse(self):
        sim, *_ = self.build(EUF, blocks=[WhiteNoise(seed=1)])
        sim._timestep(0.1)
        _, _, _, evals, _ = sim._timestep(0.1)
        self.assertEqual(evals, 2)

    def test_recorders_keep_reuse(self):
        self.assertFalse(Scope()._samples_outputs)
        self.assertFalse(Spectrum(freq=[1.0])._samples_outputs)
        self.assertTrue(WhiteNoise()._samples_outputs)
        self.assertFalse(Amplifier()._samples_outputs)

    def test_change_between_runs(self):
        #a parameter changed between runs reaches the first stage
        sim, amp, sco = self.build(EUF)
        sim.run(1.0)
        amp.gain = 0.0
        sim.run(1.0)
        _, (x,) = sco.read()
        #with zero gain the integrator holds from the first step of the second run
        self.assertEqual(x[-1], x[-5])


class TestSimulationScaleInvariance(unittest.TestCase):
    """The implicit solves converge relative to the states, so a model
    gives the same result at any scale of its states when the absolute
    tolerances are scaled with it"""

    def _run(self, Solver, scale, **kwargs):
        #dx/dt = -x^2 / s with x(0) = s, exact x(10) / s = 1 / 11
        ode = ODE(lambda x, u, t: -x**2 / scale, initial_value=scale)
        sim = Simulation([ode], [], Solver=Solver, log=False, **kwargs)
        stats = sim.run(10)
        return ode.engine.get()[0] / scale, stats["total_steps"]

    def test_implicit_solve_scale_invariant(self):
        for Solver in [ESDIRK43, GEAR52A]:
            with self.subTest(Solver.__name__):
                x_ref, steps_ref = self._run(Solver, 1.0)
                for scale in [1e-8, 1e6, 1e10]:
                    #the absolute tolerances scale with the states, the relative ones stay
                    x, steps = self._run(
                        Solver, scale, 
                        tolerance_lte_abs=SOL_TOLERANCE_LTE_ABS * scale, 
                        tolerance_fpi=SIM_TOLERANCE_FPI * scale
                        )
                    self.assertAlmostEqual(x, x_ref, places=9)
                    self.assertEqual(steps, steps_ref)


class TestSimulationOpposingFlows(unittest.TestCase):
    """A state that is the small difference of two large opposing flows, the
    overpressure 'q' of a gas volume with 'dq/dt = k (G - C q)' and 'k = R T / V',
    with the numbers of one node of a Pd-Ag permeator (q in Pa). The rounding
    error of the residual of an implicit step is about 'eps h k G', above the
    tolerance for steps longer than about 1 s, while the Newton correction
    resolves the state to machine precision (#320)"""

    k, C, G = 7.655e7, 1e-2, 0.048

    def _run(self, Solver, dt, adaptive, **kwargs):
        src = Constant(self.G)
        ode = ODE(
            lambda x, u, t: self.k * (u - self.C * x), 0.0,
            lambda x, u, t: -self.k * self.C * np.eye(1)
            )
        sim = Simulation(
            [src, ode], [Connection(src, ode)], Solver=Solver, dt=dt, log=False, **kwargs
            )
        sim.run(200, adaptive=adaptive)
        return sim, ode.engine.get()[0]

    def test_implicit_solves_converge(self):
        #fixed steps of 20 s, every implicit solve converges
        for Solver in [EUB, BDF2, GEAR52A, DIRK3, ESDIRK32, ESDIRK43, ESDIRK54]:
            with self.subTest(Solver.__name__):
                sim, _ = self._run(Solver, 20.0, False, diagnostics="history")
                for snapshot in sim.diagnostics_history:
                    self.assertLessEqual(max(snapshot.solve_residuals.values()), 1.0)

    def test_steady_overpressure(self):
        #the steady overpressure 'G / C' within the fixed-point tolerance
        _, q = self._run(ESDIRK43, 0.01, True)
        q_ss = self.G / self.C
        self.assertLessEqual(abs(q - q_ss), SIM_TOLERANCE_FPI + SIM_TOLERANCE_FPI_REL * q_ss)


# RUN TESTS LOCALLY ====================================================================

if __name__ == '__main__':
    unittest.main(verbosity=2)


class TestSimulationMinimumTimestep(unittest.TestCase):
    """An adaptive timestep at 'dt_min' has no smaller timestep to retry with.
    The runs are consumed for at most 'steps' timesteps, so that a run that
    retries the same timestep fails the test instead of running forever."""

    steps = 10000

    def _run(self, Sim, duration):
        """consume at most 'steps' timesteps of an adaptive run"""
        for _ in islice(Sim._run_loop(duration, reset=False, adaptive=True), self.steps):
            pass

    def _stiff(self, dt_min):
        """'x' = -1e4 x' with an explicit solver, stable for 'dt' below about 3e-4"""
        ode = ODE(lambda x, u, t: -1e4 * x, 1.0)
        Sim = Simulation(
            [ode], [], Solver=RKCK54, dt=1e-2, dt_min=dt_min, log=False, diagnostics=True
            )
        return Sim, ode

    def test_error_control_rejects_dt_min(self):
        """the run ends with the scaled errors of the blocks that reject the
        timestep, at the time and in the state of the last accepted timestep"""

        Sim, ode = self._stiff(dt_min=1e-3)

        with self.assertRaises(TimestepError) as ctx:
            self._run(Sim, 1.0)

        errors = ctx.exception.errors
        self.assertEqual(list(errors), [ode])
        self.assertGreater(errors[ode], 1.0)

        self.assertEqual(Sim.time, 0.0)
        self.assertEqual(ode.state, 1.0)

        #the rejected step is in the diagnostics snapshot
        suc, err, _ = Sim.diagnostics.step_errors[ode]
        self.assertFalse(suc)
        self.assertEqual(err, errors[ode])

    def test_rejected_steps_above_dt_min_are_retried(self):
        """the same system with 'dt_min' below the stability limit finishes"""

        Sim, ode = self._stiff(dt_min=1e-6)
        self._run(Sim, 1e-2)

        self.assertAlmostEqual(Sim.time, 1e-2)

    def test_event_at_dt_min_is_resolved(self):
        """an event function with a jump is never close to zero, the event is
        resolved at the end of the timestep at 'dt_min' that contains it"""

        t_jump, dt_min = 0.3, 1e-3
        src = Source(lambda t: 1.0 if t > t_jump else -1.0)
        ode = ODE(lambda x, u, t: -x, 1.0)
        evt = ZeroCrossing(func_evt=lambda t: src.outputs[0])
        Sim = Simulation(
            [src, ode], [], [evt], Solver=RKCK54, dt=1e-2, dt_min=dt_min, log=False
            )
        self._run(Sim, 1.0)

        self.assertAlmostEqual(Sim.time, 1.0)
        (t_evt,) = list(evt)
        self.assertGreater(t_evt, t_jump)
        self.assertLessEqual(t_evt, t_jump + dt_min)

    def test_event_at_spacing_is_resolved(self):
        """the timesteps that approach a crossing from before it end at the
        spacing of the floating point numbers at the time, which is larger
        than the default 'dt_min' from 't = 1' on, and the crossing is
        resolved at the end of the timestep at the spacing"""

        src = Source(lambda t: np.sin(2*np.pi*t))
        evt = ZeroCrossing(func_evt=lambda t: src.outputs[0] - 0.3)
        Sim = Simulation([src], [], [evt], Solver=RKCK54, dt=1e-2, log=False)
        self._run(Sim, 3.0)

        self.assertAlmostEqual(Sim.time, 3.0)
        t_evts = list(evt)
        self.assertEqual(len(t_evts), 6)
        for t_evt in t_evts:
            self.assertLessEqual(abs(np.sin(2*np.pi*t_evt) - 0.3), evt.tolerance)

    def test_error_control_rejects_spacing(self):
        """without 'dt_min', the run ends when the error control rejects the
        timestep at the spacing of the floating point numbers at the time"""

        Sim, ode = self._stiff(dt_min=0.0)

        #the spacing at 't0' is above the stability limit
        t0 = 1e13
        Sim.reset(time=t0)

        with self.assertRaises(TimestepError) as ctx:
            self._run(Sim, 1.0)

        self.assertEqual(list(ctx.exception.errors), [ode])
        self.assertEqual(Sim.time, t0)
        self.assertEqual(ode.state, 1.0)
