__all__ = ['UDesmond',]


"""Unbiased Classical Molecular Dynamics"""

from pathlib import Path
from openmm import (
    app, 
    unit,
    Platform,
    LangevinMiddleIntegrator,
    MonteCarloBarostat,
    CustomExternalForce,
    XmlSerializer,
)

from openmd.unbiased import UnbiasedMD
from openmd.validcomplex import ValidComplex


class UDesmond(UnbiasedMD):

    def __init__(self, complex: ValidComplex):
        super().__init__(complex)


    def _stage_0(self, stage: int = 0) -> None:
        if self.load_checkpoint(stage):
            return
        # Minimize energy
        if not self.quiet:
            print(f"({stage}) Energy minimization")
        tag = self.tags[stage]
        self.simulation.reporters.append(
            app.StateDataReporter(
                (self.workdir / f'{self.prefix}_{tag}.ene').as_posix(),
                10,
                step=True,
                potentialEnergy=True,
                temperature=True,
                volume=True,
                density=True))
        self.simulation.minimizeEnergy()
        # defaults:
        #   tolerance: The default value is 10.0 kJ/mole. 
        #       The minimization stops when the energy change falls below this tolerance.
        #   maxIterations: The default value is 0. When set to 0 (the default), 
        #       minimization continues until convergence is achieved, 
        #       regardless of the number of iterations performed.
        self.simulation.reporters.pop()
        self.save_checkpoint(tag)


    def _stage_1(self, stage: int = 1) -> None:
        tag = self.tags[stage]
        if self.load_checkpoin(stage):
            return
        if not self.quiet:
            print(f'({stage}) Brownian Dynamics NVT (T= 10 K, posres_k=50 kcal/mol/A**2, dt=1 fs, t=100 ps)')
        self._change_temperature(temp=10, reset=True)
        self._change_integrator(temp=10, friction=50, timestep=1) # strong damping
        self._change_posres(k=50)
        steps = self._get_steps(ps=100)
        # add reporter
        self.simulation.reporters.append(
            app.StateDataReporter(
                (self.workdir / f'{self.prefix}_{tag}.ene').as_posix(), 
                1000,
                step=True,
                potentialEnergy=True,
                kineticEnergy=True, # kinetic energy should low
                temperature=True,
                volume=True,
                density=True))
        self.simulation.step(steps)
        # remove reporter
        self.simulation.reporters.pop()
        self.save_checkpoin(stage)


    def _stage_2(self, stage: int = 2) -> None:
        tag = self.tags[stage]
        if self.load_checkpoint(stage):
            return
        if not self.quiet:
            print(f'({stage}) NVT (T= 10 K, posres_k=50 kcal/mol/A**2, dt=2 fs, t=12 ps)')
        self._change_temperature(temp=10)
        self._change_integrator(temp=10, friction=1, timestep=2)
        self._change_posres(k=50)
        steps = self._get_steps(ps=12)
        # add reporter
        self.simulation.reporters.append(
            app.StateDataReporter(
                (self.workdir / f'{self.prefix}_{tag}.ene').as_posix(), 
                1000,
                step=True,
                potentialEnergy=True,
                kineticEnergy=True, # kinetic energy should low
                temperature=True,
                volume=True,
                density=True))
        # run simulation
        self.simulation.step(steps)
        # remove reporter
        self.simulation.reporters.pop()
        self.save_checkpoint(stage)


    def _stage_3(self, stage: int = 3) -> None:
        tag = self.tags[stage]
        if self.load_checkpoint(stage):
            return
        if not self.quiet:
            print(f'({stage}) NPT (T= 10 K, posres_k=10 kcal/mol/A**2, dt=2 fs, t=12 ps)')
        self._change_temperature(temp=10)
        self._change_integrator(temp=10, friction=1, timestep=2)
        self._change_posres(k=10)
        self._add_barostat(frequency=25)
        steps = self._get_steps(ps=12)
        # add reporter
        self.simulation.reporters.append(
            app.StateDataReporter(
                (self.workdir / f'{self.prefix}_{tag}.ene').as_posix(), 
                1000,
                step=True,
                potentialEnergy=True,
                temperature=True,
                volume=True,
                density=True))
        # run simulation
        self.simulation.step(steps)
        # remove reporter
        self.simulation.reporters.pop()
        self.save_checkpoint(stage)


    def _stage_4(self, stage: int = 4) -> None:
        tag = self.tags[stage]
        if self.load_checkpoint(stage):
            return
        # NVT warm up
        if not self.quiet:
            print(f'({stage}) NPT heating (T= 10-300 K, posres_k=2 kcal/mol/A**2, dt=2 fs, t=12 ps)')
        self._change_temperature(temp=10)
        self._change_integrator(temp=10, friction=1, timestep=2)
        self._change_posres(k=2)
        steps = self._get_steps(ps=12)
        # add reporter
        self.simulation.reporters.append(
            app.StateDataReporter(
                (self.workdir / f'{self.prefix}_{tag}.ene').as_posix(), 
                1000,
                step=True,
                potentialEnergy=True,
                temperature=True,
                volume=True,
                density=True))
        # gradually heat up the system
        self._ramp_temperature(steps, 
                               start=10, 
                               end=(self.temperature / unit.kelvin), 
                               tempstep=5)
        # remove reporter
        self.simulation.reporters.pop()
        self.save_checkpoint(stage)

    
    def _stage_5(self, stage: int = 5) -> None:
        tag = self.tags[stage]
        if self.load_checkpoint(stage):
            return
        if not self.quiet:
            print(f'({stage}) NPT unrestrained (T= 300 K, posres_k=0 kcal/mol/A**2, dt=2 fs, t=24 ps)')
        self._change_temperature(temp= (self.temperature / unit.kelvin))
        self._change_integrator(temp= (self.temperature / unit.kelvin), friction=1, timestep=2)
        self._change_posres(k=0)
        steps = self._get_steps(ps=24)
        # add reporter
        self.simulation.reporters.append(
            app.StateDataReporter(
                (self.workdir / f'{self.prefix}_{tag}.ene').as_posix(), 
                1000,
                step=True,
                potentialEnergy=True,
                temperature=True,
                volume=True,
                density=True))
        # run simulation
        self.simulation.step(steps)
        # remove reporter
        self.simulation.reporters.pop()
        self.save_checkpoint(stage)



    def _stage_6(self, stage: int = 6) -> None:
        if not self.quiet:
            print(f"NPT production ({self.time.in_units_of(unit.nanosecond)})")
            print(f'({stage}) NPT production (T= {self.temperature}, dt={self.timestep}, t={self.time})')
            print(f"trajectory {self.trajectory_path}")
            print(
                f"{'trajectory interval':<20}= "
                f"{str(self.trajectory_interval.in_units_of(unit.picosecond)):>12} | "
                f"{self.trajectory_steps:>9} steps")
            print(
                f"{'checkpoint interval':<20}= {str(self.checkpoint_interval):>12} | "
                f"{self.checkpoint_steps:>9} steps"
            )
            print(
                f"{'trajectory frames':<20}= {str(self.trajectory_frames):>9}"
            )
        if not self._resume_prod_simulation():
            self._change_temperature(temp= (self.temperature / unit.kelvin))
            self._change_integrator(temp= (self.temperature / unit.kelvin), 
                                    friction=1.0, 
                                    timestep= (self.timestep / unit.femtosecond))
            self._change_posres(k=0)
            # add reporters
            self.simulation.reporters.append(
                app.CheckpointReporter(
                    self.checkpoint_path.as_posix(), 
                    self.checkpoint_steps))
            self.simulation.reporters.append(
                app.DCDReporter(
                    self.trajectory_path.as_posix(),
                    self.trajectory_steps))
            self.simulation.reporters.append(
                app.StateDataReporter(
                    self.state_data_path.as_posix(), 
                    self.state_data_steps,
                    step=True,
                    potentialEnergy=True,
                    temperature=True,
                    volume=True,
                    density=True))
            # run simulation
            self.simulation.step(self.steps)


    def run(self,
            temperature: float = 300.0,
            pressure: float = 1.0, 
            timestep : float = 2.0,
            time : float = 10.0,
            state_data_interval : float = 100,
            trajectory_interval : float = 100,
            checkpoint_interval : float = 100,
            workdir : str| Path | None = None):
        """Run multi-stage MD simulation.

        Note:
            All arguments apply to the production stage.

        Args:
            temperature (float, optional): temperature in K. Defaults to 300.0.
            pressure (float, optional): pressure in bar. Defaults to 1.0.
            timestep (float, optional): timestep in femtosecond. Defaults to 2.0.
            time (float, optional): time in ns. Defaults to 10.0.
            report_interval (float, optional): report interval time in ps. Defaults to 100.
            trajectory_interval (float, optional): trajectory interval time in ps. Defaults to 100.
            checkpoint_interval (float, optional): checkpoint interval time in ps. Defaults to 100.
            workdir (str | Path | None, optional): output directory. Defaults to None (same directory as input).
        """
        if workdir is None:
            self.workdir = self.parent
        elif isinstance(workdir, str):
            self.workdir = Path(workdir)

        # production stage settings
        self.temperature = temperature * unit.kelvin
        self.pressure = pressure * unit.bar
        self.timestep = timestep * unit.femtoseconds
        self.time = time * unit.nanoseconds
        self.steps = int(self.time / self.timestep + 0.5)
        self.tags = ['0_min', '1_brownian', '2_nvt_cold', '3_npt_cold', '4_npt_warm', '5_npt_free', '6_prod']
        
        # state data
        self.state_data_path = self.workdir / f'{self.prefix}_{self.tags[-1]}.ene'
        self.state_data_interval = state_data_interval * unit.picoseconds
        self.state_data_steps = int(self.state_data_interval / self.timestep + 0.5)

        # checkpoint
        self.checkpoint_path = self.workdir / f'{self.prefix}_{self.tags[-1]}.cpt'
        self.checkpoint_interval = checkpoint_interval * unit.picoseconds
        self.checkpoint_steps = int(self.checkpoint_interval / self.timestep + 0.5)

        # trajectory
        self.trajectory_path = self.workdir / f'{self.prefix}_{self.tags[-1]}.dcd'
        self.trajectory_interval = trajectory_interval * unit.picoseconds
        self.trajectory_steps = int(self.trajectory_interval / self.timestep + 0.5)
        self.trajectory_frames = int(self.time / self.trajectory_interval + 0.5)

        # log
        self.log_path = self.workdir / f'{self.prefix}.log'
        

        if self.load_checkpoint(stage=5):
            self._stage_6()

        elif self.load_checkpoint(stage=4):
            self._stage_5()
            self._stage_6()

        elif self.load_checkpoint(stage=3):
            self._stage_4()
            self._stage_5()
            self._stage_6()

        elif self.load_checkpoint(stage=2):
            self._stage_3()
            self._stage_4()
            self._stage_5()
            self._stage_6()
        
        elif self.load_checkpoint(stage=1):
            self._stage_2()
            self._stage_3()
            self._stage_4()
            self._stage_5()
            self._stage_6()
        
        elif self.load_checkpoint(stage=0):
            self._stage_1()
            self._stage_2()
            self._stage_3()
            self._stage_4()
            self._stage_5()
            self._stage_6()
        
        else:
            self._stage_0()
            self._stage_1()
            self._stage_2()
            self._stage_3()
            self._stage_4()
            self._stage_5()
            self._stage_6()
        
        # Save final state
        if not self.quiet:
            print(
                f"\nSimulation complete!"
                f"\nTrajectory saved to {self.prefix}.dcd"
                f"\nThe last structure saved to {self.prefix}_final.pdb"
                )
        
        with open(workdir / f"{self.prefix}_final.pdb", "w") as f:
            positions = self.simulation.context.getState(getPositions=True).getPositions()
            app.PDBFile.writeFile(self.topology, positions, f)
