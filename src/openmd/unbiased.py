__all__ = ['UnbiasedMD',]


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

from .validcomplex import ValidComplex


def is_cuda_available() -> bool:
    # Checks if the CUDA platform is available
    for i in range(Platform.getNumPlatforms()):
        if Platform.getPlatform(i).getName() == 'CUDA':
            return True
    return False


class UnbiasedMD:
    def __init__(self, complex: ValidComplex | Path | str):
        if not is_cuda_available():
            print("Warning: CUDA platform is NOT available.")

        self.workdir = None
        self.integrator = None
        self.simulation = None
        self.quiet : bool = False

        if isinstance(complex, ValidComplex):
            self.parent = complex.parent
            self.prefix = complex.prefix
            self.topology = complex.topology
            self.positions = complex.positions
            self.system = complex.system
            self.restrained = complex.restrained
            self._create_integrator()
            self._create_simulation()
            self.save_sim_env() 
            # saving topology, positions, system, and integrator

        elif isinstance(complex, Path) or isinstance(complex, str):
            if isinstance(complex, Path):
                complex = complex.as_posix()
            self.parent : Path = Path(complex).parent
            self.prefix : str = Path(complex).stem
            self.load_sim_env()
            # loading topology, positions, system, and integrator
        

    def save_complex(self) -> None:
        """Save the fixed protein to a PDB file.

        Returns:
            None
        """
        filename = self.parent / f'{self.prefix}_complex.pdb'
        with open(filename, "w") as f:
            app.PDBFile.writeFile(
                self.topology,
                self.positions,
                f,
                keepIds=True
            )


    def load_complex(self) -> bool:
        filename = self.parent / f'{self.prefix}_complex.pdb'
        if not filename.exists():
            return False
        pdb = app.PDBFile(filename.as_posix())
        self.topology = pdb.topology
        self.positions = pdb.positions
        return True
    

    def save_system(self) -> None:
        # system contains positional restraints (CustomExternalForce)
        filename = self.parent / f"{self.prefix}_system.xml"
        with open(filename, "w") as f:
            f.write(XmlSerializer.serialize(self.system))


    def load_system(self) -> bool:
        filename = self.parent / f"{self.prefix}_system.xml"
        if not filename.exists():
            return False
        with open(filename, "r") as f:
            self.system = XmlSerializer.deserialize(f.read())
        return True


    def save_integrator(self) -> None:
        filename = self.parent / f"{self.prefix}_integrator.xml"
        with open(filename, "w") as f:
            f.write(XmlSerializer.serialize(self.integrator))


    def load_integrator(self) -> bool:
        filename = self.parent / f"{self.prefix}_integrator.xml"
        if not filename.exists():
            return False
        with open(filename, "r") as f:
            self.integrator = XmlSerializer.deserialize(f.read())
        return True


    def save_sim_env(self) -> None:
        self.save_system()        
        self.save_integrator()
        self.save_complex()

    
    def load_sim_env(self) -> bool:
        if not self.load_complex():
            return False
        if not self.load_integrator():
            return False
        if not self.load_system():
            return False
        self._create_simulation()
        return True


    def save_state(self, tag: str) -> None:
        # Save the current state to an XML file (more portable than checkpoints)
        filename = (self.workdir / f'{self.prefix}_{tag}.xml').as_posix()
        self.simulation.saveState(filename)


    def load_state(self, tag: str) -> bool:
        filename = (self.workdir / f'{self.prefix}_{tag}.xml').as_posix()
        if not filename.exists():
            return False
        # For loading a state (more portable)
        with open(filename, 'r') as f:
            self.simulation.loadState(f.read())
        return True


    def save_checkpoint(self, tag: str) -> None:
        # Save an immediate binary checkpoint
        filename = (self.workdir / f'{self.prefix}_{tag}.cpt').as_posix()
        self.simulation.saveCheckpoint(filename)


    def load_checkpoint(self, tag: str) -> bool:
        filename = self.workdir / f'{self.prefix}_{tag}.cpt'
        if not filename.exists():
            return False
        if not self.simulation:
            self.load_sim_env()
        # For loading a checkpoint (requires identical System/Platform/OpenMM)
        with open(filename, 'rb') as f:
            self.simulation.context.loadCheckpoint(f.read())
            # checkpoint does not remember positional restraints 
        return True
    

    def _create_integrator(self) -> None:
        self.integrator = LangevinMiddleIntegrator(
            300 * unit.kelvin,
            1 / unit.picosecond,
            2 * unit.femtosecond,
        )


    def _add_posres(self, k=50.0) -> None:
        # create a positional restraint force
        force = CustomExternalForce("k*periodicdistance(x, y, z, x0, y0, z0)^2")
        force.addGlobalParameter("k", k * unit.kilocalories_per_mole/unit.angstrom**2)
        force.addPerParticleParameter("x0")
        force.addPerParticleParameter("y0")
        force.addPerParticleParameter("z0")
                
        for i in self.restrained:
            pos = self.positions[i]
            force.addParticle(i, pos.value_in_unit(unit.nanometer))
        
        self.system.addForce(force)
        
        if not self.quiet:
            print(f"posres k={k} kcal/(A**2 mol) on heavy atoms")
            

    def _create_simulation(self) -> None:
        # check if posres is already in the system
        if not self._is_posres_found():
            self._add_posres()
            # posres should be added before creating simulation       
        self.simulation = app.Simulation(self.topology, self.system, self.integrator)
        self.simulation.context.setPositions(self.positions)
        
        if not self.quiet:
            print("\nSimulation created.")
            params = ','.join(list(self.simulation.context.getParameters().keys()))
            print(
                f"Atoms: {self.topology.getNumAtoms()}, "
                f"Residues: {self.topology.getNumResidues()}, "
                f"Chains: {self.topology.getNumChains()}, "
                f"Constraints: {self.simulation.system.getNumConstraints()}\n"
                f"Parameters: {params}"
                )
            self.list_forces()
            print()


    def _is_posres_found(self) -> bool:
        for force in self.system.getForces():
            if isinstance(force, CustomExternalForce) and \
                "k*periodicdistance" in force.getEnergyFunction():
                return True
        return False
    

    def list_forces(self) -> None:
        for i, force in enumerate(self.system.getForces()):
            if isinstance(force, CustomExternalForce) and \
                "k*periodicdistance" in force.getEnergyFunction():
                print(f"Force {i}: {force.__class__.__name__}")
                print(f"    positional restraints")
            else:
                print(f"Force {i}: {force.__class__.__name__}")
            try:
                for j in range(force.getNumGlobalParameters()):
                    k = force.getGlobalParameterName(j)
                    v = force.getGlobalParameterDefaultValue(j)
                    print(f"    global parameter {k} {v}")
            except AttributeError:
                continue


    def _change_posres(self, k: float) -> None:
        self.simulation.context.setParameter(
            "k", k * unit.kilocalories_per_mole/unit.angstrom**2)
        # This directly updates the parameter value in the Context, 
        # which is where the simulation state is held. 
        # No further update is needed. 


    def _get_posres(self) -> float:
        return self.simulation.context.getParameter("k")
    

    def _change_temperature(self, temp: float, reset: bool = False) -> None:
        self.integrator.setTemperature(temp * unit.kelvin)
        # setTemperature() tells the thermostat the new target
        # Changes the thermostat target
        # Affects future dynamics
        # Does not modify current particle velocities
        if reset:
            self.simulation.context.setVelocitiesToTemperature(temp * unit.kelvin)
            # setVelocitiesToTemperature() would erase physical velocity 
            # correlations and prevent a long relaxation period
            # Reassigns velocities from a Maxwell–Boltzmann distribution
            # Affects the instantaneous kinetic temperature
            # Has no memory: next step depends on integrator & forces


    def _change_integrator(self, temp: float, friction: float, timestep: float) -> None:
        self.integrator.setTemperature(temp * unit.kelvin)
        self.integrator.setFriction(friction / unit.picosecond)
        self.integrator.setStepSize(timestep * unit.femtosecond)


    def _get_steps(self, ps: float) -> int:
        dt = self.integrator.getStepSize() # Quantity with units
        steps = ps * unit.picoseconds / dt
        return steps
    

    def _add_barostat(self, frequency: int = 25) -> None:
        self.barostat = self.system.addForce(
            MonteCarloBarostat(self.pressure, self.temperature,  frequency))
        self.simulation.context.reinitialize(preserveState=True)


    def _ramp_temperature(self, steps: int, start: float, end: float, tempstep: float = 5.0):
        start_ = start * unit.kelvin
        end_ = end * unit.kelvin
        dT = tempstep * unit.kelvin
        num_ramps = int((end_ - start_)/dT + 0.5) 
        # ex. (300-10)/5 = 58
        # ~100 steps for every 5 degree increase
        steps_block = steps // num_ramps
        for i in range(num_ramps): # 0..59
            T = min(start_ + (i+1)*dT, end_)
            self.integrator.setTemperature(T)
            self.simulation.step(steps_block)


    def _step_1_energy_minimization(self, tag: str = 'min') -> None:
        if self.load_checkpoint(tag):
            return
        # Minimize energy
        if not self.quiet:
            print("(1) Energy minimization")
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


    def _step_2_Brownian(self, tag: str = 'brownian') -> None:
        if self.load_checkpoint(tag):
            return
        if not self.quiet:
            print(f'(2) Brownian Dynamics NVT (T= 10 K, posres_k=50 kcal/mol/A**2, dt=1 fs, t=100 ps)')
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
        self.save_checkpoint(tag)


    def _step_3_NVT_cold(self, tag: str = 'nvt_cold') -> None:
        if self.load_checkpoint(tag):
            return
        if not self.quiet:
            print(f'(3) NVT (T= 10 K, posres_k=50 kcal/mol/A**2, dt=2 fs, t=12 ps)')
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
        self.save_checkpoint(tag)


    def _step_4_NPT_cold(self, tag: str = 'npt_cold') -> None:
        if self.load_checkpoint(tag):
            return
        if not self.quiet:
            print(f'(4) NPT (T= 10 K, posres_k=10 kcal/mol/A**2, dt=2 fs, t=12 ps)')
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
        self.save_checkpoint(tag)


    def _step_5_NPT_heating(self, tag: str = 'npt_warm') -> None:
        if self.load_checkpoint(tag):
            return
        # NVT warm up
        if not self.quiet:
            print(f'(5) NPT heating (T= 10-300 K, posres_k=2 kcal/mol/A**2, dt=2 fs, t=12 ps)')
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
        self.save_checkpoint(tag)

    
    def _step_6_NPT_unrestrained(self, tag: str = 'npt_free') -> None:
        if self.load_checkpoint(tag):
            return
        if not self.quiet:
            print(f'(6) NPT unrestrained (T= 300 K, posres_k=0 kcal/mol/A**2, dt=2 fs, t=24 ps)')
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
        self.save_checkpoint(tag)


    def _resume_prod_simulation(self) -> bool:
        # similar to load_checkpoint()
        filename = self.workdir / f'{self.prefix}_{self.tag}.cpt'
        if not filename.exists():
            return False
        # restarting from a checkpoint requires identical System/Platform/OpenMM
        if not self.simulation:
            self.load_sim_env()
        with open(filename, 'rb') as f:
            self.simulation.context.loadCheckpoint(f.read())
            steps_done = self.simulation.currentStep
            remaining_steps = self.steps - steps_done
            print(f"loaded checkpoint: {steps_done} done {remaining_steps} remaining")
            if remaining_steps > 0:
                # checkpoint does not remember posres.
                # but, production simulation does not use posres
                # so, posres is not added here.
                # checkpoint does not remember reporters.
                self.simulation.reporters.append(
                    app.CheckpointReporter(
                        self.checkpoint_path.as_posix(), 
                        self.checkpoint_steps))
                self.simulation.reporters.append(
                    app.DCDReporter(
                        self.trajectory_path.as_posix(),
                        self.trajectory_steps,
                        append=True))
                self.simulation.reporters.append(
                    app.StateDataReporter(
                        self.state_data_path.as_posix(), 
                        self.state_data_steps,
                        step=True,
                        potentialEnergy=True,
                        temperature=True,
                        volume=True,
                        density=True,
                        append=True))
                # run simulations
                self.simulation.step(remaining_steps)
        return True


    def _step_7_production(self) -> None:
        if not self.quiet:
            print(f"NPT production ({self.time.in_units_of(unit.nanosecond)})")
            print(f'(7) NPT production (T= {self.temperature}, dt={self.timestep}, t={self.time})')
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
            tag: str = 'prod',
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
        self.tag = tag
        
        # state data
        self.state_data_path = self.workdir / f'{self.prefix}_{self.tag}.ene'
        self.state_data_interval = state_data_interval * unit.picoseconds
        self.state_data_steps = int(self.state_data_interval / self.timestep + 0.5)

        # checkpoint
        self.checkpoint_path = self.workdir / f'{self.prefix}_{self.tag}.cpt'
        self.checkpoint_interval = checkpoint_interval * unit.picoseconds
        self.checkpoint_steps = int(self.checkpoint_interval / self.timestep + 0.5)

        # trajectory
        self.trajectory_path = self.workdir / f'{self.prefix}_{self.tag}.dcd'
        self.trajectory_interval = trajectory_interval * unit.picoseconds
        self.trajectory_steps = int(self.trajectory_interval / self.timestep + 0.5)
        self.trajectory_frames = int(self.time / self.trajectory_interval + 0.5)

        # log
        self.log_path = self.workdir / f'{self.prefix}.log'
        

        if self.load_checkpoint(tag='npt_free'):
            self._step_7_production()

        elif self.load_checkpoint(tag='npt_warm'):
            self._step_6_NPT_unrestrained()
            self._step_7_production()

        elif self.load_checkpoint(tag='npt_cold'):
            self._step_5_NPT_heating()
            self._step_6_NPT_unrestrained()
            self._step_7_production()

        elif self.load_checkpoint(tag='nvt_cold'):
            self._step_4_NPT_cold()
            self._step_5_NPT_heating()
            self._step_6_NPT_unrestrained()
            self._step_7_production()
        
        elif self.load_checkpoint(tag='brownian'):
            self._step_3_NVT_cold()
            self._step_4_NPT_cold()
            self._step_5_NPT_heating()
            self._step_6_NPT_unrestrained()
            self._step_7_production()
        
        elif self.load_checkpoint(tag='min'):
            self._step_2_Brownian()
            self._step_3_NVT_cold()
            self._step_4_NPT_cold()
            self._step_5_NPT_heating()
            self._step_6_NPT_unrestrained()
            self._step_7_production()
        
        else:
            self._step_1_energy_minimization()
            self._step_2_Brownian()
            self._step_3_NVT_cold()
            self._step_4_NPT_cold()
            self._step_5_NPT_heating()
            self._step_6_NPT_unrestrained()
            self._step_7_production()
        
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