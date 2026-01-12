__all__ = ['UnbiasedMD',]


"""Unbiased Classical Molecular Dynamics"""

from pathlib import Path
from openmm import (
    app, 
    unit,
    Platform,
    LangevinMiddleIntegrator,
    LangevinIntegrator,
    BrownianIntegrator,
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


    def save_state(self, stage: int) -> None:
        tag = self.tags[stage]
        # Save the current state to an XML file (more portable than checkpoints)
        filename = (self.workdir / f'{self.prefix}_{tag}.xml').as_posix()
        self.simulation.saveState(filename)


    def load_state(self, stage: int) -> bool:
        tag = self.tags[stage]
        filename = (self.workdir / f'{self.prefix}_{tag}.xml').as_posix()
        if not filename.exists():
            return False
        # For loading a state (more portable)
        with open(filename, 'r') as f:
            self.simulation.loadState(f.read())
        return True


    def save_checkpoint(self, stage: int) -> None:
        tag = self.tags[stage]
        # Save an immediate binary checkpoint
        filename = (self.workdir / f'{self.prefix}_{tag}.cpt').as_posix()
        self.simulation.saveCheckpoint(filename)


    def load_checkpoint(self, stage: int) -> bool:
        tag = self.tags[stage]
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
        self.integrator = LangevinIntegrator(
                10 * unit.kelvin, 
                1 / unit.picosecond, 
                1 * unit.femtosecond))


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
        self.simulation = app.Simulation(self.topology, self.system, self.compound_integrator)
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


    def _resume_prod_simulation(self) -> bool:
        tag = self.tags[-1]
        # similar to load_checkpoint()
        filename = self.workdir / f'{self.prefix}_{tag}.cpt'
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

