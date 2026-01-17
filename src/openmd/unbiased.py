__all__ = ['UnbiasedMD',]


"""Unbiased Classical Molecular Dynamics"""

import logging
import numpy as np

from pathlib import Path
from importlib.metadata import version

from openmm import (
    app, 
    unit,
    Platform,
    LangevinIntegrator,
    MonteCarloBarostat,
    CustomExternalForce,
    XmlSerializer,
)

from .validcomplex import ValidComplex
from .utils import setup_logger


def is_cuda_available() -> bool:
    # Checks if the CUDA platform is available
    for i in range(Platform.getNumPlatforms()):
        if Platform.getPlatform(i).getName() == 'CUDA':
            return True
    return False


def is_opencl_available() -> bool:
    # Checks if the OpenCL platform is available
    for i in range(Platform.getNumPlatforms()):
        if Platform.getPlatform(i).getName() == 'OpenCL':
            return True
    return False


logger = logging.getLogger(__name__)


class UnbiasedMD:
    def __init__(self, 
                 complex: ValidComplex | Path | str, 
                 platform: str = 'CUDA', 
                 devices: str = '0',
                 quiet:  bool = False,
                 ) -> None:
        self.platform = None
        self.properties = {}
        self.workdir = None
        self.topology = None
        self.positions = None
        self.system = None
        self.integrator = None
        self.simulation = None

        self._set_platform(platform, devices)

        if isinstance(complex, ValidComplex):
            self.parent = complex.parent
            self.prefix = complex.prefix
            self.topology = complex.topology
            self.positions = complex.positions
            self.system = complex.system
            self._create_integrator()
            self._create_simulation()
            self.save_integrator()

        elif isinstance(complex, Path) or isinstance(complex, str):
            if isinstance(complex, Path):
                complex = complex.as_posix()
            self.parent : Path = Path(complex).parent
            self.prefix : str = Path(complex).stem
            if not self.load_system():
                raise FileNotFoundError(".._system.xml file is required.")
            if not self.load_complex():
                raise FileNotFoundError(".._complex.pdb file is required.")
            if not self.load_integrator():
                self._create_integrator()
                self.save_integrator()
            self._create_simulation()
        
        setup_logger(logger, self.parent, self.prefix, quiet=quiet)



    def _set_platform(self, platform: str, devices: str) -> None:
        # platforms: OpenCL, CUDA, CPU, or Reference
        if platform == 'CUDA' and is_cuda_available():
            self.platform = Platform.getPlatform('CUDA') 
            self.properties = {
                "DeviceIndex" : devices,
                "Precision" : "mixed", # single, mixed, double
                "DeterministicForces" : "true",
                }
        elif platform == 'OpenCL' and is_opencl_available():
            self.platform = Platform.getPlatform('OpenCL') 
            self.properties = {
                "DeviceIndex" : devices,
                "Precision" : "mixed", # single, mixed, double
                "DeterministicForces" : "true",
                }
        else:
            self.platform = Platform.getPlatform('CPU') 

        logger.info(f"OpenMM {version('openmm')} with {self.platform.getName()}")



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
    

    def save_system(self, hmr: bool = False) -> None:
        # system contains positional restraints (CustomExternalForce)
        if hmr:
            filename = self.parent / f"{self.prefix}_system_hmr.xml"
        else:
            filename = self.parent / f"{self.prefix}_system.xml"
        with open(filename, "w") as f:
            f.write(XmlSerializer.serialize(self.system))


    def load_system(self, hmr: bool = False) -> bool:
        if hmr:
            filename = self.parent / f"{self.prefix}_system_hmr.xml"
        else:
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


    def load_sim_env(self) -> bool:
        if not self.load_complex():
            return False
        if not self.load_system():
            return False
        if not self.load_integrator():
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
            1 * unit.femtosecond)
        self.integrator.setConstraintTolerance(1e-5)  # default is 1e-5
            

    def _create_simulation(self) -> None:
        """
        The CUDA Platform supports parallelizing a simulation across multiple GPUs. 
        To do that, set the DeviceIndex property to a comma separated list of values. 
        For example,
            properties["DeviceIndex"] = "0,1";
        This tells it to use both devices 0 and 1, splitting the work between them.
        """
        # check if posres is already in the system
        if not self._is_posres_found():
            raise ValueError('posres info missing in the system')
            # posres should be added to system before creating simulation       

        self.simulation = app.Simulation(
                self.topology, 
                self.system, 
                self.integrator,
                self.platform,
                self.properties,
                )

        self.simulation.context.setPositions(self.positions)
        
        logger.info(
            f"Simulation created "
            f"Atoms: {self.topology.getNumAtoms()}, "
            f"Residues: {self.topology.getNumResidues()}, "
            f"Chains: {self.topology.getNumChains()}, "
            f"Constraints: {self.simulation.system.getNumConstraints()}"
            )
        params = ','.join(list(self.simulation.context.getParameters().keys()))
        if params:
            logger.info(f"Parameters: {params}")
        self.list_forces()


    def _is_posres_found(self) -> bool:
        for force in self.system.getForces():
            if isinstance(force, CustomExternalForce) and \
                "k*periodicdistance" in force.getEnergyFunction():
                return True
        return False


    def _is_prod_stable(self) -> bool:
        T_prod = (self.temperature / unit.kelvin)
        dt_prod = (self.timestep / unit.femtosecond)
        self._change_temperature(temp=T_prod)
        self._change_integrator(temp=T_prod, friction=1.0, timestep=dt_prod)
        self._change_posres(k=0)
        try:
            self.simulation.step(1000)
        except:
            return False
        return True


    def _continue_pre_prod_equilibration(self, steps: int = 1000) -> None:
        logger.info(f"cont. pre-produciton equilibration {steps} steps")
        T_prod = (self.temperature / unit.kelvin)
        self._change_temperature(temp=T_prod)
        self._change_integrator(temp=T_prod, friction=1.0, timestep=1.0)
        self._change_posres(k=0)
        self.simulation.step(steps)


    def list_forces(self) -> None:
        for i, force in enumerate(self.system.getForces()):
            if isinstance(force, CustomExternalForce) and \
                "k*periodicdistance" in force.getEnergyFunction():
                params = []
                try:
                    for j in range(force.getNumGlobalParameters()):
                        k = force.getGlobalParameterName(j)
                        v = force.getGlobalParameterDefaultValue(j)
                        params.append(f"{k}={v} KJ/mol/nm^2")
                except AttributeError:
                    continue
                logger.info(f"Force {i}: {force.__class__.__name__} posres ({' ,'.join(params)})")
            else:
                logger.info(f"Force {i}: {force.__class__.__name__}")


    def _change_posres(self, k: float) -> None:
        self.simulation.context.setParameter("k", k * unit.kilojoules_per_mole / unit.nanometer**2)
        # This directly updates the parameter value in the Context, 
        # which is where the simulation state is held. 
        # No further update is needed.
        logger.info(f"posres k= {self._get_posres()} KJ/mol/nm^2")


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
            logger.info(f"velocities set from a Maxwell-Boltzmann distribution at {temp} K")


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
        logger.info("Barostat added")


    def _ramp_temperature(self, steps: int, start: float, end: float, dT: float = 10.0):
        num_ramps = int((end - start)/dT + 0.5) 
        steps_ramp = steps // num_ramps
        for i in range(num_ramps): # 0..59
            T = min(start + (i+1)*dT, end)
            self._change_temperature(T)
            self.simulation.step(steps_ramp)

    
    def _ramp_posres(self, steps: int, start: float, end: float, dk: float = -1.0):
        num_ramps = int((end - start)/dk + 0.5)
        steps_ramp = steps // num_ramps
        for i in range(num_ramps): # 0..19
            k = max(start + (i+1)*dk, end)
            self._change_posres(k)
            self.simulation.step(steps_ramp)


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
            logger.info(f"loaded checkpoint: {steps_done} done {remaining_steps} remaining")
            if remaining_steps > 0:
                # checkpoint does not remember posres.
                # but, production simulation does not use posres
                # so, posres is not added here.
                # checkpoint does not remember reporters.
                self.simulation.reporters.append(
                    app.CheckpointReporter(
                        (self.workdir / f'{self.prefix}_{self.tags[-1]}.cpt').as_posix(),
                        int(self.checkpoint_interval / self.timestep + 0.5),
                        ))
                self.simulation.reporters.append(
                    app.DCDReporter(
                        (self.workdir / f'{self.prefix}_{self.tags[-1]}.dcd').as_posix(),
                        int(self.trajectory_interval / self.timestep + 0.5),
                        append=True))
                self.simulation.reporters.append(
                    app.StateDataReporter(
                        (self.workdir / f'{self.prefix}_{self.tags[-1]}.ene').as_posix(),
                        int(self.state_data_interval / self.timestep + 0.5),
                        step=True,
                        potentialEnergy=True,
                        temperature=True,
                        volume=True,
                        density=True,
                        progress=True,
                        remainingTime=True,
                        speed=True,
                        totalSteps=self.steps,
                        append=True))
                # run simulations
                self.simulation.step(remaining_steps)
        return True


    def _get_runtime_precision(self) -> str:
        platform = self.simulation.context.getPlatform()
        return platform.getPropertyValue(self.simulation.context, "Precision")


    def _set_hmr(self, fs: float = 4.0) -> None:
        logger.info(f"Switching to HMR system for timestep of {fs} fs")

        # self.positions has not been updated since __init__()
        self.positions = self.simulation.context.getState(getPositions=True).getPositions()

        # self.system will be overwritten
        if not self.load_system(hmr=True):
            raise FileNotFoundError(".._system_hmr.xml file is required.")

        self.integrator = LangevinIntegrator(
            self.temperature,
            1 / unit.picosecond,
            fs * unit.femtosecond,
            )

        self.simulation = app.Simulation(
            self.topology,
            self.system,
            self.integrator,
            self.platform,
            self.properties,
            )

        # initialize Simulation from positions ONLY
        self.simulation.context.setPositions(self.positions)

        logger.info(
            f"Simulation re-created with HMR "
            f"Atoms: {self.topology.getNumAtoms()}, "
            f"Residues: {self.topology.getNumResidues()}, "
            f"Chains: {self.topology.getNumChains()}, "
            f"Constraints: {self.simulation.system.getNumConstraints()}"
            )
        self.list_forces()

        # short minimization (mandatory)
        self.simulation.minimizeEnergy(maxIterations=2000)
        logger.info(f"Energy minimization")

        # reinitialize velocities (mandatory)
        self.simulation.context.setVelocitiesToTemperature(self.temperature)
        logger.info(f"velocities set from a Maxwell-Boltzmann distribution at {self.temperature}")

        # barostat
        self.barostat = self._add_barostat(frequency=50.)

        # save checkpoint
        filename = (self.workdir / f'{self.prefix}_hmr.cpt').as_posix()
        self.simulation.saveCheckpoint(filename)
        logger.info(f"Checkpoint saved to {filename}")



    def diagnose(self) -> None:
        state = self.simulation.context.getState(
            getPositions=True, 
            getVelocities=True, 
            getForces=True, 
            getEnergy=True)

        positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        velocities = state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer/unit.picosecond)
        forces = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
    
        diagnostics = {
            'nan_positions': [],
            'nan_velocities': [],
            'nan_forces': [],
            'extreme_forces': [],
            'extreme_velocities': [],
            'close_contacts': [],
            'hydrogen_issues': []
        }
        
        # Check for NaN values
        for i in range(len(positions)):
            atom = list(self.topology.atoms())[i]
            
            if np.any(np.isnan(positions[i])):
                diagnostics['nan_positions'].append({
                    'index': i,
                    'atom': atom.name,
                    'residue': f"{atom.residue.name}{atom.residue.id}",
                    'element': atom.element.symbol if atom.element else 'Unknown'
                })
            
            if np.any(np.isnan(velocities[i])):
                diagnostics['nan_velocities'].append({
                    'index': i,
                    'atom': atom.name,
                    'residue': f"{atom.residue.name}{atom.residue.id}",
                    'element': atom.element.symbol if atom.element else 'Unknown'
                })
            
            if np.any(np.isnan(forces[i])):
                diagnostics['nan_forces'].append({
                    'index': i,
                    'atom': atom.name,
                    'residue': f"{atom.residue.name}{atom.residue.id}",
                    'element': atom.element.symbol if atom.element else 'Unknown'
                })
        
        # Check for extreme forces (> 10000 kJ/mol/nm)
        force_magnitudes = np.linalg.norm(forces, axis=1)
        extreme_force_idx = np.where(force_magnitudes > 10000)[0]
        
        for i in extreme_force_idx:
            atom = list(self.topology.atoms())[i]
            diagnostics['extreme_forces'].append({
                'index': i,
                'atom': atom.name,
                'residue': f"{atom.residue.name}{atom.residue.id}",
                'force_magnitude': force_magnitudes[i],
                'element': atom.element.symbol if atom.element else 'Unknown'
            })
        
        # Check for extreme velocities (> 100 nm/ps)
        velocity_magnitudes = np.linalg.norm(velocities, axis=1)
        extreme_vel_idx = np.where(velocity_magnitudes > 100)[0]
        
        for i in extreme_vel_idx:
            atom = list(self.topology.atoms())[i]
            diagnostics['extreme_velocities'].append({
                'index': i,
                'atom': atom.name,
                'residue': f"{atom.residue.name}{atom.residue.id}",
                'velocity_magnitude': velocity_magnitudes[i],
                'element': atom.element.symbol if atom.element else 'Unknown'
            })
        
        # Check for close contacts (< 0.05 nm)
        for i in range(len(positions)):
            for j in range(i+1, len(positions)):
                if not np.any(np.isnan(positions[i])) and not np.any(np.isnan(positions[j])):
                    dist = np.linalg.norm(positions[i] - positions[j])
                    if dist < 0.05:
                        atom_i = list(self.topology.atoms())[i]
                        atom_j = list(self.topology.atoms())[j]
                        diagnostics['close_contacts'].append({
                            'atom1_idx': i,
                            'atom2_idx': j,
                            'atom1': f"{atom_i.name}({atom_i.residue.name}{atom_i.residue.id})",
                            'atom2': f"{atom_j.name}({atom_j.residue.name}{atom_j.residue.id})",
                            'distance': dist
                        })
        
        # Check hydrogen-specific issues (relevant for HMR)
        system = self.simulation.system
        for i in range(system.getNumParticles()):
            atom = list(self.topology.atoms())[i]
            if atom.element and atom.element.symbol == 'H':
                mass = system.getParticleMass(i).value_in_unit(unit.dalton)
                if mass > 3.0:  # HMR typically uses ~3-4 Da for hydrogens
                    if i in extreme_force_idx or i < len(diagnostics['nan_forces']) and diagnostics['nan_forces']:
                        diagnostics['hydrogen_issues'].append({
                            'index': i,
                            'atom': atom.name,
                            'residue': f"{atom.residue.name}{atom.residue.id}",
                            'mass': mass,
                            'issue': 'Heavy hydrogen with extreme force/NaN'
                        })
        
        # Print summary
        print("=" * 60)
        print("OpenMM NaN Diagnostic Report")
        print("=" * 60)
        
        if diagnostics['nan_positions']:
            print(f"\n⚠️  Found {len(diagnostics['nan_positions'])} atoms with NaN positions:")
            for item in diagnostics['nan_positions'][:10]:
                print(f"   Atom {item['index']}: {item['atom']} ({item['element']}) in {item['residue']}")
        
        if diagnostics['nan_velocities']:
            print(f"\n⚠️  Found {len(diagnostics['nan_velocities'])} atoms with NaN velocities:")
            for item in diagnostics['nan_velocities'][:10]:
                print(f"   Atom {item['index']}: {item['atom']} ({item['element']}) in {item['residue']}")
        
        if diagnostics['nan_forces']:
            print(f"\n⚠️  Found {len(diagnostics['nan_forces'])} atoms with NaN forces:")
            for item in diagnostics['nan_forces'][:10]:
                print(f"   Atom {item['index']}: {item['atom']} ({item['element']}) in {item['residue']}")
        
        if diagnostics['extreme_forces']:
            print(f"\n⚠️  Found {len(diagnostics['extreme_forces'])} atoms with extreme forces (>10000 kJ/mol/nm):")
            for item in diagnostics['extreme_forces'][:10]:
                print(f"   Atom {item['index']}: {item['atom']} ({item['element']}) in {item['residue']}, F={item['force_magnitude']:.1f}")
        
        if diagnostics['extreme_velocities']:
            print(f"\n⚠️  Found {len(diagnostics['extreme_velocities'])} atoms with extreme velocities (>100 nm/ps):")
            for item in diagnostics['extreme_velocities'][:10]:
                print(f"   Atom {item['index']}: {item['atom']} ({item['element']}) in {item['residue']}, v={item['velocity_magnitude']:.1f}")
        
        if diagnostics['close_contacts']:
            print(f"\n⚠️  Found {len(diagnostics['close_contacts'])} close contacts (<0.05 nm):")
            for item in diagnostics['close_contacts'][:10]:
                print(f"   Atoms {item['atom1_idx']}-{item['atom2_idx']}: {item['atom1']} <-> {item['atom2']}, d={item['distance']:.4f} nm")
        
        if diagnostics['hydrogen_issues']:
            print(f"\n⚠️  Found {len(diagnostics['hydrogen_issues'])} problematic hydrogens with HMR:")
            for item in diagnostics['hydrogen_issues']:
                print(f"   Atom {item['index']}: {item['atom']} in {item['residue']}, mass={item['mass']:.2f} Da")
        
        print("\n" + "=" * 60)
        print("Recommendations:")
        print("=" * 60)
        
        if diagnostics['close_contacts']:
            print("• Close contacts detected - consider energy minimization")
        if diagnostics['extreme_forces']:
            print("• Extreme forces detected - reduce timestep or increase constraint tolerance")
        if diagnostics['hydrogen_issues']:
            print("• Heavy hydrogen issues - verify HMR parameters or reduce timestep to 2-3 fs")
        if diagnostics['extreme_velocities']:
            print("• Extreme velocities detected - system may be unstable, consider restarting")
        
        print("\n")