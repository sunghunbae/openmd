__all__ = ['ValidComplex',]


import io
import numpy as np

from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem


try:
    from openmm import app, unit
    from openmm import LangevinMiddleIntegrator
    from openmm import CustomExternalForce
    from openmm import MonteCarloBarostat
    from openmm import XmlSerializer

    from pdbfixer import PDBFixer

    from openff.toolkit.topology import Molecule
    from openmmforcefields.generators import SMIRNOFFTemplateGenerator

except ImportError:
    raise ImportError(
        "openmm, pdbfixer, and openff toolkit are required.\n"
        "Install with: mamba install openmm pdbfixer openff-toolkit openmmforcefields"
    )



class ValidComplex:
    """Class for preparing valid protein/ligand complex structure.
    
    Issues with OpenFold3 and OpenEye Spruce
        - OpenFold3 generates flat geometries instead of tetrahedral for undefined chiral center(s)
        - OpenFold3 does not generate hydrogen atoms
        - Spruce cannot assign either (S) nor (R) to these flat carbon atoms
        - Spruce arbitrarily assigns double bond when inferring structures from coordinates

    Issue with OpenForceField `Molecule.from_pdb_and_smiles()`
        - not robust enough
    """

    std_protein_residues = {
        "ALA","ARG","ASN","ASP","CYS","GLU","GLN","GLY",
        "HIS","ILE","LEU","LYS","MET","PHE","PRO","SER",
        "THR","TRP","TYR","VAL"
        }
    
    std_solvent_residues = {"HOH", "NA", "CL"}
    
    def __init__(self, 
                 in_file: str | Path, 
                 pH: float = 7.0, 
                 max_displacement: float = 0.5,
                 k: float = 1000.0,
                 max_iter: int = 500,                 
                 ):
        """Initialize class object.

        Args:
            in_file (str | Path): input complex structure in mmcif format.
            pH (float, optional): pH to be considered when adding hydrogens. Defaults to 7.0.
            max_displacement (float, optional): max displacement (in A) during restrained optimization. Defaults to 0.5.
            k (float, optional): force constant during restrained optimization. Defaults to 1000.0.
            max_iter (int, optional): max number of iteration in restrained optimization. Defaults to 500.
        """
        if isinstance(in_file, Path):
            in_file = in_file.as_posix()

        self.in_file : str = in_file
        self.parent : Path = Path(in_file).parent
        self.prefix : str = Path(in_file).stem
        self.mem_protein : io.StringIO = io.StringIO()
        self.mem_ligand : io.StringIO = io.StringIO()
        self.mem_ligand_charges: io.StringIO = io.StringIO()
        self.pH : float = pH
        self.quiet : bool = False
        
        # ligand
        self.smiles : str = ''
        self.rdmol : Chem.Mol = Chem.Mol()
        self.rdmolH : Chem.Mol = Chem.Mol() # with hydrogens and 3D coords
        self.atom_map : dict = {} # mapping from self.rdmol to source molecule
        self.source : Chem.Mol = Chem.Mol()
        self.off_mol : Molecule = Molecule()

        # optimization
        self.max_displacement: float = max_displacement
        self.k: float = k
        self.max_iter: int = max_iter

        self.protein_modeller = None
        self.ligand_modeller = None
        self.modeller = None
        self.topology = None
        self.positions = None
        self.system = None
        self.integrator = None
        self.simulation = None

        # start from scratch if simulation environment does not exist
        if not self.load_sim_env():
            self._add_missing_atoms()
            self._separate_protein_and_ligand()


    def _add_missing_atoms(self) -> None:
        """Add missing atoms such as OXT."""

        self.fixer = PDBFixer(filename=self.in_file)
        # fixer.findMissingResidues()
        self.fixer.missingResidues = {}  # bypass logic
        self.fixer.findMissingAtoms()
        self.fixer.addMissingAtoms()
        self.fixer.addMissingHydrogens(pH=self.pH)


    def _separate_protein_and_ligand(self) -> None:
        """Separate protein and ligand."""

        protein_residues = []
        ligand_residues = []
        
        for res in self.fixer.topology.residues():
            if res.name in ValidComplex.std_protein_residues:
                protein_residues.append(res)
            else:
                ligand_residues.append(res)
                if not self.quiet:
                    print(f"found a ligand residue {res}")

        self.protein_modeller = app.Modeller(self.fixer.topology, self.fixer.positions)
        self.protein_modeller.delete([a for res in ligand_residues for a in res.atoms()])

        self.ligand_modeller = app.Modeller(self.fixer.topology, self.fixer.positions)
        self.ligand_modeller.delete([a for res in protein_residues for a in res.atoms()])

        app.PDBFile.writeFile(
            self.protein_modeller.topology,
            self.protein_modeller.positions,
            self.mem_protein,
            keepIds=True
        )

        app.PDBFile.writeFile(
            self.ligand_modeller.topology,
            self.ligand_modeller.positions,
            self.mem_ligand,
            keepIds=False
        )
        # keepIds (optional): A boolean value (default is False). 
        # If True, the residue and chain IDs specified in the Topology are used; 
        # otherwise, new ones are generated. The caller is responsible 
        # for ensuring the IDs are PDB-compliant if this is set to True

        
    def _create_atom_map(self) -> dict:
        """Create atom map between self.rdmol and source molecule based on connectivity only."""

        target = Chem.RWMol(self.rdmol) # copy
        
        # Use SMARTS with any bonds (~)
        for b in target.GetBonds():
            b.SetBondType(Chem.BondType.SINGLE)
            b.SetIsAromatic(False)
        
        smarts = Chem.MolToSmarts(target).replace("-", "~")
        query = Chem.MolFromSmarts(smarts)
        
        match = self.source.GetSubstructMatch(query)
        if not match:
            raise ValueError("No connectivity match found")
            
        return dict(enumerate(match))


    def _import_coord(self) -> Chem.Mol:
        """Import 3D coordinates from source molecule."""

        target = Chem.RWMol(self.rdmol) # copy
        
        if not self.atom_map:
            self.create_atom_map(self.source)
            
        # Check if molecules have conformers
        if self.source.GetNumConformers() == 0:
            raise ValueError("Source molecule needs coordinates (conformers) first.")
    
        # Ensure the destination molecule has a writable conformer (add one if necessary)
        # The default behavior when setting positions is to add a conformer if none exists
        conf = target.GetConformer(0) if target.GetNumConformers() > 0 else Chem.Conformer(target.GetNumAtoms())
        
        # Iterate over the map numbers and copy positions
        for target_idx, source_idx in self.atom_map.items():
            # Get the position from the source conformer
            pos = self.source.GetConformer(0).GetAtomPosition(source_idx)
            # Set the position in the destination conformer
            conf.SetAtomPosition(target_idx, pos)
                
        # Add the conformer back to the molecule if a new one was created
        if target.GetNumConformers() == 0:
            target.AddConformer(conf, assignId=True)
    
        return target
        


    def _optimize(self) -> Chem.Mol:
        """Optimize the molecule using MMFF94 with positional restraints."""

        mol = Chem.AddHs(self.rdmol, addCoords=True)
        
        conf = mol.GetConformer()
        original_coords = np.array([conf.GetAtomPosition(i) for i in range(mol.GetNumAtoms())])

        # Get MMFF properties
        mmff_props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant='MMFF94')
        if mmff_props is None:
            raise ValueError("Could not get MMFF properties for molecule")
    
        # Create force field
        ff = AllChem.MMFFGetMoleculeForceField(mol, mmff_props, confId=0)
        if ff is None:
            raise ValueError("Could not create MMFF force field")

        # Add positional restraints
        restraint_count = 0
        for i in range(mol.GetNumAtoms()):
            atom = mol.GetAtomWithIdx(i)
            if atom.GetAtomicNum() > 1:
                ff.MMFFAddPositionConstraint(i, self.max_displacement, self.k)
                restraint_count += 1
    
        # Optimize
        initial_energy = ff.CalcEnergy()
        converged = ff.Minimize(maxIts=self.max_iter)
        final_energy = ff.CalcEnergy()
    
        # Calculate RMSD
        optimized_coords = np.array([mol.GetConformer().GetAtomPosition(i) for i in range(mol.GetNumAtoms())])
        rmsd = np.sqrt(np.mean(np.sum((original_coords - optimized_coords)**2, axis=1)))

        if not self.quiet:
            print(f"Added restraints to {restraint_count} atoms")
            print(f"Initial energy: {initial_energy:.2f} kcal/mol")
            print(f"Final energy: {final_energy:.2f} kcal/mol")
            print(f"RMSD from original: {rmsd:.3f} Å")
        
        return mol


    def fix_ligand(self, smiles: str) -> None:
        """Fix stereochemistry of ligand with restrained geometry optimization.

        Args:
            smiles (str): target SMILES.

        Returns:
            None
        """
        self.smiles = smiles
        self.rdmol = Chem.MolFromSmiles(smiles)
        self.source = Chem.MolFromPDBBlock(self.mem_ligand.getvalue(), removeHs=True, sanitize=False)
        self.atom_map = self._create_atom_map()
        self.rdmol = self._import_coord()
        self.rdmolH = self._optimize()


    def assign_ligand_charges(self, partial_charge_method: str ='am1bcc') -> None:
        """Assign ligand charges.

        Args:
            partial_charge_method (str, optional): charge assignment method. Defaults to 'am1bcc'.
        
        Returns:
            None
        """
        self.off_mol = Molecule.from_rdkit(self.rdmolH)
        self.off_mol.assign_partial_charges(partial_charge_method=partial_charge_method)
        self.off_mol.to_file(self.mem_ligand_charges, file_format='sdf')

        
    def _add_solvent(self) -> None:
        """Solvate simulation box using addSolvent()."""
        self.modeller.addSolvent(
            self.forcefield,
            model= self.solvent,
            padding= self.box_padding * unit.nanometer,
            ionicStrength= self.salt_conc * unit.molar,
            positiveIon= self.positive_ion,
            negativeIon= self.negative_ion
        )


    def build_system(self,
                    ff_ligand: str = "openff-2.2.1.offxml", # Sage
                    ff_protein: str = "amber/protein.ff14SB.xml",
                    ff_water: str = "amber/tip3p_standard.xml",
                    solvent: str = 'tip3p',
                    box_padding: float = 1.0,
                    salt_conc: float = 0.15, # 0.15 M
                    positive_ion: str = 'Na+',
                    negative_ion: str = 'Cl-',) -> None:
        """Build Openmm System object.

        Notes:
            System contains:
                - Particles (masses)
                - Forces (bonded, nonbonded, constraints, barostat, etc.)
                - Periodic box vectors
            But, it does NOT contain:
                - Atomic coordinates
                - Velocities
                - Integrator state
                - Random number seeds
                - Thermostat/barostat internal state
            So, saving only the System lets you rebuild a simulation, but not continue it.

        Args:
            ff_ligand (str, optional): forcefield for ligand. Defaults to "openff-2.2.1.offxml".
            ff_protein (str, optional): forcefield for protein. Defaults to "amber/protein.ff14SB.xml".
            ff_water (str, optional): forcefield for water. Defaults to "amber/tip3p_standard.xml".
            solvent (str, optional): solvent model. Defaults to 'tip3p'.
            box_padding (float, optional): simulation box solvation padding. Defaults to 1.0 nm.
            salt_conc (float, optional): salt concentration in M. Defaults to 0.15.
            positive_ion (str, optional): positive ion. Defaults to 'Na+'.
            negative_ion (str, optional): negative ion. Defaults to 'Cl-'.

        Returns:
            openmm.System: OpenMM SyStem object.
        """
        
        self.modeller = app.Modeller(
            self.protein_modeller.topology, 
            self.protein_modeller.positions,
            )

        # Add ligand
        self.modeller.add(
            self.off_mol.to_topology().to_openmm(), 
            self.off_mol.conformers[0].to_openmm(),
            )
        
        # force field
        self.forcefield = app.ForceField(ff_protein, ff_water)
        
        # load OpenFF ligand FF
        smirnoff = SMIRNOFFTemplateGenerator(molecules=[self.off_mol], forcefield=ff_ligand)
        
        self.forcefield.registerTemplateGenerator(smirnoff.generator)

        self.solvent = solvent
        self.box_padding = box_padding
        self.salt_conc = salt_conc
        self.positive_ion = positive_ion
        self.negative_ion = negative_ion
        self._add_solvent()

        self.system = self.forcefield.createSystem(
            self.modeller.topology,
            nonbondedMethod= app.PME,
            nonbondedCutoff= 1.0 * unit.nanometer,
            constraints= app.HBonds
        )

        self.topology = self.modeller.topology
        self.positions = self.modeller.positions


    def save_protein(self) -> None:
        """Save the fixed protein to a PDB file.

        Returns:
            None
        """
        filename = self.parent / f'{self.prefix}_protein.pdb'
        with open(filename, "w") as f:
            app.PDBFile.writeFile(
                self.protein_modeller.topology,
                self.protein_modeller.positions,
                f,
                keepIds=True
            )


    def save_ligand(self) -> None:
        """Save the optimized (charged) ligand to an SDF file.

        Returns: 
            None
        """
        if not self.rdmolH:
            raise ValueError("we may need to fix the ligand first. use fix_ligand()")
        
        filename = self.parent / f'{self.prefix}_ligand.sdf'

        if len(self.mem_ligand_charges.getvalue()) > 0:
            self.off_mol.to_file(filename, file_format='sdf')
        else:
            off_mol = Molecule.from_rdkit(self.rdmolH)
            off_mol.to_file(filename, file_format='sdf')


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
        # Create simulation
        self.simulation = app.Simulation(self.topology, self.system, self.integrator)
        self.simulation.context.setPositions(self.positions)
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
        filename = (self.workdir / f'{self.prefix}_{tag}.cpk').as_posix()
        self.simulation.saveCheckpoint(filename)


    def load_checkpoint(self, tag: str) -> bool:
        filename = self.workdir / f'{self.prefix}_{tag}.cpk'
        if not filename.exists():
            return False
        if not self.simulation:
            self.load_sim_env()

        # For loading a checkpoint (requires identical System/Platform/OpenMM)
        with open(filename, 'rb') as f:
            self.simulation.context.loadCheckpoint(f.read())
        return True


    def _impose_posres(self, tag='ini') -> None:
        # create a positional restraint force
        force = CustomExternalForce("k*periodicdistance(x, y, z, x0, y0, z0)^2")
        force.addGlobalParameter("k", self.posres_k * unit.kilocalories_per_mole/unit.angstrom**2)
        force.addPerParticleParameter("x0")
        force.addPerParticleParameter("y0")
        force.addPerParticleParameter("z0")
        
        restrained_residues = set()
        
        # add restrained atoms
        for atom in self.topology.atoms():
            res = atom.residue.name
            if atom.element.symbol == 'H' or res in ValidComplex.std_solvent_residues:
                continue
            i = atom.index
            pos = self.positions[i]
            force.addParticle(i, pos.value_in_unit(unit.nanometer))
            if res not in ValidComplex.std_protein_residues:
                restrained_residues.add(res)
        self.system.addForce(force)
        
        if not self.quiet:
            print(f"posres k={self.posres_k} kcal/(A**2 mol) on heavy atoms")
            print("posres on non-protein/non-solvent residues: " + ','.join(restrained_residues))

        self.save_checkpoint(tag)


    def _step_1_energy_minimization(self, tag: str = 'min') -> None:
        if self.load_checkpoint(tag):
            return
        
        # Minimize energy
        if not self.quiet:
            print("Energy minimization")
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


    def _step_2_NVT_warming_up(self, tag: str = 'nvt') -> None:
        if self.load_checkpoint(tag):
            return
        
        # NVT warm up
        if not self.quiet:
            print(f'NVT equilibration ({self.time_nvt_equi.in_units_of(unit.picosecond)}) / warming up')
        dT = 5.0 * unit.kelvin
        num_ramps = int(self.temperature / dT + 0.5)
        self.simulation.context.setVelocitiesToTemperature(dT)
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
        # 100 steps for every 5 degree increase
        steps_block = self.steps_nvt_equi // num_ramps
        for i in range(num_ramps): # 0..59
            T = min((i+1)*dT, self.temperature)
            self.integrator.setTemperature(T)
            self.simulation.step(steps_block)
        
        # remove reporter
        self.simulation.reporters.pop()
        self.save_checkpoint(tag)


    def _step_3_NPT_posres(self, tag: str = 'npt_posres') -> None:
        if self.load_checkpoint(tag):
            return
        
        if not self.quiet:
            print(f'NPT equilibration ({self.time_npt_equi.in_units_of(unit.picosecond)}) / posres')

        # Using Barostat means NPT simulation
        # default frequency value (25) might be too aggressive.
        # larger frequency means gentler volume changes
        self.barostat = self.system.addForce(
            MonteCarloBarostat(self.pressure, self.temperature,  100))
        self.simulation.context.reinitialize(preserveState=True)

        self.simulation.reporters.append(
            app.StateDataReporter(
                (self.workdir / f'{self.prefix}_{tag}.ene').as_posix(), 
                1000,
                step=True,
                potentialEnergy=True,
                temperature=True,
                volume=True,
                density=True))
        
        self.simulation.step(self.steps_npt_equi)
        
        self.simulation.reporters.pop()
        self.save_checkpoint(tag)

    
    def _step_3_NPT_releasing_posres(self, tag: str = 'npt_unrestrained') -> None:
        if self.load_checkpoint(tag):
            return
        
        if not self.quiet:
            print(f'NPT equilibration ({self.time_npt_equi.in_units_of(unit.picosecond)}) / releasing posres')

        # Using Barostat means NPT simulation
        # default frequency value (25) might be too aggressive.
        # larger frequency means gentler volume changes
        self.barostat = self.system.addForce(
            MonteCarloBarostat(self.pressure, self.temperature,  100))
        self.simulation.context.reinitialize(preserveState=True)

        self.simulation.reporters.append(
            app.StateDataReporter(
                (self.workdir / f'{self.prefix}_{tag}.ene').as_posix(), 
                1000,
                step=True,
                potentialEnergy=True,
                temperature=True,
                volume=True,
                density=True))
        
        # Releasing posres
        # 100 x 1 % decrease of POSRES force constant
        # end point should be zero
        num_ramps = 100
        dk = self.posres_k / float(num_ramps)
        steps_block = self.steps_npt_equi // num_ramps
        for i in range(num_ramps):
            k = min(self.posres_k - dk * (i+1), self.posres_k) * unit.kilocalories_per_mole/unit.angstrom**2
            self.simulation.context.setParameter('k', k)
            self.simulation.step(steps_block)
        
        self.simulation.reporters.pop()
        self.save_checkpoint(tag)


    def _step_4_production(self) -> None:
        # Production
        if not self.quiet:
            print(f"NPT production ({self.time_prod.in_units_of(unit.nanosecond)})")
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
                f"{'trajectory frames':<20}= {str(self.frames_trajectory):>9}"
            )
            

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
                self.trajectory_steps,
                step=True,
                potentialEnergy=True,
                temperature=True,
                volume=True,
                density=True))
        
        self.simulation.step(self.steps_prod)


    def run(self,
            temperature: float = 300.0,
            pressure: float = 1.0, 
            friction : float = 1.0,
            posres_k : float = 1000.0,
            timestep : float = 2.0,
            time_nvt_equi : float = 500.0,
            time_npt_equi : float = 2.0,
            time_prod : float = 10.0,
            report_interval : int = 1000,
            trajectory_interval : float = 100,
            checkpoint_interval : float = 100,
            workdir : str| Path | None = None):
        """Run multi-stage MD simulation.

        Args:
            temperature (float, optional): temperature in K. Defaults to 300.0.
            pressure (float, optional): pressure in bar. Defaults to 1.0.
            friction (float, optional): friction coefficient. Defaults to 1.0.
            posres_k (float, optional): force constant for positional restraints. Defaults to 1000.0.
            timestep (float, optional): timestep in femtosecond. Defaults to 2.0.
            time_nvt_equi (float, optional): NVT equilibration time in ps. Defaults to 500.0.
            time_npt_equi (float, optional): NPT equilibration time in ns. Defaults to 2.0.
            time_prod (float, optional): production time in ns. Defaults to 10.0.
            report_interval (int, optional): report interval steps. Defaults to 1000.
            trajectory_interval (float, optional): production trajectory interval time in ps. Defaults to 100.
            checkpoint_interval (float, optional): production checkpoint interval time in ps. Defaults to 100.
            workdir (str | Path | None, optional): output directory. Defaults to None (same directory as input).
        """
        if workdir is None:
            self.workdir = self.parent
        elif isinstance(workdir, str):
            self.workdir = Path(workdir)

        self.log_path = self.workdir / f'{self.prefix}.log'
        
        # production
        self.state_data_path = self.workdir / f'{self.prefix}.ene'
        self.checkpoint_path = self.workdir / f'{self.prefix}.cpt'
        self.trajectory_path = self.workdir / f'{self.prefix}.dcd'

        self.trajectory_interval = trajectory_interval * unit.picoseconds
        self.checkpoint_interval = checkpoint_interval * unit.picoseconds
        
        self.temperature = temperature * unit.kelvin
        self.pressure = pressure * unit.bar
        self.friction = friction / unit.picosecond
        self.timestep = timestep * unit.femtoseconds
        self.time_nvt_equi = time_nvt_equi * unit.picoseconds
        self.time_npt_equi = time_npt_equi * unit.nanoseconds
        self.time_prod = time_prod * unit.nanoseconds
        self.report_interval = report_interval # steps

        self.posres_k = posres_k # kilocalories_per_mole/angstrom**2

        self.steps_nvt_equi = int(self.time_nvt_equi / self.timestep + 0.5)
        self.steps_npt_equi = int(self.time_prod / self.timestep + 0.5)
        self.steps_prod = int(self.time_prod / self.timestep + 0.5)
        self.steps_trajectory = int(self.trajectory_interval / self.timestep + 0.5)
        self.steps_checkpoint = int(self.checkpoint_interval / self.timestep + 0.5)

        self.frames_trajectory = self.steps_prod // self.steps_trajectory

        # Test checkpoint
        if self.load_checkpoint(tag='npt_unrestrained'):
            self._step_4_production()

        if self.load_checkpoint(tag='npt_posres'):
            self._step_3_NPT_releasing_posres()
            self._step_4_production()

        elif self.load_checkpoint(tag='nvt'):
            self._step_3_NPT_posres()
            self._step_3_NPT_releasing_posres()
            self._step_4_production()

        elif self.load_checkpoint(tag='min'):
            self._step_2_NVT_warming_up()
            self._step_3_NPT_posres()
            self._step_3_NPT_releasing_posres()
            self._step_4_production()

        else:
            # Setup integrator
            self.integrator = LangevinMiddleIntegrator(
                self.temperature,
                self.friction,
                self.timestep,
            )
            
            # Create simulation
            self.simulation = app.Simulation(self.topology, self.system, self.integrator)
            self.simulation.context.setPositions(self.positions)
            self._impose_posres()
            self.save_sim_env()

            self._step_1_energy_minimization()
            self._step_2_NVT_warming_up()
            self._step_3_NPT_posres()
            self._step_3_NPT_releasing_posres()
            self._step_4_production()
        
        # Save final state
        if not self.quiet:
            print(f"\nSimulation complete! Trajectory saved to {self.prefix}.dcd")
        
        with open(workdir / f"{self.prefix}_final.pdb", "w") as f:
            positions = self.simulation.context.getState(getPositions=True).getPositions()
            app.PDBFile.writeFile(self.topology, positions, f)