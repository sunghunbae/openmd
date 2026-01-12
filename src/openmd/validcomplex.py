__all__ = ['ValidComplex',]


import io
import numpy as np

from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem

try:
    from openmm import app, unit

    from pdbfixer import PDBFixer

    from openff.toolkit.topology import Molecule
    from openmmforcefields.generators import SMIRNOFFTemplateGenerator

except ImportError:
    raise ImportError(
        "openmm, pdbfixer, and openff toolkit are required.\n"
        "-> mamba install openmm pdbfixer openmmforcefields openff-toolkit"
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
        "THR","TRP","TYR","VAL",
        }
        
    std_solvent_residues = {
        "HOH","NA", "K", "CL",
        }
    
    std_divalent_ion_residues = {
        "MG",
        }
    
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

        self.fixer = None

        self.residue_group = {}
        self.atom_group = {}
        self.protein_modeller = None
        self.ligand_modeller = None
        self.modeller = None
        self.restrained = []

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


    def _group_residues(self) -> None:
        groups: list[str] = ['protein', 'solvent', 'divalent', 'ligand']
        self.residue_group = {k:[] for k in groups}
        self.atom_group = {k:[] for k in groups}
        
        for res in self.fixer.topology.residues():
            if res.name in ValidComplex.std_protein_residues:
                self.residue_group['protein'].append(res)
                self.atom_group['protein'].extend(res.atoms())
            elif res.name in ValidComplex.std_solvent_residues:
                self.residue_group['solvent'].append(res)
                self.atom_group['solvent'].extend(res.atoms())
            elif res.name in ValidComplex.std_divalent_ion_residues:
                self.residue_group['divalent'].append(res)
                self.atom_group['divalent'].extend(res.atoms())        
            else:
                self.residue_group['ligand'].append(res)
                self.atom_group['ligand'].extend(res.atoms())
                if not self.quiet:
                    print(f"found a ligand residue {res}")


    def _add_restrained_atoms(self) -> None:
        restrained_non_protein_residues = set()
        for atom in self.topology.atoms():
            res = atom.residue.name
            if atom.element.symbol == 'H' or \
                res in ValidComplex.std_solvent_residues or \
                res in ValidComplex.std_divalent_ion_residues :
                continue
            self.restrained.append(atom.index)
            # just for reporting non-protein residues
            if res not in ValidComplex.std_protein_residues:
                restrained_non_protein_residues.add(res)
        print(f"restrained atoms total {len(self.restrained)}")
        print("restrained non-protein residues: " + ','.join(restrained_non_protein_residues))


    def _separate_protein_and_ligand(self) -> None:
        """Separate protein and ligand."""
        self._group_residues()
        
        # protein (including structural divalent ions)
        self.protein_modeller = app.Modeller(self.fixer.topology, self.fixer.positions)
        self.protein_modeller.delete(self.atom_group['solvent'])
        self.protein_modeller.delete(self.atom_group['ligand'])

        # ligand
        self.ligand_modeller = app.Modeller(self.fixer.topology, self.fixer.positions)
        self.ligand_modeller.delete(self.atom_group['solvent'])
        self.ligand_modeller.delete(self.atom_group['protein'])
        self.ligand_modeller.delete(self.atom_group['divalent'])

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
        self._add_restrained_atoms()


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