import subprocess
import os
import sys
import re
import json

class PySCF_init_setup():

    """
    This class corresponds to the initial setup
    of a PySCF calculation.

    It reads a geometry and prepare the pyscf input file,
    torsion restraints and final output.
    
    !!!! WARNING !!!
    The 'wb97x_d3' functional only works on pyscf 2.7.0 and older, where the
    underscore spelling slipped past the dispersion blacklist and resolved to
    libxc HYB_GGA_XC_WB97X_D3 (XC part only, with no additive D3 term).
    pyscf 2.8+ blacklists both spellings, so on those versions use a supported
    name such as 'wb97x-d3bj' (wB97X-V XC + D3BJ). Set it via pyscf_opt_meth
    in poltype.ini. Note that this is a different functional: energies and
    optimized geometries will not match pre-2.8 wb97x_d3 results.

    Inputs:
        -   poltype_obj: poltype class object (class obj)
        -   cure_dir: path for the current directory (string)
        -   COM_file: initial file name (string)
        -   mol: molecule object (babel or rdkit mol obj)
        -   skip_error: Skip or not the errors when checking for failures (bool)
        -   charge: charge of the molecule (None or int)
        

    """

    def __init__(self,poltype_obj,cure_dir,COM_file,mol,\
                 skip_error,charge):

        self.pol_obj = poltype_obj
        self.mol_obj = mol
        self.init_data = {'topdir': cure_dir, 'COM_file': COM_file,
                          'skip_error': skip_error,
                          }
        self.mol_data_init = {'charge': charge}


    def read_Gauss_inp_coord(self):

        """
        This function reads the intitial coordinate from a gaussian 
        input file. 
        This is one is used only when running the optimization of the
        parent ligand.
        The coordinate and atom list are saved in two lists.
    
        """
    
        # Initialize the atom list and coordinate
        self.mol_data_init['Atoms_list'] = []
        self.mol_data_init['Atoms_coord'] = []

        # The geometry block follows the "charge multiplicity" line and
        # ends at the next blank line. Matching any 4-word line instead
        # would also pick up a route line such as
        # "#P opt=(...) MP2/6-31G* MaxDisk=10GB".
        with open(f"{self.init_data['topdir']}/{self.init_data['COM_file']}", 'r') as f:
            lines = f.read().splitlines()

        start = None
        for i, line in enumerate(lines):
            if re.match(r'^\s*-?\d+\s+\d+\s*$', line):
                start = i + 1
                break
        if start is None:
            raise ValueError(f"No charge/multiplicity line found in {self.init_data['COM_file']}")

        for line in lines[start:]:
            L = line.split()
            if len(L) == 0:
                break
            self.mol_data_init['Atoms_list'].append(L[0])
            self.mol_data_init['Atoms_coord'].append([float(i) for i in L[1:4]])

        return


    def write_xyz(self,name):

        """
        This function writes a standard xyz file to be used as 
        input geometry for PySCF.
        The coordinates are taken from either a Gaussian .com 
        or tinker xyz file.

        Inputs:
            -   name: Name to give to the xyz file to be written (string)

        """

        # Define the PySCF input xyz file name
        self.PySCF_inp_xyz = f"{self.init_data['COM_file'].strip('.com')}_{name}.xyz"

        # Write the xyz file
        with open(f"{self.init_data['topdir']}/{self.PySCF_inp_xyz}", 'w') as f:
            f.write(f"{len(self.mol_data_init['Atoms_coord'])}\n\n")
            for A,C in zip(self.mol_data_init['Atoms_list'],self.mol_data_init['Atoms_coord']):
                f.write(f'{A:3s} {C[0]:9.6f} {C[1]:9.6f} {C[2]:9.6f}\n')

        return


    def write_geometric_tor_const(self,name,tor_const, tor_angle=None):

        """
        This function writes the torsion constraint file in the 
        GeomeTRIC file format. This file is being used by PySCF.

        Inputs:
            -   name: Name to give to the constraint file to be written (string)
            -   tor_const: the torsion atom index to be constrained (list of list)
            -   tor_angle: torsion angle to constrained (list of float)

        """

        # Define the PySCF constraint file name
        self.PySCF_inp_const = f"PySCF_{name}_constraint.txt"

        # Write the constraint file using the given torsion index
        # and tor angle, or by calculting it
        with open(f"{self.init_data['topdir']}/{self.PySCF_inp_const}", 'w') as f:
            f.write('$set\n')
            for i,tor in enumerate(tor_const):
                if tor_angle == None:
                    angle = self.mol_obj.GetTorsion(tor[0], tor[1], tor[2], tor[3]) % 360
                else:
                    angle = tor_angle[i]
                f.write(f'dihedral {tor[0]} {tor[1]} {tor[2]} {tor[3]} {angle:3.4f}\n')

        return


    def write_PySCF_input(self,is_opt=True,is_frag=False,method=None,basis=None,pcm=True,iodinebasis=None):

        """
        This function writes the PySCF job file (JSON) read by pyscf_driver.py.
        The input depends on: 
            - Is the molecule the parent ligand or a fragment
            - Is it an optimization or single point
            - Is the job in PCM or gas phase

        Without method/basis/pcm given, the job is the PCM job Poltype has
        always run here: pyscf_opt_meth, UKS, density fitting, PCM.

        Inputs:
            -   is_opt: is it an optimization (bool)
            -   is_frag: is the molecule a fragment (bool)
            -   method: QM method; defaults to pyscf_opt_meth (string or None)
            -   basis: basis set; defaults as described below (string or None)
            -   pcm: run with the PCM solvent model (bool)
            -   iodinebasis: basis set for iodine, if the molecule has any
                (string or None)

        """

        # If the molecule us a fragment
        if is_frag:

            # Need to add pyscf in the input file name to make sure
            # that it is properly submitted per poltype.call_subsystem
            self.PySCF_inp_file = f"{self.init_data['COM_file']}_pyscf.json"

            # Remove pyscf in the log name for SP calculation 
            if is_opt:
                self.PySCF_out_file = f"{self.init_data['COM_file']}_pyscf.log"
            else:
                self.PySCF_out_file = f"{self.init_data['COM_file']}.log"
        else:
            self.PySCF_inp_file = f"{self.init_data['COM_file'].strip('.com')}_pyscf.json"
            self.PySCF_out_file = f"{self.init_data['COM_file'].strip('.com')}_pyscf.log" 

        # Define the basis used for QM
        if basis is None:
            if is_opt and not is_frag:
                basis = self.pol_obj.optbasisset
            elif is_frag:
                basis = self.pol_obj.torspbasisset
            else:
                self.pol_obj.WriteToLog('PySCF is not set up to run single point QM for parent ligand\n Talk to a developer\n\n')
                raise Exception('PySCF is not set up to run single point QM for parent ligand\n Talk to a developer\n\n')

        if method is None:
            method = self.pol_obj.pyscf_opt_meth

        # PySCF has no MP2 gradients with PCM; PCM optimizations then use
        # pyscf_opt_meth, as the PCM optimizations here always have.
        if is_opt and pcm and method.strip().upper() == 'MP2':
            self.pol_obj.WriteToLog(f'WARNING: MP2 optimizations with PCM are not available in PySCF; '
                                    f'using {self.pol_obj.pyscf_opt_meth} for this optimization.')
            method = self.pol_obj.pyscf_opt_meth

        if iodinebasis:
            basis = basis_for(basis, iodinebasis, self.mol_obj)

        # Define the charge of the molecule 
        # Either given as input or determine with mol object
        if self.mol_data_init['charge'] == None:
            charge = self.mol_obj.GetTotalCharge()
        else:
            charge = self.mol_data_init['charge']

        job = {
            'task': 'opt' if is_opt else 'sp',
            'xyz': self.PySCF_inp_xyz,
            'charge': int(charge),
            # Multiplicity of the molecule is 2S+1, PySCF wants 2S
            'spin': int(self.mol_obj.GetTotalSpinMultiplicity())-1,
            'method': method,
            'basis': basis,
            # The PCM jobs have always been run unrestricted (outside use_pyscf)
            'reference': 'unrestricted' if (pcm and not getattr(self.pol_obj, 'use_pyscf', False)) else 'auto',
            'density_fit': True,
            'solvent': None,
            'device': getattr(self.pol_obj, 'pyscf_device', 'auto'),
            'max_memory_mb': memory_in_mb(self.pol_obj.maxmem),
            'num_threads': int(self.pol_obj.numproc) if self.pol_obj.numproc else None,
        }
        if pcm:
            job['solvent'] = {'method': self.pol_obj.pyscf_sol_imp,
                              'eps': float(self.pol_obj.pyscf_sol_eps)}

        # Optimization settings passed to GeomeTRIC
        if is_opt:
            job['constraints'] = self.PySCF_inp_const
            job['maxsteps'] = int(self.pol_obj.optmaxcycle)
            # The same thresholds as the psi4 (geomeTRIC) optimizations
            if self.pol_obj.optconvergence == 'LOOSE':
                job['convergence'] = {'convergence_energy': 1e-4,
                                      'convergence_grms': 1.7e-3,
                                      'convergence_gmax': 2.5e-3,
                                      'convergence_drms': 6.7e-3,
                                      'convergence_dmax': 1.0e-2}
            elif self.pol_obj.optconvergence == 'VERYLOOSE':
                job['convergence'] = {'convergence_energy': 2e-4,
                                      'convergence_grms': 1.7e-3,
                                      'convergence_gmax': 2.5e-3,
                                      'convergence_drms': 1.0e-1,
                                      'convergence_dmax': 2.0e-1}
            elif self.pol_obj.optconvergence == 'NULL':
                job['convergence'] = {'convergence_energy': 2e-4,
                                      'convergence_grms': 1.0,
                                      'convergence_gmax': 1.0,
                                      'convergence_drms': 1.0e-1,
                                      'convergence_dmax': 2.0e-1}
            else:
                job['convergence'] = None

        with open(f"{self.init_data['topdir']}/{self.PySCF_inp_file}", 'w') as f:
            json.dump(job, f, indent=2)

        return


    def run_command(self):

        """
        Command that runs the job with pyscf_driver.py.
        The output log must stay the last word of the command:
        poltype.call_subsystem opens it as the job's stdout.

        """

        return driver_command(f'{self.init_data["topdir"]}/{self.PySCF_inp_file}',
                              f'{self.init_data["topdir"]}/{self.PySCF_out_file}')


def driver_command(jobfile, logfile):

    """
    Command that runs one job file with pyscf_driver.py.
    The output log must stay the last word of the command:
    poltype.call_subsystem opens it as the job's stdout, and it
    recognizes PySCF jobs by 'pyscf' in the command.

    """

    driver = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pyscf_driver.py')
    return f'{sys.executable} {driver} {jobfile} &> {logfile}'


def basis_for(basis, iodinebasis, mol):

    """
    Basis set entry for a job: the basis set name, or, when the molecule
    contains iodine, a dict that gives iodine its own (def2) basis set, as
    optimization.WritePsi4BasisBlock does for psi4.

    """

    if 'I ' in mol.GetSpacedFormula():
        return {'default': basis, 'I': iodinebasis}
    return basis


def write_density_job(poltype, jobfile, xyzfile, fchkfile, method, basis, iodinebasis, mol, charge,
                      task='density', **extra):

    """
    Write the job file of a gas phase single point that writes the density
    to a Gaussian style fchk file (task "density" of pyscf_driver.py), or
    that also evaluates the ESP on a grid (task "esp").
    Used for the DMA single point (GDMA reads the fchk file) and the ESP
    single point.

    Inputs:
        -   jobfile: job file to write; the job runs in its directory (string)
        -   xyzfile: geometry, xyz file in Angstrom (string)
        -   fchkfile: fchk file the job writes (string)
        -   method, basis, iodinebasis: QM level (string)
        -   mol: openbabel molecule (spin multiplicity, iodine check)
        -   charge: total charge (int)
        -   task: "density" or "esp" (string)
        -   extra: further job keys; file paths among them (grid, esp_out,
            save_density, density_file) are made absolute

    """

    job = {
        'task': task,
        'xyz': os.path.abspath(xyzfile),
        'fchk': os.path.abspath(fchkfile) if fchkfile else None,
        'charge': int(charge),
        # Multiplicity of the molecule is 2S+1, PySCF wants 2S
        'spin': int(mol.GetTotalSpinMultiplicity()) - 1,
        'method': method,
        'basis': basis_for(basis, iodinebasis, mol),
        'reference': 'auto',
        'density_fit': True,
        'solvent': None,
        'device': getattr(poltype, 'pyscf_device', 'auto'),
        'max_memory_mb': memory_in_mb(poltype.maxmem),
        'num_threads': int(poltype.numproc) if poltype.numproc else None,
    }
    for key, value in extra.items():
        if key in ('grid', 'esp_out', 'save_density', 'density_file') and value:
            value = os.path.abspath(value)
        job[key] = value
    with open(jobfile, 'w') as f:
        json.dump(job, f, indent=2)
    return


def memory_in_mb(maxmem):

    """
    Convert a Poltype memory string (e.g. '20GB', '500MB') to MB.
    Returns 4000 when it cannot be read.

    """

    if maxmem is None:
        return 4000
    m = re.match(r'\s*([\d.]+)\s*([KMGT]?)B?\s*$', str(maxmem).upper())
    if m is None:
        return 4000
    factor = {'': 1e-6, 'K': 1e-3, 'M': 1, 'G': 1000, 'T': 1e6}[m.group(2)]
    return max(int(float(m.group(1)) * factor), 500)

    
class PySCF_post_run():

    """
    This class corresponds to the PySCF post run analysis.
    For now, it only grabs the optimized geometry.
    The SP energy grab is done in torsionfit.py file

    Inputs:
        -   poltype_obj: poltype class object (class obj)
        -   cure_dir: path for the current directory (string)
        -   output_file: name of the pyscf outptu file (string)
        -   mol_obj: molecule object (babel or rdkit mol obj)

    """


    def __init__(self,poltype_obj,cure_dir,output_file,mol_obj):

        self.pol_obj = poltype_obj
        self.topdir = cure_dir
        self.out_file = output_file
        self.mol_obj = mol_obj


    def read_out(self):

        """
        This function reads the optimized structure in the 
        PySCF output file and write in a standard xyz format

        """

        # Use grep to get the optimized geometry
        val = subprocess.check_output(f"grep -A {self.mol_obj.NumAtoms()} 'Final optimized structure' {self.topdir}/{self.out_file}",shell=True)
        Geom = val.decode("utf-8").split()

        # Define the final optimized xyz file 
        self.final_opt_xyz = f"{self.out_file.split('.log')[0]}.xyz"

        # Write the optimized coordinate
        start = 3
        with open(f'{self.topdir}/{self.final_opt_xyz}', 'w') as file_1:
            file_1.write(f'{self.mol_obj.NumAtoms()}\n\n')
            for i in range(0,len(Geom[3:]),4):
                end = start + 4
                file_1.write(f'{" ".join([j for j in Geom[start:end]])}\n')
                start = end
        
        return 
