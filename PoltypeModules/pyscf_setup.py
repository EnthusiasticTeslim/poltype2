#!/usr/bin/env python
"""
PySCF / gpu4pyscf backend of Poltype (use_pyscf).

This module has three parts:

    1. Job setup (PySCF_init_setup, PySCF_post_run, write_density_job, ...):
       imported by Poltype to write the JSON job files, the command that runs
       them, and to read the results.
    2. Gaussian fchk writer (write_fchk): the DMA density for GDMA.
    3. Job runner (main): run as a script, one job per call,

           python pyscf_setup.py job_pyscf.json &> job_pyscf.log

       PySCF itself is only imported here, inside the job runner functions,
       so importing this module from Poltype stays cheap.

Job runner
----------
Run one PySCF / gpu4pyscf job for Poltype.

Usage:
    python pyscf_setup.py job_pyscf.json

The job file is written by PySCF_init_setup (or write_density_job). Relative paths in it
are resolved against the directory of the job file. Everything printed here
ends up in the job log that Poltype polls, so the log has to follow the
conventions poltype.CheckNormalTermination relies on:

    - "Normal Termination" is printed once the job has finished and its
      results are in the log.
    - Any failure prints a line starting with "Error:" so the job is flagged
      at once instead of waiting for the log to go stale.
    - Nothing else printed may contain the word "error", since any such line
      marks the job as failed. geomeTRIC chatter (including its own
      "Converged!" line) therefore goes to a separate *_geometric.log file.

Results printed for Poltype:
    - "Final optimized structure:" followed by one "El x y z" line per atom
      (Angstrom); read by PySCF_post_run.read_out.
    - "Final Energy: <Hartree>"; read by torsionfit.ParsePYSCFEnergyLog.
    - "density" task: "<X> Dipole Moment: [D]" followed by
      "X: x Y: y Z: z Total: t" (about the centre of mass), the format
      electrostaticpotential.GrabQMDipoles reads from psi4 logs.

Job keys:
    task          "opt", "sp", "density" (single point that writes the
                  density, the relaxed one for MP2, to a Gaussian fchk file
                  for GDMA), or "esp" (the same, plus the electrostatic
                  potential on a grid, for the multipole fit)
    xyz           input geometry, xyz file in Angstrom; "density" and "esp"
                  move the centre of mass to the origin, as psi4 does
    fchk          fchk file to write ("density", "esp"), or null
    save_density  "density"/"esp": also save the density (.npz) here
    density_file  "esp": use this saved density if it is for the same
                  geometry and level, instead of running the single point
    task "wbo"    SCF single point printing Wiberg-Lowdin bond indices in
                  psi4's layout (fragmenter, HF/MINIX)
    grid, esp_out "esp": grid points (Angstrom, "x y z" per line) and the
                  file to write the potential to (atomic units, one value
                  per line), i.e. psi4's grid.dat and grid_esp.dat
    charge, spin  total charge and 2S
    method        Poltype method name: "MP2", "HF", or a DFT functional
    basis         basis set name, or {"default": name, "I": name} to give
                  some elements their own basis set
    reference     "auto" (restricted for closed shell) or "unrestricted"
    density_fit   use density fitting for the SCF (ignored for MP2)
    solvent       null, or {"method": "IEF-PCM", "eps": 78.3553}
    device        "auto", "gpu" or "cpu"
    constraints   geomeTRIC constraints file (opt only), or null
    maxsteps      maximum optimization steps (opt only)
    convergence   dict of geomeTRIC convergence_* settings, or null
    max_memory_mb, num_threads   resources
"""

import subprocess
import os
import sys
import re
import json
import time
import traceback

import numpy as np


##############################################################################
# Job setup (imported by Poltype)
##############################################################################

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
        This function writes the PySCF job file (JSON) read by the job runner below (main).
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
        Command that runs the job with the job runner (main) of this module.
        The output log must stay the last word of the command:
        poltype.call_subsystem opens it as the job's stdout.

        """

        return driver_command(f'{self.init_data["topdir"]}/{self.PySCF_inp_file}',
                              f'{self.init_data["topdir"]}/{self.PySCF_out_file}')


def driver_command(jobfile, logfile):

    """
    Command that runs one job file with this module as a script (main).
    The output log must stay the last word of the command:
    poltype.call_subsystem opens it as the job's stdout, and it
    recognizes PySCF jobs by 'pyscf' in the command.

    """

    driver = os.path.abspath(__file__)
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
    to a Gaussian style fchk file (task "density" of the job runner), or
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


##############################################################################
# Gaussian fchk writer (DMA density for GDMA)
##############################################################################
#
# Write a Gaussian formatted checkpoint (.fchk) file from a PySCF molecule and
# density matrix.
#
# Poltype reads the DMA wavefunction with GDMA, which takes a Gaussian fchk
# file: the basis set (shells, exponents, contraction coefficients), and a
# "Total <X> Density" block, which the GDMA input names with
# "density SCF" or "density MP2". With Gaussian this file comes from formchk,
# with Psi4 from its fchk() function. This module plays that part for PySCF.
#
# Gaussian's AO conventions differ from PySCF's in two ways, both handled here:
#
#     - Order of the functions in a shell.
#         pure d:  d0, d+1, d-1, d+2, d-2        (PySCF: d-2 .. d+2)
#         cart d:  xx, yy, zz, xy, xz, yz        (PySCF: xx, xy, xz, yy, yz, zz)
#       and likewise for f and g; see _CART_ORDER.
#     - Normalization. Every Gaussian basis function has unit norm. PySCF's
#       Cartesian d, f and g functions do not (only x^l-type radial
#       normalization is applied), so the density is rescaled by the norms.
#
# PySCF shells with several contractions sharing one set of exponents (general
# contraction, as in cc-pVXZ) are written as one Gaussian shell per contraction.
# The AO order is unchanged by this, since PySCF stores the functions of a
# shell contraction by contraction.

# Position (in PySCF's order) of each function of a shell, in Gaussian's order.
_CART_ORDER = {
    0: [0],
    1: [0, 1, 2],
    2: [0, 3, 5, 1, 2, 4],
    # xxx, yyy, zzz, xxy, xxz, xyy, yyz, xzz, yzz, xyz: the order GDMA reads
    # (found by probing GDMA one function at a time); it is not the Molden order.
    3: [0, 6, 9, 1, 2, 3, 7, 5, 8, 4],
    4: [0, 10, 14, 1, 2, 6, 11, 9, 13, 3, 5, 12, 4, 7, 8],
}


def isotope_masses(mol):
    """
    Mass of the most abundant isotope of each atom, as psi4 and Gaussian use.
    (mol.atom_mass_list(isotope_avg=False) gives integer mass numbers.)
    """
    from pyscf.data import elements
    return np.array([elements.COMMON_ISOTOPE_MASSES[elements.charge(s)] for s in mol.elements])


def _pure_order(l):
    if l == 1:
        # PySCF orders p functions as x, y, z, as Gaussian does
        return [0, 1, 2]
    idx = [l]
    for m in range(1, l + 1):
        idx += [l + m, l - m]
    return idx


def ao_permutation(mol):
    """Index array p such that ao_gaussian[i] = ao_pyscf[p[i]]."""
    perm = []
    off = 0
    for ib in range(mol.nbas):
        l = mol.bas_angular(ib)
        if mol.cart:
            if l not in _CART_ORDER:
                raise ValueError(f'Cartesian shells with l={l} cannot be written to fchk')
            order = _CART_ORDER[l]
        else:
            order = _pure_order(l)
        n = len(order)
        for _ in range(mol.bas_nctr(ib)):
            perm.extend(off + i for i in order)
            off += n
    assert off == mol.nao_nr()
    return np.array(perm)


def shell_data(mol):
    """Gaussian shell description of mol's basis set."""
    types, nprims, atoms, exps, coefs, coords = [], [], [], [], [], []
    for ib in range(mol.nbas):
        l = mol.bas_angular(ib)
        es = mol.bas_exp(ib)
        cs = mol.bas_ctr_coeff(ib)      # coefficients of normalized primitives
        ia = mol.bas_atom(ib)
        for ic in range(mol.bas_nctr(ib)):
            # Gaussian: s=0, p=1, cart d=2, pure d=-2, ...
            types.append(l if (mol.cart or l < 2) else -l)
            nprims.append(len(es))
            atoms.append(ia + 1)
            exps.extend(es)
            coefs.extend(cs[:, ic])
            coords.extend(mol.atom_coord(ia))
    return types, nprims, atoms, exps, coefs, coords


def to_gaussian_ao(mol, mat, axis=(0, 1)):
    """Re-express an AO-basis matrix in Gaussian's AO order and normalization."""
    perm = ao_permutation(mol)
    norm = np.sqrt(mol.intor_symmetric('int1e_ovlp').diagonal())
    out = np.asarray(mat)
    for ax in axis:
        shape = [1] * out.ndim
        shape[ax] = -1
        out = out * norm.reshape(shape)
        out = np.take(out, perm, axis=ax)
    return out


class _Writer:
    def __init__(self, f):
        self.f = f

    def int(self, label, value):
        self.f.write(f'{label:<40s}   I     {int(value):12d}\n')

    def real(self, label, value):
        self.f.write(f'{label:<40s}   R     {float(value):22.15E}\n')

    def ints(self, label, values):
        values = list(values)
        self.f.write(f'{label:<40s}   I   N={len(values):12d}\n')
        for i in range(0, len(values), 6):
            self.f.write(''.join(f'{int(v):12d}' for v in values[i:i + 6]) + '\n')

    def reals(self, label, values):
        values = np.asarray(values, dtype=float).ravel()
        self.f.write(f'{label:<40s}   R   N={len(values):12d}\n')
        for i in range(0, len(values), 5):
            self.f.write(''.join(f'{v:16.8E}' for v in values[i:i + 5]) + '\n')


def _lower_triangle(mat):
    idx = np.tril_indices(mat.shape[0])
    # Gaussian stores the lower triangle row by row
    return mat[idx]


def write_fchk(filename, mol, densities, energy=None, mo_coeff=None, mo_energy=None,
               title='Generated by Poltype (PySCF)', method='SCF', basis_name=''):
    """
    Write a formatted checkpoint file.

    densities: dict mapping fchk density names to AO density matrices in
               PySCF's basis, e.g. {'Total SCF Density': dm,
               'Total MP2 Density': dm_mp2, 'Spin SCF Density': dm_a - dm_b}.
    mo_coeff, mo_energy: optional orbitals; for an unrestricted reference
               pass (alpha, beta) tuples.
    """
    nelec_a, nelec_b = mol.nelec
    types, nprims, atoms, exps, coefs, coords = shell_data(mol)
    nao = mol.nao_nr()
    lmax = max(abs(t) for t in types)
    pure_d = 0 if (not mol.cart) else 1
    pure_f = 0 if (not mol.cart) else 1

    with open(filename, 'w') as f:
        w = _Writer(f)
        f.write(f'{title[:72]}\n')
        f.write(f'{"SP":<10s}{method[:30]:<30s}{basis_name[:30]:<30s}\n')
        w.int('Number of atoms', mol.natm)
        w.int('Charge', mol.charge)
        w.int('Multiplicity', mol.spin + 1)
        w.int('Number of electrons', nelec_a + nelec_b)
        w.int('Number of alpha electrons', nelec_a)
        w.int('Number of beta electrons', nelec_b)
        w.int('Number of basis functions', nao)
        w.int('Number of independent functions', nao)
        w.ints('Atomic numbers', [mol.atom_charge(i) + mol.atom_nelec_core(i)
                                  for i in range(mol.natm)])
        # With an ECP the nuclear charge is the effective (valence) charge
        w.reals('Nuclear charges', mol.atom_charges().astype(float))
        w.reals('Current cartesian coordinates', mol.atom_coords(unit='Bohr'))
        masses = isotope_masses(mol)
        w.ints('Integer atomic weights', np.rint(masses))
        w.reals('Real atomic weights', masses)
        w.int('Number of primitive shells', len(exps))
        w.int('Number of contracted shells', len(types))
        w.int('Pure/Cartesian d shells', pure_d)
        w.int('Pure/Cartesian f shells', pure_f)
        w.int('Highest angular momentum', lmax)
        w.int('Largest degree of contraction', max(nprims))
        w.ints('Shell types', types)
        w.ints('Number of primitives per shell', nprims)
        w.ints('Shell to atom map', atoms)
        w.reals('Primitive exponents', exps)
        w.reals('Contraction coefficients', coefs)
        w.reals('Coordinates of each shell', coords)
        if energy is not None:
            w.real('Total Energy', energy)
        if mo_coeff is not None:
            if isinstance(mo_coeff, (tuple, list)) or np.asarray(mo_coeff).ndim == 3:
                spins = [('Alpha', mo_coeff[0], mo_energy[0]), ('Beta', mo_coeff[1], mo_energy[1])]
            else:
                spins = [('Alpha', mo_coeff, mo_energy)]
            for name, c, e in spins:
                c = to_gaussian_ao(mol, c, axis=(0,))
                w.reals(f'{name} Orbital Energies', e)
                # one block of nao coefficients per orbital
                w.reals(f'{name} MO coefficients', np.asarray(c).T)
        for label, dm in densities.items():
            w.reals(label, _lower_triangle(to_gaussian_ao(mol, dm)))


##############################################################################
# Job runner: python pyscf_setup.py job_pyscf.json
##############################################################################

def log(msg=''):
    print(msg, flush=True)


def ensure_dispersion_libraries():
    """
    pyscf-dispersion loads its DFT-D3/D4 libraries with
    numpy.ctypeslib.load_library(name) and no directory; NumPy 2.x requires
    the directory (TypeError: missing 'loader_path'), and some installs ship
    the libraries outside the package (e.g. conda-forge simple-dftd3 and
    dftd4 put libs-dftd3 and libdftd4 in <env>/lib). Wrap load_library so a
    call without a directory searches the pyscf/dispersion package, then the
    environment's lib directory. Calls that give a directory are unchanged.
    """
    import numpy as np
    original = np.ctypeslib.load_library
    if getattr(original, '_poltype_wrapped', False):
        return

    def load_library(libname, loader_path=None):
        if loader_path is not None:
            return original(libname, loader_path)
        import importlib.util
        dirs = []
        spec = importlib.util.find_spec('pyscf')
        if spec and spec.submodule_search_locations:
            dirs.append(os.path.join(list(spec.submodule_search_locations)[0], 'dispersion'))
        dirs.append(os.path.join(sys.prefix, 'lib'))
        err = None
        for d in dirs:
            try:
                return original(libname, d)
            except OSError as exc:
                err = exc
        raise OSError(f'{libname} not found in {dirs}') from err

    load_library._poltype_wrapped = True
    np.ctypeslib.load_library = load_library


# Functionals Poltype may ask for that PySCF does not provide as such.
# Gaussian's and Psi4's wB97X-D uses the Chai-Head-Gordon damped dispersion,
# which PySCF does not implement. wB97X-D3BJ is the closest supported choice;
# energies and geometries will not match wB97X-D exactly.
METHOD_SUBSTITUTES = {
    'wb97x-d': 'wb97x-d3bj',
    'wb97xd': 'wb97x-d3bj',
}


def resolve_method(name):
    """Return (kind, xc): kind is 'hf', 'mp2' or 'dft'."""
    key = name.strip().lower()
    if key == 'mp2':
        return 'mp2', None
    if key in ('hf', 'scf', 'rhf', 'uhf'):
        return 'hf', None
    if key in METHOD_SUBSTITUTES:
        new = METHOD_SUBSTITUTES[key]
        log(f'WARNING: {name} is not available in PySCF; using {new} instead. '
            f'Results will differ slightly from {name}.')
        return 'dft', new
    return 'dft', name


def choose_device(requested):
    """Return 'gpu' or 'cpu'. 'auto' uses the GPU when gpu4pyscf and a CUDA device are usable."""
    requested = (requested or 'auto').lower()
    if requested == 'cpu':
        return 'cpu'
    reason = None
    try:
        import cupy
        import gpu4pyscf  # noqa: F401
        if cupy.cuda.runtime.getDeviceCount() < 1:
            reason = 'no CUDA device found'
    except Exception:
        reason = 'gpu4pyscf or CUDA is not available'
    if reason is None:
        return 'gpu'
    if requested == 'gpu':
        raise RuntimeError(f'pyscf_device=gpu was requested but {reason}')
    log(f'Note: {reason}; running on CPU PySCF.')
    return 'cpu'


def uses_cartesian_d(basis):
    """
    Gaussian and Psi4 use Cartesian (6D/10F) functions for 3-21G and the
    6-31G family, and pure (5D/7F) ones for everything else (6-311G, cc-pVXZ,
    def2, ...). PySCF uses pure functions unless told otherwise.
    """
    name = basis.strip().lower()
    return bool(re.match(r'^(3-21|6-31)(\+|g)', name))


BUNDLED_BASIS = ('minix',)


def _named_basis(name, element):
    """A basis set name, or for a bundled one the parsed shells of element."""
    if str(name).lower() in BUNDLED_BASIS:
        from pyscf.gto.basis import parse_gaussian
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'basis', str(name).lower() + '.gbs')
        return parse_gaussian.load(path, _real_symbol(element))
    return name


def build_mol(job, xyz=None, charge=None, spin=None, basis=None):
    """
    basis is a basis set name, or a dict of element -> name with an optional
    'default' entry (e.g. {"default": "6-311G**", "I": "def2-svp"}).
    xyz may be a file or an atom list; ghost atoms ("ghost-O") get the basis
    set of their element and no ECP. charge, spin and basis override the job's.
    """
    from pyscf import gto
    basis = job['basis'] if basis is None else basis
    if isinstance(basis, dict):
        names = dict(basis)
        main = names.get('default', next(iter(names.values())))
    else:
        names = {'default': basis}
        main = basis
    # basis sets shipped with Poltype (PoltypeModules/basis/<name>.gbs), e.g.
    # MINIX, which PySCF does not have; give them per element
    if any(str(n).lower() in BUNDLED_BASIS for n in names.values()):
        probe = gto.M(atom=xyz or job['xyz'], basis='sto-3g', unit='A', verbose=0,
                      charge=int(job['charge'] if charge is None else charge),
                      spin=int(job['spin'] if spin is None else spin))
        basis = {el: _named_basis(names.get(_real_symbol(el), names.get('default', main)), el)
                 for el in set(probe.elements)}
        names = {_real_symbol(el): str(names.get(_real_symbol(el), names.get('default', main)))
                 for el in set(probe.elements)}
    common = dict(atom=xyz or job['xyz'], basis=basis,
                  charge=int(job['charge'] if charge is None else charge),
                  spin=int(job['spin'] if spin is None else spin), unit='A', cart=uses_cartesian_d(main),
                  max_memory=job.get('max_memory_mb', 4000))
    # def2 basis sets come with effective core potentials for the elements past
    # Kr (e.g. iodine); those have to be passed as well.
    from pyscf.data.elements import charge as atomic_number
    symbols = set(gto.M(verbose=0, **common).elements)
    ecp = {}
    for el in symbols:
        name = names.get(el, names.get('default', main))
        if atomic_number(el) > 36 and name.lower().startswith('def2'):
            ecp[el] = name
    return gto.M(verbose=int(job.get('verbose', 3)), ecp=ecp or None, **common)


def build_scf(mol, job, kind, xc, device):
    """Mean-field object (HF or KS), with density fitting and PCM if asked, on the chosen device."""
    unrestricted = job.get('reference', 'auto') == 'unrestricted' or mol.spin != 0
    if kind == 'dft':
        mf = mol.UKS(xc=xc) if unrestricted else mol.RKS(xc=xc)
    else:
        mf = mol.UHF() if unrestricted else mol.RHF()
    # MP2 gradients are computed with conventional integrals, so the reference
    # SCF must use them too.
    if job.get('density_fit', True) and kind != 'mp2':
        mf = mf.density_fit()
    solvent = job.get('solvent')
    if solvent:
        if kind == 'mp2':
            # MP2 gradients (optimizations) have no PCM in PySCF; single
            # points run MP2 on a PCM HF reference instead (see run_sp)
            raise RuntimeError('PCM is not supported with MP2 gradients in the PySCF backend')
        from pyscf import solvent as pyscf_solvent
        mf = pyscf_solvent.PCM(mf)
        mf.with_solvent.method = solvent.get('method', 'IEF-PCM')
        mf.with_solvent.eps = float(solvent.get('eps', 78.3553))
    if device == 'gpu':
        mf = mf.to_gpu()
    return mf


def make_mp2_scanner(mol, job, device):
    """
    Energy+gradient function for MP2, usable by geomeTRIC.
    The HF step runs on the chosen device; gpu4pyscf has no MP2 gradients,
    so MP2 and its gradient always run on CPU PySCF.
    """
    from pyscf.geomopt.addons import as_pyscf_method
    state = {'dm': None}

    def energy_grad(m):
        mf = build_scf(m, job, 'mp2', None, device)
        mf.kernel(dm0=state['dm'])
        if not mf.converged:
            raise RuntimeError('SCF did not converge')
        if device == 'gpu':
            mf = mf.to_cpu()
        state['dm'] = mf.make_rdm1()
        mp = mf.MP2().run()
        grad = mp.nuc_grad_method().kernel()
        return mp.e_tot, grad

    return as_pyscf_method(mol, energy_grad), energy_grad


def write_geometric_logini(path, logfile):
    """geomeTRIC logging config that sends its output to logfile instead of the job log."""
    logfile = os.path.abspath(logfile)
    with open(path, 'w') as f:
        f.write('[loggers]\nkeys=root\n\n'
                '[handlers]\nkeys=file_handler\n\n'
                '[formatters]\nkeys=formatter\n\n'
                '[logger_root]\nlevel=INFO\nhandlers=file_handler\n\n'
                '[handler_file_handler]\nclass=FileHandler\nlevel=INFO\n'
                f'formatter=formatter\nargs=({logfile!r}, "w")\n\n'
                '[formatter_formatter]\nformat=%(message)s\n')


def run_opt(job, mol, kind, xc, device, prefix):
    from pyscf.geomopt import geometric_solver
    if kind == 'mp2':
        method, _ = make_mp2_scanner(mol, job, device)
    else:
        mf = build_scf(mol, job, kind, xc, device)
        method = mf.nuc_grad_method().as_scanner()

    logini = prefix + '_geometric_log.ini'
    geomlog = prefix + '_geometric.log'
    write_geometric_logini(logini, geomlog)
    log(f'geomeTRIC output is written to {os.path.basename(geomlog)}')

    params = dict(job.get('convergence') or {})
    constraints = job.get('constraints')
    conv, mol_eq = geometric_solver.kernel(method, constraints=constraints,
                                           maxsteps=int(job.get('maxsteps', 100)),
                                           logIni=logini, **params)

    log('Final optimized structure:')
    log(mol_eq.tostring())
    log()
    energy = getattr(method, 'e_tot', None)
    if energy is not None:
        log(f'Final Energy: {float(energy)}')
    return conv


def dfmp2_frozen_core(mf, mol):
    """DF-MP2 with frozen core (psi4's default mp2_type DF with freeze_core True) on CPU PySCF."""
    import numpy as np
    from pyscf.data import elements
    from pyscf.mp import dfmp2_native, dfump2_native
    ncore = elements.chemcore(mol)
    unrestricted = np.asarray(mf.mo_coeff).ndim == 3
    cls = dfump2_native.DFUMP2 if unrestricted else dfmp2_native.DFRMP2
    log(f'DF-MP2 on CPU, {ncore} frozen core orbitals')
    return cls(mf, frozen=ncore if ncore else None, auxbasis=mp2_auxbasis(mol))


def run_sp(job, mol, kind, xc, device):
    """
    Single point energy, as psi4's energy() gives it for the torsion scans:
    density fitted SCF, and for MP2 DF-MP2 with frozen core. With PCM and
    MP2 the correlation energy is computed with the orbitals of the PCM HF
    reference (no solvent response in the MP2 part), which is what psi4 does.

    For MP2 the "Final Energy" is the SCS-MP2 energy (opposite-spin 6/5,
    same-spin 1/3): electrostaticpotential.GrabFinalPsi4Energy takes psi4's
    "SCS Total Energy" whenever psi4 prints one, so the psi4 torsion scans
    have always been fitted to SCS-MP2. Both energies are printed.
    """
    mf = build_scf(mol, job, 'hf' if kind == 'mp2' else kind, xc, device)
    energy = mf.kernel()
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    if kind == 'mp2':
        if device == 'gpu':
            mf = mf.to_cpu()
        with dfmp2_frozen_core(mf, mol) as pt:
            pt.kernel()
            log(f'MP2 Total Energy: {float(pt.e_tot)}')
            # same integrals, spin-component scaled
            pt.ps, pt.pt = 6.0 / 5.0, 1.0 / 3.0
            pt.calculate_energy()
            energy = pt.e_tot
            log(f'SCS-MP2 Total Energy: {float(energy)}')
    log(f'Final Energy: {float(energy)}')


def _ri_name(basis):
    """
    RI (MP2 fitting) basis that Psi4 pairs with an orbital basis set:
    6-31G family -> cc-pVDZ-RI, 6-311G family -> cc-pVTZ-RI (aug- versions
    when diffuse functions are present; Psi4 uses heavy-aug- for a single +),
    cc-pVXZ / def2 -> their own -RI sets.
    """
    n = basis.strip().lower()
    if re.match(r'^(3-21|6-31)', n):
        zeta = 'cc-pvtz' if n.startswith('6-311') else 'cc-pvdz'
        return ('aug-' if '+' in n else '') + zeta + '-ri'
    return n + '-ri'


def _real_symbol(symbol):
    """Element of a (possibly ghost) atom symbol: 'GHOST-O' -> 'O'."""
    return symbol[6:] if symbol.upper().startswith('GHOST-') else symbol


def mp2_auxbasis(mol):
    """
    Per-element RI basis for DF-MP2; elements without a predefined one get an
    even-tempered set. Ghost atoms get exactly the set of their element, so
    the counterpoise monomer and dimer jobs fit with the same functions.
    """
    import warnings
    from pyscf import gto, df
    names = dict(mol.basis) if isinstance(mol.basis, dict) else {'default': mol.basis}
    aux, chosen, etb = {}, {}, None
    for el in sorted(set(mol.elements), key=lambda e: (_real_symbol(e), e)):
        real = _real_symbol(el)
        if real not in chosen:
            name = names.get(real, names.get('default'))
            # a basis given as shells (e.g. bundled MINIX) has no named RI set
            candidate = _ri_name(name) if isinstance(name, str) else 'none'
            try:
                # PySCF warns (suggesting basis-set-exchange) when a set lacks the element
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    gto.basis.load(candidate, real)
                chosen[real] = candidate
            except Exception:
                # e.g. PySCF's def2-*-ri sets stop at Kr, so iodine lands here.
                # Built for the molecule with all ghosts made real, so that an
                # element present only as ghosts gets the same set.
                if etb is None:
                    etb = df.addons.aug_etb(_without_ghosts(mol, keep_ghost_atoms=True))
                chosen[real] = etb[real]
                candidate = 'even-tempered'
            log(f'DF-MP2 auxiliary basis for {real}: {candidate}')
        aux[el] = chosen[real]
    return aux


def _without_ghosts(mol, keep_ghost_atoms=False):
    """
    Copy of mol with only its real atoms, or (keep_ghost_atoms) with the
    ghost atoms made real; charge 0 and the lowest spin that fits.
    """
    from pyscf import gto
    atoms = []
    for i in range(mol.natm):
        sym = mol.atom_symbol(i)
        if sym.upper().startswith('GHOST-') and not keep_ghost_atoms:
            continue
        atoms.append((_real_symbol(sym), mol.atom_coord(i)))
    for spin in (0, 1):
        try:
            return gto.M(atom=atoms, basis=mol.basis, ecp=mol.ecp, unit='Bohr',
                         cart=mol.cart, spin=spin, verbose=0)
        except RuntimeError:
            continue
    raise RuntimeError('could not build the molecule without ghost atoms')


def dipole_debye(mol, dm, origin):
    """Dipole moment (electrons + nuclei) about origin (Bohr), in Debye."""
    import numpy as np
    from pyscf.data import nist
    with mol.with_common_orig(origin):
        ao_dip = mol.intor_symmetric('int1e_r', comp=3)
    elec = -np.einsum('xij,ji->x', ao_dip, dm).real
    nuc = np.einsum('i,ix->x', mol.atom_charges(), mol.atom_coords() - origin)
    return (elec + nuc) * nist.AU2DEBYE


def center_on_com(mol):
    """
    Put the centre of mass at the origin, as psi4 does (no_reorient keeps
    psi4 from rotating the molecule, not from moving it). poledit takes the
    coordinates of the Tinker structure from the GDMA output, i.e. from the
    DMA fchk file, and Tinker builds the ESP grid from that structure; the
    ESP job centres the molecule the same way, so the grid and the QM
    potential stay on top of each other.
    """
    import numpy as np
    from pyscf import lib
    masses = isotope_masses(mol)
    com = np.einsum('i,ix->x', masses, mol.atom_coords()) / masses.sum()
    mol.set_geom_(mol.atom_coords(unit='Angstrom') - com * lib.param.BOHR, unit='Angstrom')


def compute_density(job, mol, kind, xc, device):
    """
    SCF (and for MP2 the relaxed DF-MP2 density with frozen core, as Psi4
    ("Total MP2 Density") and Gaussian (Density=MP2) give it).
    The SCF runs on the chosen device with density fitting; the MP2 part
    always runs on CPU PySCF, since gpu4pyscf cannot build MP2 densities.

    Returns a dict: densities (fchk name -> AO matrix), dm (the density the
    properties come from), label ('SCF' or 'MP2'), energy, mf (on CPU).
    """
    import numpy as np

    mf = build_scf(mol, job, 'hf' if kind == 'mp2' else kind, xc, device)
    mf.kernel()
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    if device == 'gpu':
        mf = mf.to_cpu()
    unrestricted = np.asarray(mf.mo_coeff).ndim == 3

    dm_scf = np.asarray(mf.make_rdm1())
    densities = {}
    if unrestricted:
        densities['Total SCF Density'] = dm_scf[0] + dm_scf[1]
        densities['Spin SCF Density'] = dm_scf[0] - dm_scf[1]
    else:
        densities['Total SCF Density'] = dm_scf
    result = {'densities': densities, 'dm': densities['Total SCF Density'],
              'label': 'SCF', 'energy': mf.e_tot, 'mf': mf}

    if kind == 'mp2':
        log('Relaxed DF-MP2 density')
        with dfmp2_frozen_core(mf, mol) as pt:
            pt.kernel()
            energy = pt.e_tot
            dm_mp2 = np.asarray(pt.make_rdm1_relaxed(ao_repr=True))
        if unrestricted:
            densities['Total MP2 Density'] = dm_mp2[0] + dm_mp2[1]
            densities['Spin MP2 Density'] = dm_mp2[0] - dm_mp2[1]
        else:
            densities['Total MP2 Density'] = dm_mp2
        result.update(dm=densities['Total MP2 Density'], label='MP2', energy=energy)
    return result


def write_density_outputs(job, mol, res):
    """fchk file (if asked), saved density (if asked), dipole and energy lines."""
    import numpy as np
    mf = res['mf']
    if job.get('fchk'):
        unrestricted = np.asarray(mf.mo_coeff).ndim == 3
        write_fchk(job['fchk'], mol, res['densities'], energy=res['energy'],
                              mo_coeff=mf.mo_coeff, mo_energy=mf.mo_energy,
                              method=('U' if unrestricted else 'R') + job['method'].upper(),
                              basis_name=str(job['basis'])[:30])
        log(f'Wrote {res["label"]} density to {job["fchk"]}')
    if job.get('save_density'):
        np.savez(job['save_density'], dm=res['dm'], coords=mol.atom_coords(),
                 label=res['label'], energy=res['energy'],
                 method=str(job['method']), basis=json.dumps(job['basis']))
        log(f'Saved {res["label"]} density to {job["save_density"]}')

    # Dipole about the centre of mass (the origin), as Psi4 prints it with
    # PROPERTIES_ORIGIN COM. The "Dipole Moment: [D]" block is what
    # electrostaticpotential.GrabQMDipoles reads.
    d = dipole_debye(mol, res['dm'], np.zeros(3))
    log(f'{res["label"]} Dipole Moment: [D]')
    log(f'     X: {d[0]:12.7f}      Y: {d[1]:12.7f}      Z: {d[2]:12.7f}     Total: {np.linalg.norm(d):12.7f}')
    log(f'Final Energy: {float(res["energy"])}')


def load_saved_density(job, mol):
    """
    Density saved by an earlier density job (sameleveldmaesp), if it is for
    this geometry and level of theory; None otherwise.
    """
    import numpy as np
    path = job.get('density_file')
    if not path:
        return None
    if not os.path.isfile(path):
        log(f'Note: {path} not found; running the single point.')
        return None
    data = np.load(path)
    same = (data['coords'].shape == mol.atom_coords().shape
            and np.allclose(data['coords'], mol.atom_coords(), atol=1e-6)
            and data['dm'].shape == (mol.nao, mol.nao)
            and str(data['method']) == str(job['method'])
            and json.loads(str(data['basis'])) == job['basis'])
    if not same:
        log(f'Note: the density in {path} is for another geometry or level; running the single point.')
        return None
    log(f'Using the {data["label"]} density saved in {path}')
    return {'dm': data['dm'], 'label': str(data['label']), 'energy': float(data['energy'])}


def esp_on_grid(mol, dm, points, device, max_memory_mb=4000):
    """
    Electrostatic potential (nuclei + electrons, atomic units) at points
    (Bohr). With an ECP the nuclear charges are the effective ones, as in
    psi4's GRID_ESP.
    """
    import numpy as np
    charges = mol.atom_charges()
    coords = mol.atom_coords()
    vnuc = np.zeros(len(points))
    for z, r in zip(charges, coords):
        vnuc += z / np.linalg.norm(points - r, axis=1)

    velec = None
    if device == 'gpu':
        try:
            import cupy
            from gpu4pyscf.gto.int3c1e import int1e_grids
            velec = cupy.asnumpy(int1e_grids(mol, points, dm=cupy.asarray(dm)))
        except Exception as exc:
            log(f'Note: ESP on the GPU failed ({type(exc).__name__}); computing it on CPU.')
            velec = None
    if velec is None:
        nao = mol.nao
        # int1e_grids returns (npoints, nao, nao); keep a block within memory
        block = max(1, int(max_memory_mb * 0.4e6 / (8.0 * nao * nao)))
        velec = np.empty(len(points))
        for p0 in range(0, len(points), block):
            ints = mol.intor('int1e_grids', grids=points[p0:p0 + block])
            velec[p0:p0 + block] = np.einsum('gij,ij->g', ints, dm)
    return vnuc - velec


def _expand_basis(basis):
    """
    Basis sets of a psi4 style basis name with a zeta bracket, e.g.
    "aug-cc-pV[TQ]Z" -> [("aug-cc-pVTZ", 3), ("aug-cc-pVQZ", 4)]; a plain name
    gives one entry (zeta None). A dict basis expands its 'default' entry.
    """
    zetas = {'D': 2, 'T': 3, 'Q': 4, '5': 5, '6': 6}
    main = basis.get('default') if isinstance(basis, dict) else basis
    m = re.match(r'^(.*)\[([DTQ56]+)\](.*)$', main, re.IGNORECASE)
    if not m:
        return [(basis, None)]
    out = []
    for z in m.group(2).upper():
        name = m.group(1) + z + m.group(3)
        if isinstance(basis, dict):
            name = dict(basis, default=name)
        out.append((name, zetas[z]))
    return out


def _patch_dispersion_for_ghosts(mf, mol):
    """
    PySCF hands ghost atoms to DFT-D3/D4 as element 0, which crashes the
    library; the dispersion of a monomer in the dimer basis is that of its
    real atoms alone (as in psi4), so compute it on those.
    """
    import types
    if not any(s.upper().startswith('GHOST-') for s in mol.elements):
        return mf
    if not hasattr(mf, 'xc'):
        return mf
    real = _without_ghosts(mol)

    def get_dispersion(self, *args, **kwargs):
        from pyscf import dft
        sub = dft.RKS(real, xc=self.xc) if real.spin == 0 else dft.UKS(real, xc=self.xc)
        if getattr(self, 'disp', None) is not None:
            sub.disp = self.disp
        return sub.get_dispersion()

    mf.get_dispersion = types.MethodType(get_dispersion, mf)
    return mf


def _cp_energies(job, atoms, charge, spin, basis, kind, xc, device):
    """(SCF or DFT energy, MP2 correlation energy or 0) of one counterpoise piece."""
    mol = build_mol(job, xyz=atoms, charge=charge, spin=spin, basis=basis)
    mf = build_scf(mol, job, 'hf' if kind == 'mp2' else kind, xc, device)
    mf = _patch_dispersion_for_ghosts(mf, mol)
    e_scf = mf.kernel()
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    e_corr = 0.0
    if kind == 'mp2':
        if device == 'gpu':
            mf = mf.to_cpu()
        with dfmp2_frozen_core(mf, mol) as pt:
            e_corr = pt.kernel()
    return float(e_scf), float(e_corr)


def read_xyz_atoms(path):
    """[(symbol, (x, y, z)), ...] from an xyz file (Angstrom)."""
    with open(path) as f:
        lines = f.read().splitlines()
    n = int(lines[0].split()[0])
    atoms = []
    for line in lines[2:2 + n]:
        w = line.split()
        atoms.append((w[0], tuple(float(v) for v in w[1:4])))
    return atoms


def run_cp(job, kind, xc, device):
    """
    Counterpoise corrected interaction energy of a dimer, as psi4's
    energy(method, bsse_type='cp') returns it for the vdW fit:
    E(AB) - E(A in the AB basis) - E(B in the AB basis), the partner
    atoms of each monomer being ghost atoms. The first natoms_a atoms are
    monomer A (charge, spin), the rest monomer B (charge_b, spin_b).
    MP2 is DF-MP2 with frozen core (plain MP2, not SCS: psi4 returns the
    MP2 interaction energy). A zeta bracket in the basis ("aug-cc-pV[TQ]Z")
    is extrapolated as psi4's cbs does by default for two basis sets: for
    MP2 the SCF part is taken from the larger basis (xtpl_highest_1) and the
    correlation part extrapolated with corl_xtpl_helgaker_2 (alpha 3); for
    HF/DFT the energy is extrapolated with scf_xtpl_helgaker_2 (alpha 1.63).
    Prints "CP Energy = <Hartree>", read by vdwfit.ReadCounterPoiseAndWriteQMData.
    """
    import math
    atoms = read_xyz_atoms(job['xyz'])
    na = int(job['natoms_a'])
    A, B = atoms[:na], atoms[na:]
    ghost = lambda part: [('ghost-' + s, c) for s, c in part]
    qa, sa = int(job['charge']), int(job['spin'])
    qb, sb = int(job.get('charge_b', 0)), int(job.get('spin_b', 0))
    pieces = [('dimer', A + B, qa + qb, sa + sb),
              ('monomer A', A + ghost(B), qa, sa),
              ('monomer B', ghost(A) + B, qb, sb)]

    results = []
    for basis, zeta in _expand_basis(job['basis']):
        e = {}
        for name, at, q, sp in pieces:
            e[name] = _cp_energies(job, at, q, sp, basis, kind, xc, device)
            log(f'{name:9s} {str(basis):30s} E(SCF) = {e[name][0]:.10f}  E(corr) = {e[name][1]:.10f}')
        int_scf = e['dimer'][0] - e['monomer A'][0] - e['monomer B'][0]
        int_corr = e['dimer'][1] - e['monomer A'][1] - e['monomer B'][1]
        log(f'Interaction energy ({basis}): SCF {int_scf:.10f}  corr {int_corr:.10f}  total {int_scf + int_corr:.10f}')
        results.append((zeta, int_scf, int_corr))

    if len(results) == 1:
        energy = results[0][1] + results[0][2]
    elif len(results) == 2:
        (zlo, scf_lo, corr_lo), (zhi, scf_hi, corr_hi) = results
        if kind == 'mp2':
            scf_cbs = scf_hi
            corr_cbs = (corr_hi * zhi ** 3 - corr_lo * zlo ** 3) / (zhi ** 3 - zlo ** 3)
        else:
            alpha = 1.63
            beta = (scf_hi - scf_lo) / (math.exp(-alpha * zlo) * (math.exp(-alpha) - 1))
            scf_cbs = scf_hi - beta * math.exp(-alpha * zhi)
            corr_cbs = 0.0
        log(f'Extrapolated: SCF {scf_cbs:.10f}  corr {corr_cbs:.10f}')
        energy = scf_cbs + corr_cbs
    else:
        raise ValueError('only one or two basis sets can be extrapolated')
    log(f'CP Energy = {energy:.10f}')


def wiberg_lowdin(mol, dm):
    """
    Wiberg bond indices in the Lowdin orthogonalized basis, as psi4's
    oeprop WIBERG_LOWDIN_INDICES: W_AB = sum over mu on A, nu on B of
    (S^1/2 P S^1/2)_mu,nu^2 for the total density P; for an unrestricted
    density 2 * (alpha^2 + beta^2) terms, which is the same for closed shells.
    """
    import numpy as np
    s = mol.intor_symmetric('int1e_ovlp')
    w, v = np.linalg.eigh(s)
    s_half = (v * np.sqrt(w)) @ v.T
    dm = np.asarray(dm)
    if dm.ndim == 3:
        q2 = 2.0 * ((s_half @ dm[0] @ s_half) ** 2 + (s_half @ dm[1] @ s_half) ** 2)
    else:
        q2 = (s_half @ dm @ s_half) ** 2
    sl = mol.aoslice_by_atom()
    n = mol.natm
    wbo = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                wbo[i, j] = q2[sl[i, 2]:sl[i, 3], sl[j, 2]:sl[j, 3]].sum()
    return wbo


def run_wbo(job, mol, kind, xc, device):
    """
    SCF single point that prints the Wiberg-Lowdin bond indices in psi4's
    layout ("Wiberg Bond Indices ..." column blocks of 5, ending with
    "Atomic Valences:"), so fragmenter.GrabWBOMatrixPsi4 reads them as it
    reads psi4's. Used by the fragmenter (HF/MINIX).
    """
    import numpy as np
    mf = build_scf(mol, job, kind, xc, device)
    energy = mf.kernel()
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    if device == 'gpu':
        mf = mf.to_cpu()
    wbo = wiberg_lowdin(mol, mf.make_rdm1())
    log(f'Final Energy: {float(energy)}')
    log()
    log('  Wiberg Bond Indices using Orthogonal Lowdin Orbitals:')
    log()
    n = mol.natm
    for c0 in range(0, n, 5):
        cols = range(c0, min(c0 + 5, n))
        log()
        log('       ' + ''.join(f'{c + 1:>20d}' for c in cols))
        log()
        for r in range(n):
            log(f'{r + 1:5d}  ' + ''.join(f'{wbo[r, c]:20.14f}' for c in cols))
        log()
    log()
    log('  Atomic Valences: ')
    val = wbo.sum(axis=1)
    log('  ' + ' '.join(f'{v:.6f}' for v in val))


def run_density(job, mol, kind, xc, device):
    """Single point that writes the density to a Gaussian fchk file for GDMA, and prints the dipole."""
    center_on_com(mol)
    write_density_outputs(job, mol, compute_density(job, mol, kind, xc, device))


def run_esp(job, mol, kind, xc, device):
    """
    Electrostatic potential on the points of job['grid'] (Angstrom, one
    "x y z" per line, as Tinker's potential program writes them), written to
    job['esp_out'] one value per line in atomic units: the grid.dat /
    grid_esp.dat files of psi4's GRID_ESP.
    """
    import numpy as np
    from pyscf import lib
    center_on_com(mol)
    saved = load_saved_density(job, mol)
    if saved is None:
        res = compute_density(job, mol, kind, xc, device)
        write_density_outputs(job, mol, res)
    else:
        res = saved
        d = dipole_debye(mol, res['dm'], np.zeros(3))
        log(f'{res["label"]} Dipole Moment: [D]')
        log(f'     X: {d[0]:12.7f}      Y: {d[1]:12.7f}      Z: {d[2]:12.7f}     Total: {np.linalg.norm(d):12.7f}')
        log(f'Final Energy: {res["energy"]}')

    points = np.loadtxt(job['grid'], ndmin=2)[:, :3] / lib.param.BOHR
    t0 = time.time()
    esp = esp_on_grid(mol, res['dm'], points, device, job.get('max_memory_mb', 4000))
    with open(job['esp_out'], 'w') as f:
        for v in esp:
            f.write(f'{v:16.10f}\n')
    log(f'Wrote the {res["label"]} ESP at {len(points)} points to {job["esp_out"]} ({time.time() - t0:.1f} s)')


def main(jobfile):
    start = time.time()
    with open(jobfile) as f:
        job = json.load(f)
    jobdir = os.path.dirname(os.path.abspath(jobfile))
    os.chdir(jobdir)
    prefix = os.path.splitext(os.path.basename(jobfile))[0]

    ensure_dispersion_libraries()
    from pyscf import lib
    if job.get('num_threads'):
        lib.num_threads(int(job['num_threads']))

    device = choose_device(job.get('device', 'auto'))
    kind, xc = resolve_method(job['method'])
    log(f'Poltype PySCF job: task={job["task"]} method={job["method"]} basis={job["basis"]} '
        f'device={device} solvent={"PCM" if job.get("solvent") else "none"}')

    if job['task'] == 'cp':
        # builds its own dimer and monomer molecules
        run_cp(job, kind, xc, device)
        log(f'Wall time: {time.time() - start:.1f} s')
        log('Normal Termination')
        return 0

    mol = build_mol(job)
    if job['task'] == 'opt':
        conv = run_opt(job, mol, kind, xc, device, prefix)
        if not conv:
            log(f'Error: Geometry optimization is not converged in {job.get("maxsteps")} steps')
            return 1
    elif job['task'] == 'sp':
        run_sp(job, mol, kind, xc, device)
    elif job['task'] == 'density':
        run_density(job, mol, kind, xc, device)
    elif job['task'] == 'esp':
        run_esp(job, mol, kind, xc, device)
    elif job['task'] == 'wbo':
        run_wbo(job, mol, kind, xc, device)
    else:
        raise ValueError(f'unknown task {job["task"]}')

    log(f'Wall time: {time.time() - start:.1f} s')
    log('Normal Termination')
    return 0


if __name__ == '__main__':
    if len(sys.argv) != 2:
        print('Usage: python pyscf_setup.py job_pyscf.json')
        sys.exit(2)
    try:
        sys.exit(main(sys.argv[1]))
    except Exception as exc:
        traceback.print_exc(file=sys.stdout)
        log(f'Error: PySCF job failed: {exc}')
        sys.exit(1)
