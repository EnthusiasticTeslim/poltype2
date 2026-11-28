#!/usr/bin/env python
"""
Run one PySCF / gpu4pyscf job for Poltype.

Usage:
    python pyscf_driver.py job_pyscf.json

The job file is written by pyscf_setup.PySCF_init_setup. Relative paths in it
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
      (Angstrom); read by pyscf_setup.PySCF_post_run.read_out.
    - "Final Energy: <Hartree>"; read by torsionfit.ParsePYSCFEnergyLog.

Job keys:
    task          "opt" or "sp"
    xyz           input geometry, xyz file in Angstrom
    charge, spin  total charge and 2S
    method        Poltype method name: "MP2", "HF", or a DFT functional
    basis         basis set name
    reference     "auto" (restricted for closed shell) or "unrestricted"
    density_fit   use density fitting for the SCF (ignored for MP2)
    solvent       null, or {"method": "IEF-PCM", "eps": 78.3553}
    device        "auto", "gpu" or "cpu"
    constraints   geomeTRIC constraints file (opt only), or null
    maxsteps      maximum optimization steps (opt only)
    convergence   dict of geomeTRIC convergence_* settings, or null
    max_memory_mb, num_threads   resources
"""

import json
import os
import sys
import time
import traceback


def log(msg=''):
    print(msg, flush=True)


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


def build_mol(job, xyz=None):
    from pyscf import gto
    basis = job['basis']
    kwargs = {}
    # def2 basis sets need their effective core potentials for heavy atoms (e.g. iodine)
    if basis.lower().startswith('def2'):
        kwargs['ecp'] = basis
    mol = gto.M(atom=xyz or job['xyz'], basis=basis, charge=int(job['charge']),
                spin=int(job['spin']), unit='A', verbose=int(job.get('verbose', 3)),
                max_memory=job.get('max_memory_mb', 4000), **kwargs)
    return mol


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
            raise RuntimeError('PCM is not supported with MP2 in the PySCF backend')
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


def run_sp(job, mol, kind, xc, device):
    if kind == 'mp2':
        mf = build_scf(mol, job, 'mp2', None, device)
        mf.kernel()
        if not mf.converged:
            raise RuntimeError('SCF did not converge')
        if device == 'gpu':
            mf = mf.to_cpu()
        energy = mf.MP2().run().e_tot
    else:
        mf = build_scf(mol, job, kind, xc, device)
        energy = mf.kernel()
        if not mf.converged:
            raise RuntimeError('SCF did not converge')
    log(f'Final Energy: {float(energy)}')


def main(jobfile):
    start = time.time()
    with open(jobfile) as f:
        job = json.load(f)
    jobdir = os.path.dirname(os.path.abspath(jobfile))
    os.chdir(jobdir)
    prefix = os.path.splitext(os.path.basename(jobfile))[0]

    from pyscf import lib
    if job.get('num_threads'):
        lib.num_threads(int(job['num_threads']))

    device = choose_device(job.get('device', 'auto'))
    kind, xc = resolve_method(job['method'])
    log(f'Poltype PySCF job: task={job["task"]} method={job["method"]} basis={job["basis"]} '
        f'device={device} solvent={"PCM" if job.get("solvent") else "none"}')

    mol = build_mol(job)
    if job['task'] == 'opt':
        conv = run_opt(job, mol, kind, xc, device, prefix)
        if not conv:
            log(f'Error: Geometry optimization is not converged in {job.get("maxsteps")} steps')
            return 1
    elif job['task'] == 'sp':
        run_sp(job, mol, kind, xc, device)
    else:
        raise ValueError(f'unknown task {job["task"]}')

    log(f'Wall time: {time.time() - start:.1f} s')
    log('Normal Termination')
    return 0


if __name__ == '__main__':
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    try:
        sys.exit(main(sys.argv[1]))
    except Exception as exc:
        traceback.print_exc(file=sys.stdout)
        log(f'Error: PySCF job failed: {exc}')
        sys.exit(1)
