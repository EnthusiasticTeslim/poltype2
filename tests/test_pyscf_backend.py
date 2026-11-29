"""
Tests of the PySCF backend (use_pyscf): PoltypeModules/pyscf_driver.py,
pyscf_fchk.py and the job selection helpers.

The reference numbers come from psi4 1.11 runs of the same inputs (noted
at each test), so the tests do not need psi4. They need pyscf (and the
GDMA tests the gdma program); otherwise they are skipped. All run on CPU
in about a minute.

    python -m unittest tests/test_pyscf_backend.py
"""
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

MODULES = Path(__file__).resolve().parents[1] / 'PoltypeModules'
sys.path.insert(0, str(MODULES))

HAVE_PYSCF = importlib.util.find_spec('pyscf') is not None
GDMA = shutil.which('gdma') or (os.path.join(os.path.dirname(sys.executable), 'gdma')
                                if os.path.isfile(os.path.join(os.path.dirname(sys.executable), 'gdma')) else None)
HARTREE2KCAL = 627.5095

if HAVE_PYSCF:
    import pyscf_driver as drv
    import pyscf_fchk
    drv.ensure_dispersion_libraries()

# Water optimized by psi4 (MP2/6-31G*), Angstrom
WATER = [('O', (0.054313209752, 0.03842438961, 0.0)),
         ('H', (-0.8733071817, 0.317245333503, 0.0)),
         ('H', (0.008056220131, -0.929088914843, 0.0))]

# Ethanol, Angstrom
ETHANOL = [('C', (-0.926, 0.091, 0.023)), ('C', (0.512, -0.383, -0.056)),
           ('O', (1.383, 0.725, 0.052)), ('H', (-1.594, -0.769, -0.054)),
           ('H', (-1.135, 0.616, 0.957)), ('H', (-1.152, 0.779, -0.795)),
           ('H', (0.722, -1.072, 0.765)), ('H', (0.689, -0.920, -0.991)),
           ('H', (2.290, 0.391, 0.003))]

# Water dimer, Angstrom (first three atoms are monomer A)
WATER_DIMER = [('O', (-1.551007, -0.114520, 0.0)), ('H', (-1.934259, 0.762503, 0.0)),
               ('H', (-0.599677, 0.040712, 0.0)), ('O', (1.350625, 0.111469, 0.0)),
               ('H', (1.680398, -0.373741, -0.758561)), ('H', (1.680398, -0.373741, 0.758561))]


def write_xyz(path, atoms):
    with open(path, 'w') as f:
        f.write(f'{len(atoms)}\n\n')
        for s, (x, y, z) in atoms:
            f.write(f'{s} {x:.12f} {y:.12f} {z:.12f}\n')


def job(**kw):
    base = {'charge': 0, 'spin': 0, 'verbose': 0, 'device': 'cpu', 'density_fit': True,
            'reference': 'auto', 'solvent': None, 'max_memory_mb': 2000}
    base.update(kw)
    return base


# the site radii poltype's GDMA input (multipole.gen_gdmain) uses
POLTYPE_RADII = 'Radius H 0.65\nRadius S 0.8\nRadius P 0.75\nRadius Cl 1.0\nRadius Br 1.1\nRadius I 1.3\n'


def run_gdma(fchk, density, workdir, extra=''):
    inp = (f'Title t\nFile {fchk} density {density}\nAngstrom\nAU\nMultipoles\n'
           f'Switch 0\nLimit 2\n{extra}Start\nFinish\n')
    out = subprocess.run([GDMA], input=inp, capture_output=True, text=True, cwd=workdir).stdout
    sites = out.split('Total multipoles referred to origin')
    parse = lambda txt: {k: float(v) for k, v in re.findall(r'(Q\w+)\s*=\s*(-?[\d.]+)', txt)}
    per_site = [parse(b) for b in re.split(r'\n\S+\s+x =', sites[0])[1:]]
    return per_site, parse(sites[1])


def moments(mol, dm):
    """Charge, dipole and traceless quadrupole (GDMA's spherical components) about the origin, au."""
    with mol.with_common_orig((0, 0, 0)):
        r = mol.intor_symmetric('int1e_r', comp=3)
        rr = mol.intor_symmetric('int1e_rr', comp=9).reshape(3, 3, *dm.shape)
    Z, R = mol.atom_charges(), mol.atom_coords()
    q = Z.sum() - np.einsum('ij,ji', mol.intor_symmetric('int1e_ovlp'), dm)
    dip = np.einsum('i,ix->x', Z, R) - np.einsum('xij,ji->x', r, dm)
    sec = np.einsum('i,ix,iy->xy', Z, R, R) - np.einsum('xyij,ji->xy', rr, dm)
    th = 1.5 * sec - 0.5 * np.trace(sec) * np.eye(3)
    s3 = np.sqrt(3)
    return {'Q00': q, 'Q10': dip[2], 'Q11c': dip[0], 'Q11s': dip[1], 'Q20': th[2, 2],
            'Q21c': 2 / s3 * th[0, 2], 'Q21s': 2 / s3 * th[1, 2],
            'Q22c': (th[0, 0] - th[1, 1]) / s3, 'Q22s': 2 / s3 * th[0, 1]}


class HelperTests(unittest.TestCase):

    @unittest.skipUnless(HAVE_PYSCF, 'pyscf not installed')
    def test_basis_name_rules(self):
        # Gaussian/psi4 use Cartesian d functions for 3-21G and the 6-31G family only
        self.assertTrue(drv.uses_cartesian_d('6-31G*'))
        self.assertTrue(drv.uses_cartesian_d('6-31+G**'))
        self.assertFalse(drv.uses_cartesian_d('6-311G**'))
        self.assertFalse(drv.uses_cartesian_d('aug-cc-pVTZ'))
        # psi4's RI pairing
        self.assertEqual(drv._ri_name('6-311G**'), 'cc-pvtz-ri')
        self.assertEqual(drv._ri_name('6-31+G*'), 'aug-cc-pvdz-ri')
        self.assertEqual(drv._ri_name('aug-cc-pVTZ'), 'aug-cc-pvtz-ri')
        self.assertEqual(drv._expand_basis('aug-cc-pV[TQ]Z'),
                         [('aug-cc-pVTZ', 3), ('aug-cc-pVQZ', 4)])
        self.assertEqual(drv._expand_basis({'default': 'cc-pV[DT]Z', 'I': 'def2-svp'}),
                         [({'default': 'cc-pVDZ', 'I': 'def2-svp'}, 2),
                          ({'default': 'cc-pVTZ', 'I': 'def2-svp'}, 3)])
        self.assertEqual(drv.resolve_method('wB97X-D'), ('dft', 'wb97x-d3bj'))
        self.assertEqual(drv.resolve_method('MP2'), ('mp2', None))

    def test_memory_in_mb(self):
        import pyscf_setup
        self.assertEqual(pyscf_setup.memory_in_mb('20GB'), 20000)
        self.assertEqual(pyscf_setup.memory_in_mb('700MB'), 700)
        self.assertEqual(pyscf_setup.memory_in_mb(None), 4000)

    def test_torsion_software_choice(self):
        import torsiongenerator as torgen
        p = lambda **kw: SimpleNamespace(**dict(dict(use_gaus=False, use_gausoptonly=False, use_pyscf=False,
                                                     pcm=False, dont_use_pyscf=False), **kw))
        self.assertEqual(torgen.TorsionQMSoftware(p(), -1), 'Psi4')
        self.assertEqual(torgen.TorsionQMSoftware(p(use_pyscf=True), -1), 'PySCF')
        self.assertEqual(torgen.TorsionQMSoftware(p(pcm=True), -1), 'PySCF')
        self.assertEqual(torgen.TorsionQMSoftware(p(pcm=True, dont_use_pyscf=True), -1), 'Psi4')
        self.assertEqual(torgen.TorsionQMSoftware(p(), True), 'PySCF')
        self.assertEqual(torgen.TorsionQMSoftware(p(use_gaus=True, use_pyscf=True), -1), 'Gaussian')


@unittest.skipUnless(HAVE_PYSCF and GDMA, 'pyscf or gdma not installed')
class FchkTests(unittest.TestCase):
    """The fchk file must describe the density the way GDMA reads it."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def check(self, basis, cart=None, atoms=WATER, charge=0, spin=0, xc=None):
        mol = drv.build_mol(job(basis=basis, charge=charge, spin=spin), xyz=atoms)
        if cart is not None:
            mol.cart = cart
            mol.build()
        kind, xc_ = drv.resolve_method(xc or 'HF')
        mf = drv.build_scf(mol, job(basis=basis), kind, xc_, 'cpu')
        mf.kernel()
        dm = np.asarray(mf.make_rdm1())
        if dm.ndim == 3:
            dm = dm[0] + dm[1]
        path = os.path.join(self.tmp, 't.fchk')
        pyscf_fchk.write_fchk(path, mol, {'Total SCF Density': dm}, mo_coeff=mf.mo_coeff,
                              mo_energy=mf.mo_energy)
        _, total = run_gdma('t.fchk', 'SCF', self.tmp)
        ref = moments(mol, dm)
        for k, v in ref.items():
            self.assertAlmostEqual(total.get(k, 0.0), v, places=5, msg=f'{basis} {k}')

    def test_pure_d(self):
        self.check('6-311G**')

    def test_cartesian_d(self):
        self.check('6-31G*')

    def test_pure_f_general_contraction(self):
        self.check('cc-pVTZ')

    def test_cartesian_f_g(self):
        # GDMA's Cartesian f order is not the Molden one
        self.check('cc-pVQZ', cart=True)

    def test_iodine_ecp(self):
        ch3i = [('C', (0.02, 0.03, -0.01)), ('I', (0.11, -0.05, 2.14)), ('H', (1.03, 0.12, -0.42)),
                ('H', (-0.55, 0.88, -0.37)), ('H', (-0.47, -0.89, -0.34))]
        self.check({'default': '6-311G**', 'I': 'def2-svp'}, atoms=ch3i)

    def test_open_shell(self):
        self.check('6-31+G*', atoms=[('O', (0.1, 0.2, -0.1)), ('H', (0.6, -0.4, 0.5))], spin=1)

    def test_mp2_dma_matches_psi4(self):
        # psi4: properties('mp2') MP2/6-311G**, fchk -> GDMA (water_3D.gdmaout)
        xyz = os.path.join(self.tmp, 'w.xyz')
        write_xyz(xyz, WATER)
        j = job(basis='6-311G**', method='MP2', xyz=xyz, fchk=os.path.join(self.tmp, 'dma.fchk'))
        mol = drv.build_mol(j)
        drv.center_on_com(mol)
        res = drv.compute_density(j, mol, 'mp2', None, 'cpu')
        drv.write_density_outputs(j, mol, res)
        self.assertAlmostEqual(res['energy'], -76.2636217485, places=5)
        sites, _ = run_gdma('dma.fchk', 'MP2', self.tmp, POLTYPE_RADII)
        self.assertAlmostEqual(sites[0]['Q00'], -0.382782, places=5)
        self.assertAlmostEqual(sites[0]['Q11c'], -0.280699, places=5)
        self.assertAlmostEqual(sites[0]['Q20'], -0.630356, places=5)
        self.assertAlmostEqual(sites[1]['Q00'], 0.191391, places=5)


@unittest.skipUnless(HAVE_PYSCF, 'pyscf not installed')
class EnergyTests(unittest.TestCase):

    def test_esp_on_grid_matches_psi4(self):
        # psi4 GRID_ESP, MP2/aug-cc-pVTZ, on the first points of Tinker's grid
        points = np.array([[0.054496, 0.038537, -2.5], [0.009626, 0.23086, -2.492188],
                           [-0.223934, 0.057443, -2.484375], [-0.137703, -0.243771, -2.476563]])
        psi4 = [-0.0163731364, -0.0169488422, -0.0140212766, -0.0129552875]
        j = job(basis='aug-cc-pVTZ', method='MP2')
        mol = drv.build_mol(j, xyz=WATER)
        drv.center_on_com(mol)
        res = drv.compute_density(j, mol, 'mp2', None, 'cpu')
        esp = drv.esp_on_grid(mol, res['dm'], points / 0.52917721092, 'cpu')
        np.testing.assert_allclose(esp, psi4, atol=1e-7)

    def test_mp2_single_point_reports_scs(self):
        # psi4 energy('mp2'), 6-311+G*, freeze_core: MP2 and SCS-MP2 totals
        tmp = tempfile.mkdtemp()
        try:
            xyz = os.path.join(tmp, 'e.xyz')
            write_xyz(xyz, ETHANOL)
            j = job(basis='6-311+G*', method='MP2', xyz=xyz)
            mol = drv.build_mol(j)
            from io import StringIO
            from contextlib import redirect_stdout
            buf = StringIO()
            with redirect_stdout(buf):
                drv.run_sp(j, mol, 'mp2', None, 'cpu')
            out = buf.getvalue()
        finally:
            shutil.rmtree(tmp)
        mp2 = float(re.search(r'MP2 Total Energy: (\S+)', out).group(1))
        final = float(re.search(r'Final Energy: (\S+)', out).group(1))
        self.assertAlmostEqual(mp2, -154.5922165903, delta=2e-5)
        self.assertAlmostEqual(final, -154.5872368470, delta=2e-5)

    def test_counterpoise_matches_psi4(self):
        # psi4 energy('mp2', bsse_type='cp'), aug-cc-pVDZ, freeze_core
        tmp = tempfile.mkdtemp()
        try:
            xyz = os.path.join(tmp, 'wd.xyz')
            write_xyz(xyz, WATER_DIMER)
            j = job(basis='aug-cc-pVDZ', method='MP2', xyz=xyz, natoms_a=3, charge_b=0, spin_b=0)
            from io import StringIO
            from contextlib import redirect_stdout
            buf = StringIO()
            with redirect_stdout(buf):
                drv.run_cp(j, 'mp2', None, 'cpu')
            cp = float(re.search(r'CP Energy = (\S+)', buf.getvalue()).group(1))
        finally:
            shutil.rmtree(tmp)
        self.assertAlmostEqual(cp * HARTREE2KCAL, -0.006956922007 * HARTREE2KCAL, delta=1e-3)

    def test_ghost_atoms_do_not_change_dispersion(self):
        from pyscf import dft
        A, B = WATER_DIMER[:3], WATER_DIMER[3:]
        ghost = [('ghost-' + s, c) for s, c in B]
        j = job(basis='6-31G')
        def disp(atoms):
            mol = drv.build_mol(j, xyz=atoms)
            mf = drv._patch_dispersion_for_ghosts(dft.RKS(mol, xc='wb97x-d3bj'), mol)
            return mf.get_dispersion()
        self.assertAlmostEqual(disp(A + ghost), disp(A), places=10)

    def test_ghost_atoms_get_their_element_ri_basis(self):
        A, B = WATER_DIMER[:3], WATER_DIMER[3:]
        mol = drv.build_mol(job(basis='aug-cc-pVDZ'), xyz=A + [('ghost-' + s, c) for s, c in B])
        aux = drv.mp2_auxbasis(mol)
        self.assertEqual(aux['GHOST-O'], aux['O'])
        self.assertEqual(aux['GHOST-H'], aux['H'])

    def test_wiberg_minix_matches_psi4(self):
        # psi4 properties('hf', WIBERG_LOWDIN_INDICES), basis minix, scf_type pk
        j = job(basis='MINIX', density_fit=False)
        mol = drv.build_mol(j, xyz=ETHANOL)
        mf = drv.build_scf(mol, j, 'hf', None, 'cpu')
        e = mf.kernel()
        self.assertAlmostEqual(e, -153.0491148641, places=7)
        w = drv.wiberg_lowdin(mol, mf.make_rdm1())
        self.assertAlmostEqual(w[0, 1], 1.01671287717817, places=5)
        self.assertAlmostEqual(w[1, 2], 0.98694282679883, places=5)
        self.assertAlmostEqual(w[0, 3], 0.97874516827918, places=5)


@unittest.skipUnless(HAVE_PYSCF, 'pyscf not installed')
class DriverTests(unittest.TestCase):
    """The driver run as poltype runs it: a job file in, a log out."""

    def test_log_conventions(self):
        tmp = tempfile.mkdtemp()
        try:
            write_xyz(os.path.join(tmp, 'w.xyz'), WATER)
            import json
            with open(os.path.join(tmp, 'sp_pyscf.json'), 'w') as f:
                json.dump(job(task='sp', xyz='w.xyz', method='HF', basis='6-31G*', verbose=3), f)
            out = subprocess.run([sys.executable, str(MODULES / 'pyscf_driver.py'),
                                  os.path.join(tmp, 'sp_pyscf.json')],
                                 capture_output=True, text=True).stdout
        finally:
            shutil.rmtree(tmp)
        self.assertIn('Normal Termination', out)
        self.assertIn('Final Energy:', out)
        # poltype.CheckNormalTermination flags any line with "error"
        self.assertNotIn('error', out.lower())


if __name__ == '__main__':
    unittest.main()
