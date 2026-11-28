"""
Write a Gaussian formatted checkpoint (.fchk) file from a PySCF molecule and
density matrix.

Poltype reads the DMA wavefunction with GDMA, which takes a Gaussian fchk
file: the basis set (shells, exponents, contraction coefficients), and a
"Total <X> Density" block, which the GDMA input names with
"density SCF" or "density MP2". With Gaussian this file comes from formchk,
with Psi4 from its fchk() function. This module plays that part for PySCF.

Gaussian's AO conventions differ from PySCF's in two ways, both handled here:

    - Order of the functions in a shell.
        pure d:  d0, d+1, d-1, d+2, d-2        (PySCF: d-2 .. d+2)
        cart d:  xx, yy, zz, xy, xz, yz        (PySCF: xx, xy, xz, yy, yz, zz)
      and likewise for f and g; see _CART_ORDER.
    - Normalization. Every Gaussian basis function has unit norm. PySCF's
      Cartesian d, f and g functions do not (only x^l-type radial
      normalization is applied), so the density is rescaled by the norms.

PySCF shells with several contractions sharing one set of exponents (general
contraction, as in cc-pVXZ) are written as one Gaussian shell per contraction.
The AO order is unchanged by this, since PySCF stores the functions of a
shell contraction by contraction.
"""

import numpy as np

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
