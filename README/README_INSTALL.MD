## Installation


### Required Programs
* Tinker, version >=8.9.4
* GDMA, version 2.3 and greater
* PSI4 (or Gaussian 09/16); not needed with `use_pyscf=True`, see [PySCF backend](#pyscf-backend-use_pyscf)
* PySCF, version >=2.7.0, together with `pyscf-dispersion` (installed with the conda environment below; needed unless `dont_use_pyscf` is set — see [PySCF version and the optimization functional](#pyscf-version-and-the-optimization-functional))


### Required Tinker CPU Installation
```
git clone git@github.com:TinkerTools/Tinker.git tinker
cd tinker
cd fftw
./configure --prefix=/path_to_tinkerfolder/fftw/ --enable-openmp --enable-threads
make -j 8
make install
cd ..
cp ./make/Makefile ./source
cd source
```
* Open Makefile and comment out default operating system (MAC, unless you have mac)
* Uncomment the default linux installation lines
* Keep the RENAME line commented out


## Optional Tinker GPU Installation
* **Not required for parameterization purpose.**
* Install tinker CPU first. 
```
git clone git@github.com:TinkerTools/tinker9.git
cd tinker9
cp -r TinkerCPU/* tinker/.
mkdir compile
cd compile
export CUDAHOME=/usr/local/cuda-10.2
export CUDACXX=$CUDAHOME/bin/nvcc
export FC=/usr/bin/gfortran
export CXX=/usr/bin/g++
export ACC=/home/liuchw/shared/nvidia/hpc_sdk/Linux_x86_64/21.1/compilers/bin/nvc++
export opt=release
export host=0
export prec=m
export compute_capability=80
export cuda_dir=$CUDAHOME
export CMAKEHOME=/home/liuchw/shared/cmake3.12/bin/
$CMAKEHOME/cmake ../
make -j
```


### Python Envioronment
* Simply using the following git command to download Poltype
```shell
git clone https://github.com/TinkerTools/poltype2.git master
```

* Install anaconda
* Use the following environment.yml file with `conda env create -f environment.yml` Source: https://github.com/TinkerTools/poltype2/issues/45#issuecomment-2137669523 
* Alternatively, you may use the provided `environment.yml` file (under Environments folder) to create a conda environment named "poltype"
* environment.yml:
```yaml
name: mypoltype2
channels:
  - conda-forge
  - rdkit
  - salilab
dependencies:
  - micromamba
  - psi4
  - geometric
  - mdanalysis
  - openbabel
  - svgutils
  - cairosvg
  - psutil
  - mdtraj
  - openpyxl
  - pdb2pqr
  - pdbfixer
  - rdkit
  - modeller
  - gdma
  - dftd4
  - pip
  - pip:
    - pymbar
    - PyAstronomy
    - ase 
    - jax
    - pyscf>=2.7.0
    - dftd3
    - pyscf-dispersion
```

* Download GDMA-2.3 and greater
* Note do not put source in your default .bashrc profile
* Note do not keep multiple sources for different purposes (unless necessary) in the same .bashrc source file, this can cause internal conflicts to arise

### PySCF version and the optimization functional
* The PySCF backend (used unless `dont_use_pyscf` is set) runs DFT geometry optimizations with the functional given by the `pyscf_opt_meth` keyword in `poltype.ini`; the default is now `wb97x-d3bj`.
* `pyscf-dispersion` is **required** for that default — it supplies the D3BJ correction that PySCF adds on top of the wB97X-V exchange-correlation part. Without it PySCF stops with `RuntimeError: dftd3 not available`. (The standalone `dftd3`/`dftd4` pip packages are not what PySCF calls here; `pyscf-dispersion` ships its own libraries.)
* `wb97x-d3bj` resolves the same way on pyscf 2.7.0, 2.8.0 and 2.14.0 (checked; identical energies), so the version can be moved forward freely.
* The previous default, `wb97x_d3`, only works on **pyscf <= 2.7.0**. There the underscore spelling slipped past PySCF's dispersion blacklist and resolved to libxc `HYB_GGA_XC_WB97X_D3` (XC part only, with no additive D3 term). pyscf 2.8+ raises `NotImplementedError: wb97x_d3 is not supported yet.` for both spellings.
* If you must reproduce results generated with the old default, pin `pyscf==2.7.0` and set `pyscf_opt_meth=wb97x_d3` in `poltype.ini`. `wb97x-d3bj` is a different functional, so energies and optimized geometries will not match pre-2.8 `wb97x_d3` output.

### PySCF backend (`use_pyscf`)
With `use_pyscf=True` in `poltype.ini`, every QM job runs with PySCF (and gpu4pyscf on a GPU) instead of psi4 or Gaussian, through `PoltypeModules/pyscf_setup.py`. psi4 is then not needed at all.

**Environment.** `Environments/environment-pyscf.yml` (conda-forge and bioconda) has everything, Tinker included:
```shell
conda env create -f Environments/environment-pyscf.yml
conda activate poltype-pyscf
# Poltype runs xtb from a conda environment named "xtbenv" next to this one
ln -s "$(conda info --base)/envs/poltype-pyscf" "$(conda info --base)/envs/xtbenv"
```
The file was solved and tested on macOS (osx-arm64): a full parameterization of water, and a fragmented one of propanol, ran with no psi4 installed. Check the backend with `python -m unittest tests/test_pyscf_backend.py` (about a minute; it needs `gdma` on `PATH` for the GDMA tests).

* The pip build of `pyscf-dispersion` cannot load its libraries under NumPy 2 (`TypeError: load_library() missing 1 required positional argument: 'loader_path'`), and pyscf 2.15 imports it with `import pyscf`. `pyscf_setup.py` works around this (it finds the conda-forge `simple-dftd3`/`dftd4` libraries in the environment), so Poltype runs, but a plain `import pyscf` in that environment fails. Nothing needs to be patched.
* RDKit is pinned below 2026: RDKit 2026 rejects some of Poltype's parameter SMARTS (`AtomValenceException` in `torsiondatabaseparser`).

**What runs where.** Each step uses the same keywords as with psi4:

| Step | Level | Notes |
| --- | --- | --- |
| Geometry optimization | `optmethod`/`optbasisset` (PCM jobs: `pyscf_opt_meth`) | geomeTRIC; `freq` is skipped with a warning |
| DMA single point | `dmamethod`/`dmabasisset` | relaxed DF-MP2 density, written to a Gaussian style `.fchk` for GDMA (`write_fchk` in `pyscf_setup.py`) |
| ESP single point | `espmethod`/`espbasisset` | potential evaluated directly on Tinker's grid; reuses the DMA density with `sameleveldmaesp` |
| Torsion optimizations | `toroptmethod`/`toroptbasisset`, PCM per `toroptpcm` | only for QM `toroptmethod` (the default is xtb) |
| Torsion single points | `torspmethod`/`torspbasisset`, PCM per `torsppcm` | |
| vdW dimers | the vdW stage's `espmethod`/`espbasisset` | counterpoise corrected, ghost atoms |
| Fragmenter bond orders | HF/MINIX | Wiberg-Lowdin; MINIX is shipped in `PoltypeModules/basis` |

Checked against psi4 1.11 on the same inputs: DMA site multipoles agree to 1e-6, the ESP on the grid to 1e-7 au, MP2 torsion scan profiles to 0.001 kcal/mol (identical fitted torsion parameters), MP2 counterpoise energies to 1e-5 kcal/mol, and the bond orders to 1e-5.

**Differences from psi4.**
* wB97X-D (the default `torspmethod` and vdW level) is not in PySCF; wB97X-D3BJ is used and a warning is logged. Torsion and vdW energies change slightly (vdW dimer interaction energies by up to about 0.5 kcal/mol at short range).
* MP2 torsion single points report SCS-MP2, as the psi4 path does in practice (`GrabFinalPsi4Energy` takes psi4's "SCS Total Energy"); the plain MP2 energy is printed as well.
* MP2 runs on the CPU (gpu4pyscf has no MP2 gradients or densities); the SCF before it runs on the GPU when there is one.
* PySCF has no MP2 gradients with PCM: MP2 optimizations with PCM use `pyscf_opt_meth` instead (with a warning). MP2 single points with PCM use a PCM HF reference, as psi4 does.
* `accuratevdwsp` (MP2/aug-cc-pV[TQ]Z, extrapolated like psi4's cbs) works here; the psi4 path cannot read the bracketed basis set name.

**GPU.** `pyscf_device=auto` (default) uses gpu4pyscf when it and a CUDA device are present, and the CPU otherwise; `gpu` stops if no GPU can be used; `cpu` never uses one. Install with `pip install gpu4pyscf-cuda12x cupy-cuda12x`. **The GPU path has not been tested yet**; please check a small molecule against a CPU run before relying on it.

### Install fennol

```
git clone https://github.com/thomasple/FeNNol.git
cd FeNNol
pip install .
```

### Optional explicit Conda Installation
* Only do this if the above .yml file doesnt work
```
conda create --name amoebamdpoltype -c psi4 psi4 --yes
conda install -c conda-forge geometric --yes
conda activate amoebamdpoltype
conda config --add channels conda-forge
conda install mdanalysis --yes
conda install -c conda-forge openbabel --yes
conda install -c rdkit rdkit --yes
pip install PyAstronomy
conda install -c conda-forge svgutils --yes
conda install -c conda-forge cairosvg --yes
conda install -c conda-forge psutil --yes
conda install -c conda-forge mdtraj --yes
conda install -c conda-forge pymbar --yes
conda install -c salilab modeller --yes
conda install -c anaconda openpyxl --yes
conda install -c conda-forge pdb2pqr --yes
conda install -c conda-forge pdbfixer --yes
```

### Required explicit Conda Installation - XTB
```
conda create --name xtbenv
conda activate xtbenv
conda install -c conda-forge xtb --yes
```
* add the path to xtb binary in PATH


### Explicit Conda Installation - ANI
```
conda install -c conda-forge ase --yes
conda install -c conda-forge torchani --yes
conda install -c conda-forge openbabel --yes
```
* Install via ani.yml file (under `Environments`)

### Environment var for running POLTYPE:
 Create environments for Tinker,Gaussian 09,and GDMA. Put these in a file and source it before running POLTYPE so that programs such as "analyze.x" "gdma" "g16" can be found. You can use "which" to verify.
* Example bashrc that you should source before running poltype. Note "mypoltype2" matches the conda env above
```shell
export myusername=`whoami`
conda activate mypoltype2
export g09root=/opt/g09gh/gaussian
source $g09root/g09/bsd/g09.profile
export GAUSS_SCRDIR=/scratch/$myusername/
export GDMADIR=/opt/gdma/gdma-2.3.3/bin/
export PATH=/opt/gdma/gdma-2.3.3/bin/:$PATH
export PSI_SCRATCH=/scratch/$myusername/
# add tinker exe to path
```
