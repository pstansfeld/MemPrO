# MemPrO

<p>
  <img src="assets/logo.svg" alt="MemPrO logo" width="310">
</p>

Membrane Protein Orientation in Lipid Bilayers. The paper associated with this code can be found [here](https://doi.org/10.1021/acs.jctc.5c01433).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pstansfeld/MemPrO/blob/main/MemPrO_Colab.ipynb)

Code and parameters from the following were used to help write this code:

**Insane:**
Tsjerk A. Wassenaar et al. "Computational lipidomics with insane: A versatile tool for generating custom membranes for molecular simulations". In: Journal of Chemical Theory and Computation 11 (5 May 2015), pp. 2144–2155. issn: 15499626. [GitHub](https://github.com/Tsjerk/Insane) and [paper](https://pubs.acs.org/doi/abs/10.1021/acs.jctc.5b00209)

**Martini forcefield:**
Siewert J. Marrink et al. "The MARTINI Force Field: Coarse Grained Model for Biomolecular Simulations". In: (2007). [Paper](https://pubs.acs.org/doi/10.1021/jp071097f)

**Peptidoglycan parameters:**
Rakesh Vaiwala et al. "Developing a Coarse-Grained Model for Bacterial Cell Walls: Evaluating Mechanical Properties and Free Energy Barriers". In: Journal of Chemical Theory and Computation 16 (8 Aug. 2020), pp. 5369–5384. issn: 15499626. [Paper](https://pubs.acs.org/doi/abs/10.1021/acs.jctc.0c00539)

## Installation

### pip (recommended)

```
pip install mempro
```

For NVIDIA GPU support (Linux with CUDA 12 drivers), install the `gpu` extra instead:

```
pip install "mempro[gpu]"
```

MemPrO uses a GPU automatically when JAX can see one, and the CPU otherwise; use `-dev cpu` or `-dev gpu` to choose explicitly.

### From source

Clone the GitHub repository. Python 3.11 or later is required, along with the following packages:

* JAX 0.6.0 or later (CPU), tested up to 0.12.0. Recent versions are fastest; JAX 0.11 and later need Python 3.12 or later:
```
pip install "jax[cpu]>=0.6.0,<0.13"
```
* Matplotlib 3.8.4 or later:
```
pip install "matplotlib>=3.8.4"
```

The Martini 3 force field file (`martini_v3.itp`) is included in `mempro/`. To use a different one, supply its path with the `-itp` flag; the standard file can be downloaded from [here](https://cgmartini.nl/docs/downloads/force-field-parameters/martini3/particle-definitions.html).

### Google Colab

MemPrO can also be run without installing anything locally, using the [MemPrO Colab notebook](https://colab.research.google.com/github/pstansfeld/MemPrO/blob/main/MemPrO_Colab.ipynb). It installs MemPrO from PyPI, orients a structure from the PDB, AlphaFold DB or your own upload, shows the results (including a 3D view of the top-ranked orientation), and can optionally predict membrane deformations with MemPrOD. It runs on both CPU and GPU runtimes.

## Running MemPrO

### From source

```
python PATH/TO/MemPrO.py -f input_file.pdb
```

### Installed via pip

```
mempro -f input_file.pdb
```

No environment variables are required. By default MemPrO will use a GPU if JAX can see one, otherwise one CPU device per performance core (see `-nc`), and will look for `Insane4MemPrO.py` and `martini_v3.itp` in the same directory as the script (or the installed package directory). These paths can be overridden with the `-insane` and `-itp` flags if needed.

Compiled code is cached in `~/.cache/mempro/jax`, so runs after the first one start about 15 s faster. Set `JAX_COMPILATION_CACHE_DIR` to put the cache somewhere else, or `MEMPRO_NO_JAX_CACHE=1` to turn it off.

## Outputs

MemPrO is intended to be run on PDB files (`.gro` and `.cif` are read too, see `-f`), and will output the following files:

* **orientation.txt** — Contains general information about all of the final minima. In general rank 1 is the best orientation, however there are cases where this is not true. `orientation.txt` can then be used to determine the best orientation.

* **orientations.pdb** — All final orientations in a single PDB file, one model per rank, ordered by rank.

* **local_minima_orientation.png** — A representation of how spread out the local minima are. The more white the image, the more confidence can be placed in rank 1. This is only true in general and there are some cases where this can be safely ignored.

* **local_minima_potential.png** — A representation of the potential of the final configuration from a given starting configuration. This complements `local_minima_orientation.png` but in general does not provide much additional information.

* **Rank_{n}/** — A folder containing all relevant information for a particular rank:
  * `oriented_rank_{n}.pdb` — The nth ranked configuration. Contains the protein (atomistic or coarse grain depending on the input) and a dummy membrane. The rank is based on number of hits (or potential, see `-rank` flag).
  * `info_rank_{n}.txt` — Some information about the orientation.
  * `CG_System_rank_{n}/` — A CG system built using Insane4MemPrO for the rank N configuration, including a topology file. Only produced when using `-bd` and `-bd_args`.
  * `Topology/` — The topology of each chain of the rank N configuration: `topology_chain_X.png`, `topology.json` and `residues.csv` (see [Topology diagrams](#topology-diagrams)). Written for atomistic inputs, for the ranks set by `-topo` (rank 1 by default).
  * `PG_potential_curve.png` — The potential curve for the position of the PG cell wall. Only produced with `-pg`.
  * `cross-section_area_curve.png` — The cross-sectional area of the segment of the protein passing through the PG layer. Only produced with `-pg`.
  * `Z_potential_curve.png` — Potential against Z position of the final orientation. Gives an idea of the nature of the minima.
  * `curv_potential_curve.png` — Potential against global membrane curvature for the final orientation. Can indicate whether curvature minimisation should be used. Not produced with `-dm`.

With `-sl` only `oriented.pdb`, the rank 1 configuration, is written (see the `-sl` flag).

## Flags

**-h, --help** — Displays a help message with all possible flags.

**-f, --file_name** — Input structure of the protein to orient: PDB (`.pdb`), GROMACS (`.gro`) or mmCIF (`.cif`, `.mmcif`). The protein can be either atomistic or coarse grained; the code detects which automatically and ignores unknown atom/bead types. It is recommended that the PDB file has no missing atoms, as this can reduce orientation quality.

  A `.gro` or `.cif` input is read and written as `NAME_input.pdb` in the output directory, which MemPrO then uses, and the outputs are PDB files as usual. From a `.gro` file only the first frame is read, and residues MemPrO does not know (water, ions, lipids, unless given with `-res`) are ignored. A new chain starts wherever the residue number goes down, and as `.gro` files have no B-factors, `-w` weights all residues equally. Force-field residue names such as `HSD`, `HIE` and `CYX` are read as the standard residue. From a `.cif` file the author chain, residue name and number are used, as in a PDB file; only the first model and first alternate location are kept, and chain names longer than one character are given single-character names (printed when this happens).

**-uni, --uniprot [ACCESSION]** — Use UniProtKB topological domains to orient the whole assembly. When at least one mapped chain has scored domains on both sides and all scored domains agree on a reversal, MemPrO rotates every chain together by 180° around x before writing the PDB and building the membrane. Otherwise the initial orientation is retained. An explicit `-flip` is applied last and can override UniProt. It requires a single flat membrane.

```bash
mempro -f AF-P0A6W3-F1-model_v6.cif --uniprot
mempro -f protein.pdb -uni P0A6W3
mempro -f complex.pdb -uni P0A940 -uni P77774
```

Without an accession, MemPrO looks for a canonical AlphaFold filename, a UniProt reference in mmCIF `_struct_ref` or a PDB `DBREF` record. For other files, supply the canonical accession explicitly. Each unique accession is requested once per input from UniProtKB. No coordinates or query sequences are uploaded. With this option omitted there are no UniProt requests.

The check uses exact sequences or unique seven-residue sequence matches covering at least 70% of the observed chain and at least 14 residues. Chains without a unique assignment remain unscored. Each exact-boundary domain needs two mapped Cα or BB positions and a median depth at least 10 Å from the midplane. These are pilot thresholds. Cytoplasm, mitochondrial matrix and stroma are on the negative side. Extracellular and lumenal regions are positive. Periplasm is positive when paired with cytoplasm and negative when paired with extracellular annotations.

Both UniProt flags imply `-sl`. The default output is a single `oriented.pdb` containing the entire top-ranked assembly, membrane markers and a sidedness summary in the REMARK lines. Request `--uniprot-report` to also save `uniprot_sidedness.json` for per-chain mappings, evidence, exclusions and signed depths in Å. Any disagreement gives `review`, no usable evidence gives `unresolved`, and `consistent` means the scored domains agree. Check coverage before interpreting this result. One-sided or inferred annotations alone cannot establish orientation. Explicit `-bd` and `-topo` requests build only the top-ranked system and diagram. Missing data or network failure leaves the physical result available.

**-o, --output** — Name of the output directory. Defaults to `Orient/` in the current working directory.

**-ni, --iters** — Maximum number of minimisation iterations. The default of 150 is sufficient in most cases. Reducing this value increases speed; increasing it can sometimes improve results on difficult systems.

**-ng, --grid_size** — Number of initial starting configurations. Defaults to 36. For best efficiency this should be a multiple of the number of CPUs being used. More starting configurations sample the space of minima better, but there are diminishing returns and generally no more than 40 are needed.

**-nc, --num_cpus** — Number of CPU cores to use. Defaults to the number of performance cores where the system reports them (currently macOS, e.g. 4 on an Apple M4, whose 6 efficiency cores would slow each batch down), otherwise all available cores. For best performance with `-ng`, set `-nc` to a value that divides `-ng` evenly.

**-dev, --device** — Device to run on: `auto` (default; GPU if JAX can see one, otherwise CPU), `cpu` or `gpu`. On GPU, all starting configurations are minimised together in a single batch. GPU support needs `pip install "mempro[gpu]"` (Linux, NVIDIA).

**-sp, --single_precision** — Use 32-bit instead of 64-bit floats. Consumer GPUs (GeForce/RTX) have very little 64-bit throughput, so this makes minimisation much faster there; results can differ slightly from the default 64-bit run. Data-centre GPUs (A100/H100) and CPUs gain less.

**-rank, --rank** — Ranking method for minima: `h` ranks by percentage hits, `p` ranks by potential, `auto` (default) ranks by a value calculated from approximate minima depth and potential.

**-seed, --seed** — Seed for the random number generators. Runs with the same seed, input and flags give identical results, provided the number of devices (`-nc`, or the number of GPUs) is also the same. Default is unseeded.

**-dm, --dual_membrane** — Toggles dual membrane minimisation. Splits the membrane into an inner and outer membrane and minimises the distance between them. Only use this if your protein spans the periplasm or is a gap junction etc.

**-ch, --charge** — Partial charge of the (inner) membrane. The value corresponds to the average charge on a lipid divided by the average area per lipid, representing the average charge across the bilayer sheet. For an E. coli inner membrane this is around -0.008. Default is 0, which gives the best performance in most cases.

**-ch_o, --charge_outer** — Charge for the outer membrane only. Has no effect without `-dm`.

**-mt, --membrane_thickness** — Initial thickness of the (inner) membrane in Angstroms. Default is 28.

**-mt_o, --outer_membrane_thickness** — Initial thickness of the outer membrane in Angstroms. Has no effect without `-dm`. Default is 24.

**-mt_opt, --membrane_thickness_optimisation** — Toggles membrane thickness optimisation. Cannot be used with `-c`.

**-tm, --transmembrane_residues** — Indicates which residues are expected to be transmembrane. Format is a comma-separated list of inclusive-exclusive ranges e.g. `10-40,50-60`. Intended only for situations where the transmembrane region is known and MemPrO is consistently orienting incorrectly. Cannot be used with `-w`.

**-pg, --predict_pg_layer** — Toggles PG cell wall prediction for dual membrane minimisations. Outputs a dummy PG layer at the lowest potential position and two diagnostic graphs. Due to the nature of the PG layer the lowest potential is not necessarily the biologically correct placement; it is recommended to use the graphs for further interpretation. Requires `-dm`.

**-pg_guess, --pg_layer_guess** — An initial guess for the PG layer position, typically based on standard PG layer positions in a specific bacterium.

**-pr, --peripheral** — Use an alternative method for determining initial insertion depth. The usual method places the weighted mean of the hydrophobic residues at the membrane centre, which does not work well for peripheral membrane proteins. The alternative method scans all possible insertion depths within a range. Does not work with `-dm`.

**-w, --use_weights** — Toggles use of b-factors to weight the minimisation. Useful if part of your protein is particularly flexible or poorly predicted by AlphaFold. Do not use this if all b-factors are 0. Cannot be used with `-tm`.

**-wb, --write_bfactors** — Writes individual bead potentials to the b-factors of the output PDB. Useful for diagnosing orientation problems. Not currently compatible with `-c`.

**-c, --curvature** — Lets the membrane be curved where the protein needs it. A protein that crosses a flat membrane with a potential below −15, and with its symmetry axis along the normal, stays in the flat one and no curved membrane is tried. Otherwise MemPrO fits a flat membrane, a sphere and, where the symmetry allows it, a membrane with one curvature along x and another along y (a dome, a bowl, a ridge or a saddle), and takes the simplest that fits: a curved one has to improve the potential by more than 50, and the potential and well depth (which counts for at most 100) together by more than 75, and the protein has to cross it. If chains that make up over half of the protein are related by a symmetry axis, poses with that axis along the normal (or, for a twofold, in the membrane) are preferred. A protein with a threefold or higher axis along the normal can only sit in a flat membrane or a sphere; a twofold one, such as an ATP synthase dimer, can bend the membrane more in one direction than the other. Radii down to 57 A are tried. `info_rank_1.txt` has the curvatures and the potential of each shape. A positive potential in a flat membrane is a reason to try `-c`, not proof of curvature: a wrong `-mt` (beta-barrels need about 24) or missing pigments and lipids give one too. Not currently compatible with `-dm` or `-mt_opt`.

**-cs, --curvature_shape** — (Default: `auto`; only with `-c`) `auto` chooses the shape as above; `sphere` fits one curvature, the same in every direction; `two` fits one along x and another along y.

**-flip, --flip** — Turns the protein over on output (180° about x, so it is not mirrored), after `-side`.

**-la, --long_axis** — (Default: `on`; only with `-dm`) Turns the protein so its long axis (the first principal axis of its surface beads) lies along z before the search, and adds a starting configuration with the membrane normals along it to the `-ng` grid. `-dm` estimates the membranes' starting separation and depth along z before minimising, so without this the result depends on how the protein happens to lie in the input file: an AcrAB–TolC-type pump lying 46° from z came out with membranes touching nothing (rank 1 potential −1, 6% of starts), and turned onto z first it was oriented with TolC in the outer membrane and the RND transporter in the inner one (potential −102, 71% of starts). Complexes already lying along z (MacAB–TolC, 0.1°) are unchanged. Where the protein's transmembrane segments (`-seg`) run more than 45° from its long axis, they are turned onto z instead: two gap junction channels side by side (38KI) are as wide as they are tall, and were laid on their side, with neither membrane where its helices are (potential −35; now −429, with the membranes 77 Å apart).

**-seg, --segments** — (Default: `on`; only with `-dm`) Adds a few starting configurations that already have the protein's own transmembrane segments in the two membranes. Hydrophobic helices and closed beta-barrels are found in the backbone (under a second). A protein with both starts with its barrels in the outer membrane and its helices in the inner one, with the normal along the helices, along the barrels or between the two; one with helices only starts with each of two belts of helices in a membrane, if they are at least 40 Å apart. They are minimised with the `-ng` grid, and the potential decides, with one exception: a pose with segments in both membranes comes before one that leaves a membrane empty, and one with its barrels in the outer membrane before one with them in the inner, unless its potential is over 100 higher. This is for lopsided complexes, which few directions of the grid lead to: the TOC–TIC supercomplex 7VCF was placed in both chloroplast membranes from 1 of 60 starts in one run (potential −56) and from none in the next, and with these starts, and `-ng 4`, with a potential of −104.

**--symmetry** — Automatically detect a cyclic symmetry axis from matching protein chains in the input PDB, then constrain it to the membrane normal during minimisation. Rotation around the axis remains free. MemPrO reports an error rather than applying the constraint when it cannot identify a consistent axis. This is optional and should only be used when the oligomeric symmetry axis is expected to be normal to the membrane.

**-side, --sidedness** — (Default: `auto`) Which way up the protein goes. The membrane alone does not show which side is which, so with `auto` the protein is turned over where needed to follow Insane4MemPrO's convention: `-u` is the extracellular (non-cytoplasmic) side, up, and `-l` the cytoplasmic side, at −z, in every membrane. In an organelle `-l` is the side positive-inside points to (the matrix, the stroma); in the outer membrane it is the periplasm.

Outer-membrane proteins and lipoproteins (β-barrels, or lipid anchors with no helices across the membrane), strongest rule first:
- Lipid anchors (CYST, CYSD, CYSP, CYSM, CYSK, CYSL, CYSF, CYSG, GLYM, or any four-letter CYS*/GLY* residue with beads beyond its side chain) are in the periplasmic leaflet.
- A β-barrel chain's last strand runs into the periplasm (the C-terminal β-signal), so where a barrel chain finally leaves the membrane is periplasmic. Chain ends are found from breaks in the backbone, as `martinize2 -merge all` numbers merged chains straight through.
- Only if neither applies: a β-barrel's extracellular loops are longer than its periplasmic turns (at least 1.5 times, by median).

Helical membrane proteins: positive-inside. The side with at least twice as many Lys and Arg within 1 nm of the membrane, and at least 3 more, is cytoplasmic. Lipid anchors are not used for helical proteins: a lipoprotein's anchor is periplasmic in either membrane, which is `-l` in the outer membrane but `-u` in the inner one.

A protein left as found is as likely to be wrong as right, so where these thresholds are not met the weaker evidence still decides, and the log prints a `WARNING` that the decision is low-confidence: any difference in loop length, then in Lys/Arg (β-barrels), or in Lys/Arg (helical proteins). Only a protein with no evidence at all, or whose anchors and C-terminal strands disagree, keeps MemPrO's orientation, also with a warning. Check every protein with a warning, and use `-flip` if it is wrong. The log prints rank 1's decision and its evidence, and each `info_rank_N.txt` gives that rank's.

Tested on 22 proteins used to develop the rules (OmpA, OmpF, OmpLA, FhuA, FadL, PagP, TolC, LptD/E, BamA–BCDE, Wza; LacY, GlpT, XylE, AcrB, BtuCD, MsbA, HmuUV, KcsA, MscL, AqpZ, SecYEβ, bacteriorhodopsin), each as MemPrO placed it and turned over: 20 come out the right way up. Wza (an α-helical outer-membrane protein, where positive-inside does not apply) and KcsA without its cytoplasmic domains come out upside down, with the warning. On 19 further proteins not used to develop the rules (OmpX, OmpW, OmpT, NspA, FepA, Tsx, OmpG, LamB; LeuT, EmrD, NorM, FocA, YiiP, ClC-ec1, MscS, GlpG, Mhp1, BetP, GltPh) 18 came out right; FepA was wrong until segments ending at missing loop residues were no longer taken for chain ends, and is right now. `off` keeps MemPrO's orientation. Not used with `-dm`, where the two membranes already say which side is which: the cytoplasm is at −z there too (tested on MacAB–TolC, `tests/test_dual_membrane.py`).

**-itp, --itp_file** — Path to a Martini 3 `.itp` file. Defaults to `martini_v3.itp` in the same directory as `MemPrO.py` (or the installed package directory).

**-insane, --insane_path** — Path to `Insane4MemPrO.py`. Defaults to the same directory as `MemPrO.py` (or the installed package directory). Only required when using `-bd`.

**-bd, --build_system** — Number of final ranked configurations to build as CG MD-ready systems using Insane4MemPrO. Default is 0 (no systems built). Currently only works with coarse grain input files.

**-sl, --streamlined** — Write only the best orientation, as a single file of coordinates: `oriented.pdb` in the output directory, holding the protein and the dummy membrane of rank 1. The contents of `info_rank_1.txt` (membrane thickness, distance between two membranes, sidedness and so on) and the run command are at its head as `REMARK MemPrO` lines; `mempro-topology` and MemPrOD (0.5.0 or later) read the membrane from them. No other ranks, graphs or topology are written. `-topo 1` adds `Topology/`, and with `-bd` the system of the best orientation is built in `CG_System/`. The orientation is the same as rank 1 of a normal run.

**-topo, --topology** — Number of final ranked configurations to write the topology of (`Rank_{n}/Topology/`, see [Topology diagrams](#topology-diagrams)). Default is 1; 0 writes none. Atomistic input files only, as the secondary structure is needed; takes a few seconds per rank.

**-bd_args, --build_arguments** — Arguments to pass to Insane4MemPrO, primarily lipid composition, solvent type etc. Required when using `-bd`. The box is sized automatically: the extent of the protein plus 2 nm (x, y and z) on each side, and with -c as much more as the curved membrane needs to level out and for its rise. Give `-x`, `-y` and/or `-z` (nm) or `-box` here to set it yourself; any dimension not given is still sized automatically.

**-res, --additional_residues** — Comma-separated list of additional residues present in the input file (e.g. `POPE,POPG`).

**-res_itp, --additional_residues_itp_file** — An `.itp` file describing each additional residue. Required when using `-res`.

**-res_cg, --residue_cg_file** — A folder containing files named `RES.pdb` for each additional residue, providing coarse graining information. Examples can be found in the [CG2AT repository](https://github.com/owenvickery/cg2at/tree/master/database/fragments/martini_3-0_slipids/non_protein). Only required for atomistic inputs with additional residues.

**-batch, --batch** — Orient many proteins in one process, so JAX compiles its programs once and reuses them instead of compiling for every protein (the energy is compiled once per padded surface size, so proteins of similar size share programs). Takes a file with one protein per line: the input PDB and a working directory, separated by a tab. Each protein is run as `mempro -f <input> -o <directory>/Orient/` with the other flags given, writing its screen output to `<directory>/mempro.log` and its exit code and run time to `<directory>/done.txt`. Proteins that already have a `done.txt` are skipped, so a stopped batch can be restarted. Several processes can work through the same file (for example several per GPU): each protein is claimed by the first process to reach it. A protein that fails is recorded in its `done.txt` and the batch moves on (delete its `done.txt` to run it again); after a JAX runtime error (such as running out of GPU memory) the process exits, as later proteins would fail too, and a new process carries on from the next protein.

## Examples

The examples below use `python PATH/TO/MemPrO.py`; if installed via pip, replace this with `mempro`.

Orient `input_file.pdb` on a grid of 40 starting configurations with 150 minimisation iterations:

```
python PATH/TO/MemPrO.py -f input_file.pdb -o Output_dir/ -ng 40 -ni 150
```

Orient in a curved membrane, if the protein needs one:

```
python PATH/TO/MemPrO.py -f input_file.pdb -o Output_dir/ -ng 40 -ni 150 -c
```

Orient and write per-bead potentials to b-factors (`-wb` is not compatible with `-c`):

```
python PATH/TO/MemPrO.py -f input_file.pdb -o Output_dir/ -ng 40 -ni 150 -wb
```

Orient with a dual membrane system, then build the top 2 ranked configurations as CG systems. The inner membrane contains POPE, POPG and CARD; the outer membrane contains LIPA:

```
python PATH/TO/MemPrO.py -f input_file.pdb -o Output_dir/ -ng 40 -ni 150 -dm -bd 2 -bd_args "-negi_c0 CL -posi_c0 NA -sol W -l POPE:7 -l POPG:2 -l CARD:1 -uo LIPA"
```

Orient using 8 CPU cores:

```
python PATH/TO/MemPrO.py -f input_file.pdb -o Output_dir/ -nc 8
```

Orient using a GPU (add `-sp` on consumer GeForce/RTX cards for a large speed-up):

```
python PATH/TO/MemPrO.py -f input_file.pdb -o Output_dir/ -dev gpu
```

A more detailed set of tutorials is available [here](MemPrO_tutorials.md).

## Insane4MemPrO

MemPrO comes with Insane4MemPrO, a CG system builder based on [Insane](https://github.com/Tsjerk/Insane). Insane4MemPrO allows the user to build more complex systems with up to 2 membranes, curvature, multiple proteins and more. When used with MemPrO directly via the `-bd` flag the system is built automatically. With MemPrO installed via pip it can also be run on its own as `insane4mempro` (or `python PATH/TO/Insane4MemPrO.py` from a clone); `insane4mempro -h` lists the flags.

### Flags

#### I/O related flags

**-f** — (Optional) Input protein to build a CG system around.

**-o** — (Required) Output file name.

**-p** — (Optional) Output topology file.

**-ct** — (Optional) Creates a template file. B-factors can be edited to indicate placement of multiple proteins. See examples below.

**-in_t** — (Optional) Input a template created by `-ct`. Builds a CG system with proteins (supplied via `-fs`) placed at the positions indicated in the template.

**-fs** — (Optional) A text file with an ordered list of proteins for multiple protein placements.

#### System size

**-x** — (Required) Box size in the x dimension.

**-y** — (Required) Box size in the y dimension.

**-z** — (Required) Box size in the z dimension.

#### Membrane/lipid options

**-l** — (Optional) Lipid type and relative abundance (`NAME[:N]`) in the membrane (or lower leaflet only if `-u` is used).

**-u** — (Optional) Lipid type and relative abundance (`NAME[:N]`) in the upper leaflet.

**-lo** — (Optional) Lipid type and relative abundance (`NAME[:N]`) in the outer membrane (or lower leaflet if `-uo` is used).

**-uo** — (Optional) Lipid type and relative abundance (`NAME[:N]`) in the outer membrane upper leaflet.

Lipid names follow the [Martini 3 lipidome](https://github.com/Martini-Force-Field-Initiative/M3-Lipid-Parameters) (Pedersen et al. 2025, ACS Cent. Sci.): all its bilayer lipids can be built, bead for bead as in its `.itp` files, including ether (`XXEC`, `XXEE`, ...) and plasmalogen (`XXLC`, `XXLE`, ...) phospholipids, sphingomyelins, ceramides, phosphoinositides, cardiolipins (`TOCL`, `TMCL`), BMP (`DO2B`, `DO3B`), `DODG`, `DOTAP` and cholesterol (`CHOL`, or `CHL1`). Use the lipidome `.itp` files for the topology. Their definitions are in `lipidome_m3.dat`. Note that in the lipidome `DLPC`, `DLPE` are 18:2 (12:0 is `DUPC`, `DUPE`); the Martini 3.0 definitions are kept as `DLPC.o`, `DLPE.o` and `DAPC.o`. Insane4MemPrO also has bacterial lipids (LPS, cardiolipins, glycolipids, hopanoids, quinones) and peptidoglycan from other Martini 3 parameter sets.

**Lipoteichoic acid (LTA).** `LT05`, `LT10`, `LT15` and `LT20` are *B. subtilis* type I LTA: a Glc2-DAG anchor and 5, 10, 15 or 20 glycerol-phosphate units, with D-Ala on the odd units and GlcNAc on the even units (net charges −2, −5, −7, −10). Use them like any other lipid, in any proportion, e.g. `-u POPG:9 -u LT20:1`. Their Martini 3 topologies are in `mempro/LTA_Components/` (the beads include virtual sites, as in the `.itp` files). Insane4MemPrO copies the ones a system uses next to the topology (`-p`) and includes them after the Martini files. A `-lipid_itp` file that defines the molecule, or a file of the same name already next to the topology, is used instead. LT20 reaches about 17 nm above the membrane, so set `-z` to 30 nm or more. The Glc2 anchor reaches about 0.9 nm sideways at head group height, so any lipid with a bead within 0.35 nm of an anchor sugar is removed (the build log reports how many); otherwise a back-mapping can build that lipid's head group through the sugar ring. Every LTA head group has the same shape, so an LTA whose beads come within 0.2 nm of an LTA already placed is turned about the membrane normal until it is clear, and one that no turn clears is left out (also reported; typically 0–2 of 36 in an LTA-rich membrane). Otherwise neighbouring head groups can overlap bead on bead, which CG minimisation cannot undo. The bonded terms are provisional: the systems minimise and run at a 5 fs time step, but not at 10 fs, so refit them against atomistic MD before production use. Atomistic CHARMM36 fragments for back-mapping are in [cg2at-lite](https://github.com/pstansfeld/cg2at-lite).

```
insane4mempro -u POPG:9 -u LT20:1 -l POPE -x 10 -y 10 -z 30 -sol W -negi_c0 CL -posi_c0 NA -o CG.gro -p topol.top
```

For a source-backed *B. subtilis* membrane, Op den Kamp et al. identified phosphatidylglycerol (PG), phosphatidylethanolamine (PE), cardiolipin and lysyl-PG and reported pH-dependent changes; acidic growth increased lysyl-PG and decreased PG ([J. Bacteriol. 99, 298–303 (1969)](https://doi.org/10.1128/jb.99.1.298-303.1969)). No numeric recipe is imposed here: provide your selected relative weights with the repeatable `-l`/`-u` options. For example, replace the weight tokens below with values from the growth condition you intend to model:

```
insane4mempro -u POPG:PG_WEIGHT -u POPE:PE_WEIGHT -u TOCL:CL_WEIGHT -u LT20:LTA_WEIGHT -l POPG:PG_WEIGHT -l POPE:PE_WEIGHT -l TOCL:CL_WEIGHT -x 10 -y 10 -z 30 -sol W -negi_c0 CL -posi_c0 NA -o system.gro -p topol.top
```

The bundled builder has a KPG coordinate template but no KPG molecule topology; a lysyl-PG mixture therefore needs a compatible Martini topology supplied by the user. Standard Martini lipid analogues also do not reproduce the branched-chain fatty-acid profile of *B. subtilis*. Bishop et al.'s distinct stationary-phase profile ([1967 study](https://doi.org/10.1111/j.1432-1033.1967.tb00158.x)) should not be treated as the default neutral-pH recipe.

**-lipid_itp** — (Optional, repeatable) A lipid topology (`.itp`). Lipids in it with an `;@INSANE alhead=... allink=... altail=...` line (as in the lipidome files and those made by its lipid generator) are built from that line, and the charges of all its molecules are used to neutralise the system. A warning is printed if a lipid in use has different bead names in the `.itp` than in Insane4MemPrO's template.

**-alname**, **-alhead**, **-allink**, **-altail** — (Optional, repeatable) Define a lipid from head, linker and tail strings, as in the lipidome lipid generator. Heads: `C` (NC3), `E` (NH3), `G` (GL0), `S` (CNO), `P`/`O` (PO4), `COH`, `PS1`, `PS2`, and inositols `PI`, `P1`-`P7`. Linkers: `G` (GLn), `E` (ETn, ether), `L` (PLn, plasmalogen), `A1 A2` (OH1 AM2, sphingosine). Tails: one string of bead letters per linker (e.g. `CDCC`), where `c`, `t` and `F` give beads named C, T and D.

**-a** — (Optional) Area per lipid (nm²) in the membrane (or lower leaflet if `-au` is used). By default the area per lipid of each leaflet is the abundance-weighted mean of the built-in per-lipid values (see `-apl`), so for example `-l POPE:7 -l POPG:2 -l CARD:1` gives about 0.67 nm² and `-uo LIPA` 1.56 nm². Built-in values are fluid-phase experimental areas (~303 K) where available, otherwise from simulation; sources are noted beside `lipid_apl` in `Insane4MemPrO.py`. The areas used are printed when building. In mixed leaflets, lipids much larger than the smallest one take several grid sites (area / smallest area, rounded), so for example cardiolipin among PE takes two sites and sits between them, and cholesterol among POPC takes half the space of a POPC. Giving `-a`/`-au`/`-ao`/`-auo` explicitly places one lipid per site, as before.

**-au** — (Optional) Area per lipid (nm²) in the upper leaflet.

**-ao** — (Optional) Area per lipid (nm²) in the outer membrane (or lower leaflet if `-auo` is used).

**-auo** — (Optional) Area per lipid (nm²) in the outer membrane upper leaflet.

**-apl** — (Optional, repeatable) Area per lipid (nm²) for one lipid type (`NAME:AREA`), overriding the built-in value. Built-in values are in `lipid_apl` in `Insane4MemPrO.py`: experimental areas from the Martini 3 lipidome benchmark where measured, otherwise the lipidome's Martini 3 single-lipid bilayer areas scaled by 1.04 (the mean ratio of experiment to those simulations, sd 0.03). Ether and plasmalogen lipids take the area of their diacyl analogue +1.5% and +5%. Lipids not listed use a value for their headgroup class (PC, PE, PG, PS, PA, SM, ceramide) or 0.6 nm².

**-grid** — (Default: square) Lipid grid for flat membranes filling the box. `square` uses a square lattice that is continuous across the periodic boundaries; `circular` places lipids on concentric rings, the original Insane grid. Either way a flat leaflet gets (box area)/(area per lipid) lipids before any are removed around the protein, so the counts are the same. Rings do not pack evenly where neighbouring rings meet or are clipped at the box edges: in a 15 × 15 nm outer membrane (KLA over POPE:POPG:CARD 7:2:1) they gave 204 pairs of beads from different lipids closer than 0.40 nm in the KLA leaflet and 49 in the phospholipid leaflet, against 2 and 0 for `square` (with OmpA, 165 and 14 against 9 and 0; pure POPE, 86 against 0). Energy minimisation removes such contacts, so the gain is a cleaner start. Both grids follow MemPrOD deformations (`-def`) equally, as each lipid is moved to the deformed membrane at its own x, y: on LacY with MemPrOD 0.2.1, phosphates sat within 0.03–0.04 nm (rms) of the predicted head planes with either grid, with 0/5 close contacts (upper/lower) for `square` against 48/53 for `circular`. Curved membranes, pores, micelles and `-radius` disks always use rings.

**-temp** — (Optional) Temperature (K) for the built-in phospholipid, cardiolipin and phosphoinositide areas, which otherwise refer to ~303 K (or the lowest temperature at which the lipid is fluid, e.g. DPPC 323 K, sphingomyelin 318 K; see `apl_ref_temp`). Areas are scaled by 0.25% per K, the typical fluid-phase expansion. LPS, sterol and hopanoid values are not scaled. Below a lipid's melting temperature (e.g. DPPC, sphingomyelin) the scaled value is not meaningful.

**-apl_ff** — (Default: exp) `exp` uses experimental areas; `m3` scales the same lipids to Martini 3 equilibrium areas (0.94 × experimental, as found for PO lipids in the Martini 3 lipidome benchmark), so the box starts closer to its relaxed size. Total box area relaxes in NPT either way; this mainly reduces the initial shrinkage. Cholesterol is not corrected for condensing: it keeps a steric 0.40 nm², and as it flips between leaflets in Martini any resulting imbalance relaxes.

**-balance** — (Default: off) Balance the two leaflets of each membrane after lipids clashing with the protein have been removed, by removing lipids at random from the fuller leaflet. `area` matches the total lipid area of the leaflets (number × area per lipid), `number` matches the lipid counts. The lipid area of each leaflet is always printed, with a warning if they differ by more than 5%, as a large mismatch can induce curvature. Some difference is expected where the protein occupies more of one leaflet than the other, in which case balancing would leave the fuller leaflet under-packed.

**-footprint** — (Default: map) How lipids are removed around the protein. `map` measures how much of each leaflet the protein takes: each leaflet is sliced every 0.2 nm from the midplane to its phosphate plane, plus a 0.6 nm headgroup layer, and on a 0.1 nm grid lipids fill the core volume the protein leaves free (a domain resting on the headgroups excludes lipids beneath it). Each leaflet then gets exactly (free area)/(area per lipid) lipids, so the membrane is built at zero differential stress (equal area per lipid in both leaflets away from the protein), which the build log states; use `-asym` to build a different state. Lipids are placed on grid sites the protein leaves free plus sites added in the largest gaps, and a lipid whose tails cannot be traced past the protein moves to a spare site. The footprint, free area and number of lipids of each leaflet are printed. Regions lipids cannot reach in any slice (the inside of a closed barrel) are handled by `-enclosed`. `map` is for flat membranes filling the box (also with `-ps` and `-def`); curved membranes, pores, micelles and `-radius` disks use `clash`, which the log states. `clash`, the earlier method, keeps each grid site whose lipid tails can be traced past the protein (and past beads filling the regions the protein encloses, unless `-enclosed lipids` or `-ring` is given), so how much of each leaflet it removes depends on the grid, `-fudge` and whether the tracing succeeds. A lipid whose site is blocked may start up to about 0.5 nm away from it. It is kept only if that start is at least 0.55 nm from every other lipid in its leaflet; otherwise it is dropped and the number dropped is printed. This stops lipids moved off neighbouring blocked sites from landing on top of each other. `clash` does not set the leaflets' lipid counts from their free areas, so check a `clash` build with `mempro-leaflets` and rebuild with its suggested `-asym` if needed. `mempro-leaflets` uses the same footprint, so it can check a `map` build directly. See `docs/footprint-design.md`.

**-mt** — (Optional) Membrane thickness (nm) between the phosphate planes for `-footprint map`, as fitted by MemPrO; one value, or two comma-separated for the `-l`/`-u` and `-lo`/`-uo` membranes. MemPrO passes it when building with `-bd`. By default each leaflet extends to the phosphate beads of its lipids as built (about 1.65 nm from the midplane for POPE).

**-enclosed** — (Default: `auto`, or `lipids` with `-ring`) Whether lipids go into regions the protein encloses in the membrane, which lipids cannot reach from the bulk (the inside of a ring or barrel). The modes are:
- `auto` judges each region in each leaflet it is enclosed in. A region gets lipids if its narrowest core slice still has at least 1 nm² free for lipid beads (room for a lipid at every depth) and at least 60% of the residues lining it are hydrophobic, as inside an ATP synthase c-ring. Lipid-anchored residues count as hydrophobic: CYST, CYSD, CYSP, CYSM, CYSK, CYSL, CYSF, CYSG and GLYM, and any other four-letter CYS*/GLY* residue with beads beyond its own side chain, so a ring of lipoprotein anchors in one leaflet (such as the PqiC octamer) is filled with lipids. A water-filled porin or channel lumen is left empty. The log prints each region's narrowest free area (`open` in a leaflet where the region joins the bulk membrane), number of lining residues and hydrophobic fraction, and the decision.
- `lipids` puts lipids in every enclosed region (the same as `-ring`).
- `empty` leaves every enclosed region empty (the behaviour before `-enclosed`).

`auto` needs a flat membrane or a single curved one (`-curv` or `-curv_xy`), on which the regions are judged along the curved membrane; on pores and micelles enclosed regions are left empty unless `-enclosed lipids` is given.

**-fp_map** — (Optional) Write each leaflet's `-footprint map` (available area fraction and placement map, 0.1 nm pixels) to this `.npz` file.

**-ps** — (Default: 0) Distance between inner and outer membrane.

**-curv** — (Default: 0,0,1) Membrane curvature: three comma-separated values for curvature at the peak, curvature at the base, and direction of curvature.

**-curv_xy** — (Optional) Curvatures (nm⁻¹) of one membrane at the protein, along x and along y, separated by a comma: above 0 where the membrane falls away from the protein's axis and below 0 where it rises, so `0.1,0.1` is a dome, `-0.1,-0.1` a bowl, `0.1,0` a ridge and `0.1,-0.1` a saddle. The membrane keeps that shape around the protein, and the rest of the periodic box is filled with the membrane that bends least. MemPrO `-c` prints the values in A⁻¹ (multiply by 10), and MemPrOD's data holds them for `-def`. The box is made large enough for the membrane to level out. Use this or `-curv`, not both; not with `-ps`, `-micelle`, `-radius` or several proteins.

**-curv_o** — (Default: 0,0,1) Curvature of the outer membrane. See `-curv`.

**-curv_ext** — (Default: 3) Extent of the curved region in the absence of a protein.

**-micelle** — (Optional) Builds a micelle around the protein instead of a bilayer.

**-radius** — (Optional) Builds a membrane disk with the given radius, useful for simulating nanodiscs.

**-def** — (Optional) Takes as input the `Membrane_Data` folder generated by [MemPrOD](https://github.com/pstansfeld/MemPrOD). Builds the deformations predicted by MemPrOD. With one membrane the protein is turned and moved as MemPrOD found it. With two (`-ps`), `-def` is the deformation of the membrane at -ps (`-l`/`-u`) and must come from MemPrOD `-dm` (its `Inner/Membrane_Data`): single-membrane output is refused, as it would be applied to both membranes and its z shift would move the protein off MemPrO's positions. Each membrane is then deformed and moved by its own `Z_change`, and the protein stays put. For a curved membrane (MemPrO `-c`) the data must come from MemPrOD 0.6.0 or later run on that pose (it then holds a `Curvature.npz`): the lipids are shifted and thinned along the normal of the curved membrane, and the curvatures are taken from the data (as `-curv_xy`) if none are given. One membrane only.

**-def_o** — (Optional, with `-ps`) The deformation of the membrane at +ps (`-lo`/`-uo`), from MemPrOD `-dm` (its `Outer/Membrane_Data`). Either membrane can be left flat by leaving out its option.

#### Peptidoglycan layer options

**-pgl** — (Default: 0) Number of PG layers to place at `-pgl_z`. The layers are 2.5 nm apart, and each is one molecule (`PGL` in `PGL.itp`) bonded across the periodic box, so set `periodic-molecules = yes` in the mdp files for any simulation of the built system.

**-pgl_z** — (Default: 0) Z position of the PG layer relative to the centre of the periplasmic space.

**-cper** — (Default: 0.4) Percentage of cross-links.

**-lper** — (Default: 0.1) Percentage of cross-links that are between layers.

**-per33** — (Default: 0.03) Percentage of 3-3 cross-links; all other cross-links will be 3-4.

**-oper** — (Default: 1) Percentage chance of a monomer linking with an oligomer. (Actual chance of link is `cper * oper`.)

**-gdist** — (Default: 0.75,4,8.9,0.25,10,45) Distribution of glycan strand lengths. Format as `weight1,stddev1,mean1,weight2,...` where each triple describes a Gaussian. The sum of these Gaussians forms the distribution.

#### Protein options

**-fudge** — (Default: 0.3) Fudge factor for allowing lipid-protein overlap. A value of 0.15 is recommended when using `-def`.

#### Solvent options

**-sol** — (Required) Solvent type.

**-sold** — (Default: 0.5) Solvent diameter.

**-solr** — (Default: 0.1) Magnitude of random deviations to solvent positions.

#### Charge options

**-posi_c0** — (Required) Positive ion type and relative abundance (`NAME[:N]`) in the system (or compartment 0 if `-posi_c1`/`-posi_c2` are also used). When using multiple membranes, disjoint water compartments may form; these flags allow each compartment to be neutralised independently with different ions.

**-negi_c0** — (Required) Negative ion type and relative abundance (`NAME[:N]`) in the system (or compartment 0).

**-posi_c1** — (Optional) Positive ion type and relative abundance in compartment 1.

**-negi_c1** — (Optional) Negative ion type and relative abundance in compartment 1.

**-posi_c2** — (Optional) Positive ion type and relative abundance in compartment 2.

**-negi_c2** — (Optional) Negative ion type and relative abundance in compartment 2.

**-ion_conc** — (Default: 0.15,0.15,0.15) Ion concentration in each compartment.

**-charge** — (Default: `auto`) Charge of the system. `auto` detects charge automatically.

**-charge_ratio** — (Optional) How to split the charge across compartments. If not supplied, each compartment is neutralised separately.

**-zpbc** — (Optional) Determines whether Z periodicity is used when calculating compartments.

### Examples

These instructions walk through building a CG system with a curved membrane containing multiple proteins.

First, create a template:

```
insane4mempro -l POPE -sol W -x 10 -y 10 -z 50 -o test.gro -p topol.top -curv 0.1,0.15,1 -fudge 0.3 -curv_ext 6 -ct template.pdb -negi_c0 CL -posi_c0 NA
```

This creates a POPE-only membrane in a (10,10,50) box (automatically enlarged if needed to accommodate the curvature). The curvature `0.1,0.15,1` specifies a peak curvature of 0.1, a base curvature of 0.15, and the curved region pointing in the positive Z direction, maintained for 6 Å before returning to planar.

Next, open `template.pdb` in PyMOL. Protein positions are indicated by b-factors. Select a single bead at each desired protein location and run `alter sele,b=N` where N increments by 1 for each protein (the Nth protein will be placed at the bead with b-factor N). Once all b-factors are set, run `save template.pdb`.

Then build the final system:

```
insane4mempro -l POPE -sol W -x 10 -y 10 -z 50 -o test.gro -p topol.top -curv 0.1,0.15,1 -fudge 0.3 -curv_ext 6 -in_t template.pdb -fs prots.txt -negi_c0 CL -posi_c0 NA
```

Ensure all membrane-relevant values match the template command. `-in_t` supplies the edited template and `-fs` supplies a text file listing the same number of proteins as edited b-factors. The `-p` flag produces a rudimentary `.top` file; protein-related entries will need to be updated but all other values are correct.

More detailed tutorials are available [here](Insane4MemPrO_tutorials.md).

### Matching leaflets after equilibration

Lipids don't flip between leaflets in Martini (except sterols), so if one leaflet starts more crowded than the other the mismatch persists and can bend the membrane. This matters most for asymmetric membranes (e.g. LPS over phospholipids) and around proteins that occupy more of one leaflet than the other. After a short NPT equilibration, check the leaflets with:

```
mempro-leaflets eq.gro
```

(or `python PATH/TO/leaflet_check.py eq.gro`; several frames or a multi-frame `.gro` from `gmx trjconv` can be given and are averaged). For each membrane it reports each leaflet's available area (box area minus the protein's footprint in that leaflet, as for Insane4MemPrO `-footprint map`, with the leaflets extending to their mean phosphate planes in the frame), the area its lipids should occupy (from the Insane4MemPrO table, with the same `-apl`, `-temp` and `-apl_ff` options), how stretched or compressed each leaflet is, and a suggested `-asym` to rebuild with so both are equally strained. This is area matching, an approximation to zero differential stress between the leaflets, so treat the suggestion as a guide, rebuild and check again. `-footprint section` uses the earlier definition instead, the protein's largest cross-section in 0.5 nm slices with bead radius `-radius` (default 0.26 nm). `-asym` applies to every membrane in the system.

## Topology diagrams

For an atomistic input MemPrO writes the per-chain topology shown on MemProtMD, without a simulation, to `Rank_{n}/Topology/` (`-topo`), with flat membrane lines. MemPrOD writes it again to `Topology/` in its output folder, with the membrane lines following the deformations it predicts. `mempro-topology` (or `python PATH/TO/topology.py`) makes the same output from existing results:

```
mempro-topology -f Orient/Rank_1/oriented_rank_1.pdb -d Deformations/ -o Topology
```

For each chain it writes `topology_chain_X.png`: helices as blue rectangles and strands as green arrows, numbered with their first and last residue, and loops as lines, plotted by height (z) against the distance travelled in the membrane plane, with the membrane lines, the membrane thickness and the number of transmembrane helices and strands. `topology.json` holds the same data in the layout of the MemProtMD results (`topology`, `chains`, `surface_residues`, `residue_leaflet_zs`) and `residues.csv` the values for each residue.

* The membrane boundaries come from `info_rank_N.txt` beside the structure, or from the `REMARK MemPrO` lines of an `oriented.pdb` written with `-sl` (or `-i`, or `-mt`/`-dm`/`-mt_o`). A span is transmembrane if it crosses the middle half of the membrane from one side to the other.
* `-d` gives a MemPrOD output folder; the membrane lines then follow MemPrOD's surfaces nearest each residue. Without it the lines are flat. MemPrOD can also move the membrane along z; a warning is printed if it moved more than 2 Å, and `--boundaries memprod` counts the spans with MemPrOD's bulk membrane instead of MemPrO's.
* Secondary structure is from `mkdssp` if it is installed, otherwise from a built-in implementation of the DSSP method (`--dssp`). The input must be atomistic.
* **Approximation:** MemProtMD decides which spans are lipid-facing, and whether a chain is membrane spanning, embedded, in a single leaflet or touching, from lipid and solvent contacts in a simulation. Here they are estimated from the static structure: the solvent accessible surface of each residue is split into the part within the membrane that can be reached from outside the protein in the membrane plane (lipid; head groups within 5 Å of a boundary, tails deeper), the part within the membrane enclosed by protein (a pore or cavity, counted as solvent) and the part outside the membrane (solvent). `--exposure_cutoff` sets the relative accessibility from which a residue counts as in contact (default 0.1). Lipids inside an enclosed ring are not recognised.

## My protein didn't orient correctly

If your protein hasn't oriented correctly there are a number of things to try:

* Check all orientations by loading `orientations.pdb` and reviewing `orientation.txt`. The correct orientation may not be rank 1.
* Check the potential of rank 1 in `orientation.txt` and `curv_potential_curve.png`: if the potential is above 0, the protein may need a curved membrane, and `-c` tries one.
* Check the PDB file for missing atoms or residues, which can cause the surface to be incorrectly evaluated. Missing atoms should be fixed before orientation.
* Using `-wb` can be helpful for diagnosing missing atoms — it writes the potential contribution of each residue as a b-factor, viewable in PyMOL.
* If your protein is a peripheral membrane protein, using `-pr` will help greatly. In some cases `-pr` will also help integral membrane proteins.
* MemPrO runs with a membrane charge of 0 by default. Some proteins that associate with the membrane through charge interactions will not orient correctly at 0 charge. For these, using `-ch` (or `-ch_o` for the outer membrane) to set the charge will help. Values around `-0.005` are a good starting point.

## FAQ

There are currently no frequently asked questions. If you have any questions or encounter errors you cannot fix, please contact phillip.stansfeld@warwick.ac.uk.
