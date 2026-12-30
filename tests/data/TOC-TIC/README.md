# TOC-TIC test case

The TOC-TIC supercomplex of *Chlamydomonas reinhardtii* (PDB 7XZI), which spans the two membranes of the chloroplast envelope. It is lopsided: the barrels in the outer membrane are not above the helices in the inner one, and its long axis is not along the membrane normal. It is the test case for the starts `-dm` takes from the protein's own transmembrane segments (`-seg`) and for keeping a protein the right way up between two different membranes.

| File | What it is |
|---|---|
| `7XZI-cg.pdb.gz` | Martini 3 coarse-grained model (martinize2 `-elastic -dssp`), 4,770 residues; ATOM records only. |

    gunzip -k 7XZI-cg.pdb.gz
    mempro -f 7XZI-cg.pdb -o Orient -dm

The membranes come out about 132 Å apart, the barrel in the one at +z and ten of the fourteen hydrophobic helices in the one at -z.
