"""
Reading of GROMACS (.gro) and mmCIF (.cif, .mmcif) structures for MemPrO.

MemPrO works from PDB ATOM lines, which it also rewrites with the new coordinates
to make its output. A .gro or .cif input is read here and written out as a PDB
(in the output directory) that the rest of MemPrO then uses.

.gro: coordinates are converted from nm to A. The format has no chains, so a new
chain is started wherever the residue number goes down. There are no B-factors,
so every atom gets 1.00 (-w then weights all residues equally). Residues MemPrO
knows (the protein residues, and any given with -res) are written as ATOM, and
everything else (water, ions, lipids) as HETATM, which MemPrO ignores. Only the
first frame is read.

.cif: the _atom_site loop is read, with the author chain, residue name and
number where given (as in a PDB file). Only the first model and the first
alternate location of each atom are kept. Chain names longer than one
character are given single-character names in order.
"""

import os
import re

PDB_SUFFIXES = (".pdb", ".ent")
GRO_SUFFIXES = (".gro",)
CIF_SUFFIXES = (".cif", ".mmcif")

# Protonation and other variant names used by MD force fields, read as the standard residue
RESNAME_ALIASES = {
    "HSD": "HIS", "HSE": "HIS", "HSP": "HIS", "HID": "HIS", "HIE": "HIS", "HIP": "HIS", "HISD": "HIS",
    "HISE": "HIS", "HISH": "HIS", "HIS1": "HIS", "HIS2": "HIS", "CYX": "CYS", "CYM": "CYS", "CYS2": "CYS",
    "ASH": "ASP", "ASPP": "ASP", "GLH": "GLU", "GLUP": "GLU", "LYN": "LYS", "LSN": "LYS",
}

# Single-character chain names, in the order they are given out
CHAIN_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


def structure_format(path):
    """'pdb', 'gro' or 'cif' from the file's suffix (anything not .gro or .cif is read as a PDB)."""
    lower = path.lower()
    if lower.endswith(GRO_SUFFIXES):
        return "gro"
    if lower.endswith(CIF_SUFFIXES):
        return "cif"
    return "pdb"


def _resname(name):
    return RESNAME_ALIASES.get(name.upper(), name)


def read_gro(path, known_residues=()):
    """Atoms of the first frame of a .gro file, as dicts (coordinates in A)."""
    with open(path) as fh:
        lines = fh.read().splitlines()
    if len(lines) < 3:
        raise ValueError("%s is too short to be a .gro file" % path)
    try:
        natoms = int(lines[1].strip())
    except ValueError:
        raise ValueError("%s: the second line of a .gro file must be the number of atoms" % path) from None
    atom_lines = lines[2:2 + natoms]
    if len(atom_lines) < natoms:
        raise ValueError("%s: expected %d atoms, found %d lines" % (path, natoms, len(atom_lines)))
    # Coordinates are fixed width from column 21, but the width depends on the precision written:
    # it is the distance between the decimal points of x and y
    width = 8
    if natoms:
        rest = atom_lines[0][20:]
        first = rest.find(".")
        second = rest.find(".", first + 1)
        if first >= 0 and second > first:
            width = second - first
    known = set(known_residues)
    atoms = []
    chain = 0
    prev_resid = None
    for number, line in enumerate(atom_lines, 3):
        try:
            resid = int(line[0:5])
            xyz = [10.0 * float(line[20 + k * width:20 + (k + 1) * width]) for k in range(3)]
        except ValueError:
            raise ValueError("%s: could not read atom line %d: %r" % (path, number, line)) from None
        if prev_resid is not None and resid < prev_resid:
            chain += 1
        prev_resid = resid
        resname = _resname(line[5:10].strip())
        atoms.append({
            "record": "ATOM" if resname in known else "HETATM",
            "name": line[10:15].strip(),
            "altloc": "",
            "resname": resname,
            "chain": CHAIN_CHARS[chain % len(CHAIN_CHARS)],
            "resid": resid,
            "icode": "",
            "xyz": xyz,
            "occupancy": 1.0,
            "bfactor": 1.0,
            "element": "",
        })
    return atoms


_CIF_TOKEN = re.compile(r"'(?:[^']|'(?=\S))*'(?=\s|$)|\"(?:[^\"]|\"(?=\S))*\"(?=\s|$)|\S+")


def _cif_tokens(line):
    tokens = []
    for tok in _CIF_TOKEN.findall(line):
        if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in "'\"":
            tok = tok[1:-1]
        tokens.append(tok)
    return tokens


def cif_loop(path, category):
    """Column names and rows of one specified loop of an mmCIF file."""
    with open(path) as fh:
        lines = fh.read().splitlines()
    i = 0
    n = len(lines)
    while i < n:
        if lines[i].strip() == "loop_":
            j = i + 1
            while j < n and not lines[j].strip():
                j += 1
            if j < n and lines[j].strip().startswith(category + "."):
                break
        i += 1
    else:
        return [], []
    i += 1
    columns = []
    while i < n:
        stripped = lines[i].strip()
        if stripped.startswith(category + "."):
            columns.append(stripped.split()[0][len(category + "."):])
        elif stripped:
            break
        i += 1
    rows = []
    pending = []
    while i < n:
        line = lines[i]
        stripped = line.strip()
        i += 1
        if not stripped or stripped.startswith("#"):
            if stripped.startswith("#") and not pending:
                # A "#" line ends the loop in files from the PDB and AlphaFold
                break
            continue
        if stripped == "loop_" or stripped.startswith("_") or stripped.startswith("data_"):
            break
        if line.startswith(";"):
            # Multi-line text value
            text = [line[1:]]
            while i < n and not lines[i].startswith(";"):
                text.append(lines[i])
                i += 1
            i += 1
            pending.append("\n".join(text).strip())
        else:
            pending.extend(_cif_tokens(line))
        while len(pending) >= len(columns):
            rows.append(pending[:len(columns)])
            pending = pending[len(columns):]
    if pending:
        raise ValueError(f"{path}: the {category} loop ends part way through a row")
    return columns, rows


def read_cif(path):
    """Atoms of the first model of an mmCIF file, as dicts (coordinates in A)."""
    columns, rows = cif_loop(path, "_atom_site")
    if not columns:
        raise ValueError("%s has no _atom_site loop (no atoms)" % path)
    index = {name: k for k, name in enumerate(columns)}

    def column(*names):
        for name in names:
            if name in index:
                return index[name]
        return None

    c_group = column("group_PDB")
    c_name = column("auth_atom_id", "label_atom_id")
    c_alt = column("label_alt_id")
    c_res = column("auth_comp_id", "label_comp_id")
    c_chain = column("auth_asym_id", "label_asym_id")
    c_resid = column("auth_seq_id", "label_seq_id")
    c_icode = column("pdbx_PDB_ins_code")
    c_xyz = [column("Cartn_x"), column("Cartn_y"), column("Cartn_z")]
    c_occ = column("occupancy")
    c_b = column("B_iso_or_equiv")
    c_element = column("type_symbol")
    c_model = column("pdbx_PDB_model_num")
    missing = [name for name, c in (("atom name", c_name), ("residue name", c_res), ("residue number", c_resid),
                                     ("Cartn_x", c_xyz[0]), ("Cartn_y", c_xyz[1]), ("Cartn_z", c_xyz[2])) if c is None]
    if missing:
        raise ValueError("%s: the _atom_site loop has no %s" % (path, ", ".join(missing)))

    def value(row, c, default=""):
        if c is None:
            return default
        v = row[c]
        return default if v in (".", "?") else v

    def number(row, c, default):
        try:
            return float(value(row, c, default))
        except ValueError:
            return default

    atoms = []
    first_model = None
    first_alt = {}
    for row in rows:
        model = value(row, c_model)
        if first_model is None:
            first_model = model
        elif model != first_model:
            continue
        chain = value(row, c_chain)
        resid_text = value(row, c_resid)
        icode = value(row, c_icode)
        name = value(row, c_name)
        alt = value(row, c_alt)
        if alt:
            key = (chain, resid_text, icode, name)
            if first_alt.setdefault(key, alt) != alt:
                continue
        try:
            resid = int(resid_text)
            xyz = [float(row[c]) for c in c_xyz]
        except ValueError:
            continue
        atoms.append({
            "record": "HETATM" if value(row, c_group) == "HETATM" else "ATOM",
            "name": name,
            "altloc": alt[:1],
            "resname": _resname(value(row, c_res)),
            "chain": chain,
            "resid": resid,
            "icode": icode[:1],
            "xyz": xyz,
            "occupancy": number(row, c_occ, 1.0),
            "bfactor": number(row, c_b, 0.0),
            "element": value(row, c_element)[:2],
        })

    # PDB chain names are one character: longer ones are renamed in order
    chains = list(dict.fromkeys(a["chain"] for a in atoms))
    if any(len(c) > 1 for c in chains):
        taken = set(c for c in chains if len(c) == 1)
        free = (c for c in CHAIN_CHARS if c not in taken)
        renamed = {}
        for c in chains:
            if len(c) > 1:
                renamed[c] = next(free, c[0])
        print("Chain names longer than one character renamed: " +
              ", ".join("%s -> %s" % item for item in renamed.items()))
        for a in atoms:
            a["chain"] = renamed.get(a["chain"], a["chain"])
    return atoms


def format_pdb_atom(serial, atom):
    """One PDB ATOM/HETATM line. Serials and residue numbers wrap to fit their columns."""
    name = atom["name"]
    if len(name) < 4:
        name = " " + name
    x, y, z = atom["xyz"]
    return "%-6s%5d %-4s%1s%-4s%1s%4d%1s   %8.3f%8.3f%8.3f%6.2f%6.2f          %2s\n" % (
        atom["record"], serial % 100000, name[:4], atom["altloc"][:1], atom["resname"][:4], atom["chain"][:1] or " ",
        atom["resid"] % 10000, atom["icode"][:1], x, y, z, atom["occupancy"], atom["bfactor"], atom["element"][:2])


def write_pdb(atoms, out_path, title=None):
    with open(out_path, "w") as out:
        if title:
            out.write("REMARK MemPrO %s\n" % title)
        prev_chain = None
        serial = 0
        for atom in atoms:
            if prev_chain is not None and atom["chain"] != prev_chain and atom["record"] == "ATOM":
                out.write("TER\n")
            prev_chain = atom["chain"]
            serial += 1
            out.write(format_pdb_atom(serial, atom))
        out.write("END\n")


def as_pdb(path, out_dir, known_residues=()):
    """The PDB file MemPrO should read for the input structure at path.

    A PDB is used as it is. A .gro or .cif file is read and written as a PDB in out_dir, whose path is returned.
    known_residues are the residue names MemPrO knows, used to tell protein from solvent in a .gro file.
    """
    fmt = structure_format(path)
    if fmt == "pdb":
        return path
    atoms = read_gro(path, known_residues) if fmt == "gro" else read_cif(path)
    if not any(a["record"] == "ATOM" for a in atoms):
        raise ValueError("%s has no protein atoms" % path)
    out_path = os.path.join(out_dir, os.path.splitext(os.path.basename(path))[0] + "_input.pdb")
    write_pdb(atoms, out_path, title="converted from " + os.path.basename(path))
    print("Read %s (%s): %d atoms, written as %s" % (os.path.basename(path), fmt, len(atoms), out_path))
    return out_path
