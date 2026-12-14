"""Opt-in, read-only validation of the final orientation against UniProtKB."""
import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import median
from urllib.request import urlopen

if __package__:
    from .structure_io import _cif_tokens, cif_loop, structure_format
    from .topology import AA_RESNAMES
else:
    from structure_io import _cif_tokens, cif_loop, structure_format
    from topology import AA_RESNAMES


def accession(value):
    value = value.upper()
    if not re.fullmatch(r"(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})", value):
        raise argparse.ArgumentTypeError("Expected a canonical UniProt accession, e.g. P0A6W3")
    return value


def discover(filename):
    """Use explicit identifiers only. Never send a protein sequence or path."""
    match = re.match(r"AF-([A-Z0-9]+)-F[0-9]+(?:-|\.)", Path(filename).name.upper())
    if match:
        return [accession(match[1])]
    ids = set()
    if structure_format(str(filename)) == "cif":
        columns, rows = cif_loop(filename, "_struct_ref")
        references = [dict(zip(columns, row)) for row in rows]
        if not references:
            # A single UniProt cross-reference is often written as scalar tags.
            scalar = {}
            with open(filename) as source:
                for line in source:
                    if line.lstrip().startswith("_struct_ref."):
                        tokens = _cif_tokens(line)
                        if len(tokens) == 2:
                            scalar[tokens[0].split(".", 1)[1]] = tokens[1]
            references.append(scalar)
        for ref in references:
            if ref.get("db_name") == "UNP":
                key = ref.get("pdbx_db_accession", "")
                if key not in ("", ".", "?"):
                    ids.add(accession(key))
        return sorted(ids)
    with open(filename) as source:
        for line in source:
            if line.startswith(("ATOM  ", "HETATM")):
                break
            if line.startswith("DBREF ") and line[26:32].strip() == "UNP":
                ids.add(accession(line[33:41].strip()))
    return sorted(ids)


def fetch(key):
    with urlopen(f"https://rest.uniprot.org/uniprotkb/{key}.json", timeout=15) as response:
        data = json.load(response)
    if data.get("primaryAccession") != key or not data.get("sequence", {}).get("value"):
        raise ValueError("Missing sequence or redirected accession")
    return data


def backbone(path):
    chains = defaultdict(dict)
    with open(path) as source:
        for line in source:
            if not line.startswith("ATOM  ") or line[12:16].strip() not in ("CA", "BB"):
                continue
            aa = AA_RESNAMES.get(line[17:21].strip(), "X")
            z = float(line[46:54])
            if math.isfinite(z):
                chains[line[21]].setdefault(line[22:27], (aa, z))
    return chains


def map_depths(residues, sequence, width=7):
    """Use only exact, unique sequence anchors. PDB numbering may be offset."""
    query = "".join(aa for aa, z in residues)
    if query == sequence:
        return {i: z for i, (_, z) in enumerate(residues, 1)}
    offsets = {}
    for i in range(len(query) - width + 1):
        word = query[i:i+width]
        j = sequence.find(word)
        if j < 0 or "X" in word or sequence.find(word, j+1) >= 0:
            continue
        for k in range(width):
            if offsets.setdefault(i+k, j+k) != j+k:
                return {}
    indices = list(offsets.values())
    if len(indices) < max(14, len(query)*0.7) or indices != sorted(set(indices)):
        return {}
    return {j+1: residues[i][1] for i, j in offsets.items()}


def domain_signs(features):
    labels = {f.get("description", "").split(";")[0].strip().lower() for f in features}
    sides = {"cytoplasmic": -1, "extracellular": 1, "lumenal": 1, "luminal": 1,
             "mitochondrial matrix": -1, "stromal": -1, "thylakoid lumenal": 1}
    # The periplasm is above the inner membrane and below the outer one.
    if ("cytoplasmic" in labels) != ("extracellular" in labels):
        sides["periplasmic"] = 1 if "cytoplasmic" in labels else -1
    if "mitochondrial matrix" in labels:
        sides.update({"mitochondrial intermembrane": 1, "mitochondrial intermembrane space": 1})
    return sides


def score(record, depths):
    features = [f for f in record.get("features", []) if f["type"] == "Topological domain"]
    sides = domain_signs(features)
    rows = []
    for f in features:
        label = f.get("description", "")
        sign = sides.get(label.split(";")[0].strip().lower())
        start, end = (f["location"][k] for k in ("start", "end"))
        zs = []
        if all(p.get("modifier") == "EXACT" and p.get("value") for p in (start, end)):
            zs = [z for i, z in depths.items() if start["value"] <= i <= end["value"]]
        z = median(zs) if zs else None
        result = "excluded"
        if sign and len(zs) >= 2 and abs(z) >= 10:
            result = "agree" if sign*z > 0 else "conflict"
        rows.append(dict(feature=f, expected_sign=sign, observed=len(zs), median_z=z, result=result))
    return rows


def validate(filename, requested, directory, ranks):
    records, warnings = {}, []
    keys = set(requested)
    if "auto" in keys:
        keys.remove("auto")
        try:
            keys.update(discover(filename))
        except (OSError, ValueError, argparse.ArgumentTypeError) as exc:
            warnings.append(str(exc))
    if not keys:
        warnings.append("No accession found. Supply --uniprot ACCESSION.")
    for key in sorted(keys):
        try:
            records[key] = fetch(key)
        except (OSError, ValueError) as exc:
            warnings.append(f"{key}: {exc}")
    reports = []
    for rank in range(1, ranks+1):
        folder = Path(directory) / f"Rank_{rank}"
        chains = backbone(folder / f"oriented_rank_{rank}.pdb")
        results = {}
        for chain, residues in chains.items():
            matches = {}
            for key, data in records.items():
                depths = map_depths(list(residues.values()), data["sequence"]["value"])
                if depths:
                    matches[key] = depths
            if len(matches) != 1:
                results[chain] = dict(status="ambiguous" if matches else "unmapped")
                continue
            key, depths = next(iter(matches.items()))
            rows = score(records[key], depths)
            results[chain] = dict(accession=key, mapped=len(depths), domains=rows)
        rows = [row for c in results.values() for row in c.get("domains", [])]
        counts = {s: sum(r["result"] == s for r in rows) for s in ("agree", "conflict", "excluded")}
        status = "review" if counts["conflict"] else "consistent" if counts["agree"] else "unresolved"
        note = f"UniProt rank {rank}: {status}, {counts['agree']} agree, {counts['conflict']} conflict, {counts['excluded']} excluded"
        reports.append(dict(rank=rank, status=status, counts=counts, chains=results))
        if rank == 1:
            for warning in warnings:
                print("WARNING: UniProt", warning)
            print(note)
        with (folder / f"info_rank_{rank}.txt").open("a") as info:
            print("\n"+note, file=info)
    return dict(accessions=sorted(keys), warnings=warnings, ranks=reports)


def parse_key(value):
    return "auto" if value == "auto" else accession(value)


def write_report(filename, requested, directory, ranks, final_dir=None):
    path = Path(final_dir or directory) / "uniprot_sidedness.json"
    try:
        report = validate(filename, requested, directory, 1 if final_dir else ranks)
    except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
        print("WARNING: UniProt validation unavailable:", exc)
        report = dict(warnings=[str(exc)], ranks=[])
    path.write_text(json.dumps(report, indent=2)+"\n")
