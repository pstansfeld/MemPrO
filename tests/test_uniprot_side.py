import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mempro import uniprot_side as u


def domain(label, first, last):
    return dict(type="Topological domain", description=label, location={
        k: dict(value=v, modifier="EXACT") for k, v in (("start", first), ("end", last))})


class TestUniProt(unittest.TestCase):
    def test_compartments(self):
        def side(*labels):
            return u.domain_signs([domain(s, 1, 3) for s in labels]).get("periplasmic")
        self.assertEqual(side("Periplasmic", "Extracellular; loop 1"), -1)
        self.assertEqual(side("Cytoplasmic", "Periplasmic"), 1)
        self.assertIsNone(side("Periplasmic"))
        self.assertIsNone(side("Cytoplasmic", "Extracellular", "Periplasmic"))

    def test_offsets_and_gaps(self):
        seq = "MAVRKSALTWVQDPHCEYFG"
        query = seq[2:10] + seq[12:]
        result = u.map_depths(list(zip(query, range(len(query)))), seq)
        self.assertEqual(list(result), list(range(3, 11))+list(range(13, 21)))
        self.assertFalse(u.map_depths(list(zip(query, range(len(query)))), seq*2))

    def test_accessions(self):
        self.assertEqual(u.discover("AF-P0A6W3-F1-model_v6.cif"), ["P0A6W3"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"numeric.cif"
            path.write_text("loop_\n_struct_ref.db_name\n_struct_ref.pdbx_db_accession\nUNP P0A6W3\n#\n")
            self.assertEqual(u.discover(path), ["P0A6W3"])
            path.write_text("_struct_ref.db_name UNP\n_struct_ref.pdbx_db_accession P0A6W3\n")
            self.assertEqual(u.discover(path), ["P0A6W3"])
            path = Path(tmp)/"test.pdb"
            path.write_text("DBREF  1ABC A    1   360  UNP    P0A6W3   MRAY_ECOLI\n")
            self.assertEqual(u.discover(path), ["P0A6W3"])

    def test_two_ranks(self):
        record = dict(sequence=dict(value="AAAA"), features=[
            domain("Cytoplasmic", 1, 2), domain("Periplasmic", 3, 4)])
        with tempfile.TemporaryDirectory() as tmp:
            for rank, sign in enumerate((1, -1), 1):
                folder = Path(tmp)/f"Rank_{rank}"
                folder.mkdir()
                pdb = folder/f"oriented_rank_{rank}.pdb"
                pdb.write_text("".join(
                    f"ATOM  {i:5d}  CA  ALA A{i+50:4d}    {0.:8.3f}{0.:8.3f}{sign*z:8.3f}\n"
                    for i,z in enumerate((-12,-13,12,13))))
            with patch.object(u, "fetch", return_value=record) as get:
                report = u.validate("", ["P0A6W3"], tmp, 2)
            get.assert_called_once()
            self.assertEqual([r["status"] for r in report["ranks"]], ["consistent", "review"])
            with patch.object(u, "fetch", side_effect=TimeoutError("offline")):
                u.write_report("", ["P0A6W3"], tmp, 2)
            report = json.loads((Path(tmp)/"uniprot_sidedness.json").read_text())
            self.assertEqual(report["ranks"][0]["status"], "unresolved")
            self.assertTrue(report["warnings"])
