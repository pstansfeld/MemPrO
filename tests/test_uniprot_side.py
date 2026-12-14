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

    def setUp(self):
        self.record = dict(sequence=dict(value="AAAA"), features=[
            domain("Cytoplasmic", 1, 2), domain("Periplasmic", 3, 4)])
        self.meta = [("CA", "ALA", i, "A") for i in range(4)]
        self.positions = [(0, 1, z) for z in (-12, -13, 12, 13)]

    def test_whole_complex_and_manual_flip(self):
        with patch.object(u, "fetch", return_value=self.record) as get:
            ctx = u.load_records("", ["P0A6W3"])
        meta = self.meta + [("CA", "GLY", 1, "B")]
        positions = self.positions + [(4, 5, 6)]
        for rank, initial, manual in [(1, -1, 1), (2, 1, 1), (3, -1, -1)]:
            sign, _ = u.choose(ctx, rank, meta, positions, initial, manual)
            self.assertEqual(sign, manual)
        get.assert_called_once()
        ranks = ctx[1]["ranks"]
        self.assertEqual([r["corrected"] for r in ranks], [True, False, True])
        self.assertEqual([r["status"] for r in ranks], ["consistent", "consistent", "review"])
        self.assertEqual(ranks[0]["chains"]["B"]["status"], "unmapped")
        self.assertEqual(ranks[0]["initial_counts"]["conflict"], 2)
        self.assertEqual(ranks[0]["counts"]["agree"], 2)

    def test_missing_or_disputed_evidence(self):
        with patch.object(u, "fetch", side_effect=TimeoutError("offline")):
            ctx = u.load_records("", ["P0A6W3"])
        sign, _ = u.choose(ctx, 1, self.meta, self.positions, -1, 1)
        self.assertEqual(sign, -1)
        with tempfile.TemporaryDirectory() as tmp:
            u.save(ctx, tmp)
            report = json.loads((Path(tmp)/"uniprot_sidedness.json").read_text())
            self.assertEqual(report["ranks"][0]["status"], "unresolved")
            self.assertTrue(report["warnings"])
        with patch.object(u, "fetch", return_value=self.record):
            ctx = u.load_records("", ["P0A6W3"])
        second = [(a, r, i, "B") for a, r, i, c in self.meta]
        sign, _ = u.choose(ctx, 1, self.meta + second,
                           self.positions + self.positions[::-1], -1, 1)
        self.assertEqual(sign, -1)
        self.assertEqual(ctx[1]["ranks"][0]["status"], "review")
        self.record["features"].pop()
        sign, _ = u.choose(ctx, 2, self.meta, self.positions, -1, 1)
        self.assertEqual(sign, -1)

    def test_streamlined_cli(self):
        from mempro import MemPrO
        for options, expected in [([], False), (["-uni", "P0A940"], True),
                                  (["--uniprot"], True), (["--uniprot", "--uniprot-report"], True)]:
            with patch("sys.argv", ["mempro", "-f", "test.pdb"] + options), patch.object(MemPrO, "run") as run:
                MemPrO.main()
            args = run.call_args.args[0]
            self.assertEqual(args.streamlined, expected)
            self.assertEqual(args.uniprot_report, "--uniprot-report" in options)
