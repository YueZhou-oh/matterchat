import json
import tempfile
import unittest
from pathlib import Path

from pymatgen.core import Lattice, Structure

from tools.build_agentic_dataset import BACKENDS, TASKS, export


class AgenticExportTest(unittest.TestCase):
    def test_simulation_and_checkpoint_paths(self):
        structure = Structure(Lattice.cubic(3), ["Si"], [[0, 0, 0]])
        record = dict.fromkeys(TASKS, False)
        record.update(structure=structure, magnetic_order=None, bandgap=1.2,
                      formation_energy=-0.03, energy_above_hull=0.01)
        data = {"mp-1": record, "mp-2": {**record, "is_magnetic": None}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "train"
            self.assertEqual(export(data, root, "train", 23, TASKS, BACKENDS), 17)
            rows = [json.loads(line) for line in (root / "records.jsonl").read_text().splitlines()]
            self.assertEqual({r["metadata"]["task"] for r in rows}, set(TASKS))
            self.assertEqual(json.loads((root / "summary.json").read_text())["skipped_missing_labels"],
                             {"is_magnetic": 1})
            for row in rows:
                system, user, assistant, tool, final = row["messages"]
                call, = assistant["tool_calls"]
                self.assertIn(call["function"]["name"], [s["function"]["name"] for s in row["tools"]])
                self.assertEqual(call["id"], tool["tool_call_id"])
                args = json.loads(call["function"]["arguments"])
                self.assertTrue((root / args["structure_path"]).is_file())
                self.assertIn(args["structure_path"], user["content"])
                self.assertEqual(args["property"], row["metadata"]["task"])
                self.assertEqual(json.loads(tool["content"])["result"], row["metadata"]["reference"])
                self.assertIn(row["metadata"]["reference"], final["content"])
            live = Path(tmp) / "live"
            def predictor(root, structure_path, property):
                self.assertEqual(len(Structure.from_file(root / structure_path)), 1)
                return "1.7 eV"
            export(data, live, "val", 23, ["bandgap"], ["mace"], predictor, limit=1)
            row = json.loads((live / "records.jsonl").read_text())
            self.assertEqual(row["metadata"]["reference"], "1.20000 eV")
            self.assertIn("1.7 eV", row["messages"][-1]["content"])
            self.assertEqual(row["metadata"]["result_source"], "checkpoint_prediction")
            with self.assertRaises(FileExistsError):
                export(data, live, "val", 23, TASKS, BACKENDS)


if __name__ == "__main__":
    unittest.main()
