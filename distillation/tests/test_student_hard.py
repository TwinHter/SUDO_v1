"""CPU checks for the separate hard-learning Student notebook."""
import ast
from collections import defaultdict
import json
from pathlib import Path
import random
import re
import tempfile
import unittest

import numpy as np


NOTEBOOK = Path(__file__).resolve().parents[1] / "experiments" / 'training' / "SUDO_Student_Hard_Legacy.ipynb"
ASPECTS = ["appearance", "aroma", "palate", "taste"]


def load_functions():
    notebook = json.loads(NOTEBOOK.read_text())
    code = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    wanted = {
        "hard_user",
        "label_user",
        "label_example",
        "hard_label_target",
        "hard_label_example",
        "hard_evidence_user",
        "hard_evidence_example",
        "label_distribution",
        "compute_hard_balance_weights",
        "sample_hard_mix",
        "parse_labels_for_mining",
        "find_wrong_aspects",
        "resolve_path",
        "gold_label_map",
        "inferred_rationale_conclusion",
        "rationale_problem",
        "teacher_identity_problem",
        "join_teacher_full",
    }
    tree = ast.parse(code)
    nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    namespace = {
        "json": json,
        "Path": Path,
        "re": re,
        "random": random,
        "np": np,
        "defaultdict": defaultdict,
        "ASPECTS": ASPECTS,
        "ACTIVE_LABEL_FORMAT": "semantic",
        "LABEL_FORMAT": ["semantic"],
        "SEM_RE": r"(R1|R2|SAME|MISSING)",
        "NUM_RE": r"(-1|1|0|null|none|2)",
        "SEM_TO_NUM": {"R1": 1, "R2": -1, "SAME": 0, "MISSING": None},
        "MAX_RATIONALE_WORDS": 14,
        "TEACHER_CONTRACT": "auto",
        "TEACHER_QUALITY_POLICIES": {
            "aspect_specific_v3": "format_eos_v1",
            "aspect_specific_v4": "format_eos_evidence_v2",
        },
        "LABEL_SYSTEM": "standard-four-aspect-label-system",
        "LABEL_INSTRUCTION": "Classify appearance, aroma, palate, and taste.",
        "HARD_LABEL_SYSTEM": "standard-four-aspect-label-system",
        "HARD_EVIDENCE_SYSTEM_V3": "hard-v3",
        "HARD_EVIDENCE_SYSTEM_V4": "hard-v4",
        "RATIONALE_LABEL_RE": re.compile(
            r"(?<![A-Za-z0-9_])(R1|R2|SAME|MISSING)(?![A-Za-z0-9_])", re.I
        ),
        "RATIONALE_CONCLUSION_RE": re.compile(
            r"\b(?:better|best|preferred|preferable|preference|equal|equally|same|"
            r"superior|inferior|wins?|winner|advantage|outperforms?|stronger|weaker)\b",
            re.I,
        ),
        "HARD_BALANCE": {
            "enabled": True,
            "strength": 2.0,
            "min_weight": 0.5,
            "max_weight": 2.0,
        },
    }
    namespace["render_label"] = lambda value: {
        1: "R1",
        -1: "R2",
        0: "SAME",
        None: "MISSING",
    }[value]
    def parse_labels(text):
        values = {
            "R1": 1,
            "R2": -1,
            "SAME": 0,
            "MISSING": None,
        }
        return {
            part.split("=", 1)[0]: values[part.split("=", 1)[1]]
            for part in text.split()
        }

    namespace["parse_labels"] = parse_labels
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
    return namespace


class HardStudentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = load_functions()

    def test_all_notebook_code_cells_compile(self):
        notebook = json.loads(NOTEBOOK.read_text())
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), f"cell-{index}", "exec")

    def test_example_weight_is_not_cancelled_at_batch_size_one(self):
        notebook = json.loads(NOTEBOOK.read_text())
        code = "\n".join(
            "".join(cell["source"])
            for cell in notebook["cells"]
            if cell["cell_type"] == "code"
        )
        start = code.index("class PerExampleMeanTrainer")
        end = code.index("\ndef label_user", start)
        trainer_code = code[start:end]
        self.assertIn("per_example=per_example*weights", trainer_code)
        self.assertNotIn("weights.sum()", trainer_code)

    def test_hard_target_uses_all_four_labels_and_standard_inference_prompt(self):
        gold = "appearance=R1 aroma=R2 palate=SAME taste=MISSING"
        row = {"input": "Review 1:\na\n\nReview 2:\nb", "gold": gold}
        target = self.ns["hard_label_target"](row, ["aroma", "taste"])
        self.assertEqual(target, gold)
        system, user, example_target, weight = self.ns["hard_label_example"](
            row, ["aroma", "taste"], 1.25
        )
        self.assertEqual(system, self.ns["LABEL_SYSTEM"])
        self.assertTrue(user.startswith("[LABEL]\n"))
        self.assertIn(self.ns["LABEL_INSTRUCTION"], user)
        self.assertEqual(example_target, gold)
        self.assertEqual(weight, 1.25)

    def test_balance_weights_keep_all_pairs_and_reduce_same_skew(self):
        def row(index, labels):
            return {
                "id": index,
                "gold": " ".join(
                    f"{aspect}={label}" for aspect, label in zip(ASPECTS, labels)
                ),
            }

        reference = [
            row(100, ["R1", "R2", "MISSING", "MISSING"]),
            row(101, ["R1", "R2", "SAME", "MISSING"]),
            row(102, ["R1", "R2", "SAME", "MISSING"]),
            row(103, ["R1", "R2", "MISSING", "MISSING"]),
        ]
        hard = [
            row(1, ["SAME", "SAME", "SAME", "R1"]),
            row(2, ["SAME", "SAME", "SAME", "R2"]),
            row(3, ["SAME", "SAME", "MISSING", "R1"]),
            row(4, ["SAME", "SAME", "MISSING", "R2"]),
        ]
        self.ns["prepared"] = {"train": reference}
        weights, info = self.ns["compute_hard_balance_weights"](hard)
        self.assertEqual(set(weights), {1, 2, 3, 4})
        self.assertAlmostEqual(sum(weights.values()) / len(weights), 1.0)
        self.assertLess(
            info["weighted_label_distribution"]["SAME"],
            info["hard_label_distribution"]["SAME"],
        )
        self.assertGreater(
            info["weighted_label_distribution"]["MISSING"],
            info["hard_label_distribution"]["MISSING"],
        )

    def test_mix_keeps_every_label_example_and_limits_evidence(self):
        labels = [("s", "u", f"label-{i}", 1.0) for i in range(10)]
        evidence = [("s", "u", f"evidence-{i}", 1.0) for i in range(10)]
        mixed, info = self.ns["sample_hard_mix"](labels, evidence, 0.2, 42)
        self.assertEqual(info["full_label_examples"], 10)
        self.assertEqual(info["used_evidence_examples"], 2)
        self.assertEqual(len(mixed), 12)
        self.assertTrue({x[2] for x in labels}.issubset({x[2] for x in mixed}))

    def test_mining_parser_marks_only_bad_or_missing_aspects_invalid(self):
        parsed, problems = self.ns["parse_labels_for_mining"](
            "appearance=R1 aroma=BAD palate=SAME taste=MISSING"
        )
        self.assertEqual(
            parsed,
            {"appearance": 1, "aroma": "INVALID", "palate": 0, "taste": None},
        )
        self.assertEqual(problems, {"aroma": "invalid label"})

        parsed, problems = self.ns["parse_labels_for_mining"](
            "appearance=R1 aroma=R2 palate=SAME"
        )
        self.assertEqual(parsed["taste"], "INVALID")
        self.assertEqual(problems["taste"], "missing aspect")

    def test_missing_mismatches_are_hard_in_both_directions(self):
        find_wrong = self.ns["find_wrong_aspects"]
        gold = {"appearance": None, "aroma": -1, "palate": 0, "taste": None}
        prediction = {"appearance": 1, "aroma": None, "palate": 0, "taste": None}
        self.assertEqual(find_wrong(gold, prediction), ["appearance", "aroma"])

    def test_v3_evidence_with_label_or_verdict_is_rejected(self):
        check = self.ns["rationale_problem"]
        self.assertEqual(
            check("R1 describes a persistent head.", "R1", "aspect_specific_v3"),
            "rationale restates a label",
        )
        self.assertEqual(
            check("The first review is better on foam.", "R1", "aspect_specific_v3"),
            "rationale contains a comparative conclusion",
        )
        self.assertIsNone(
            check(
                "Persistent foam contrasts with sparse visual detail.",
                "R1",
                "aspect_specific_v3",
            )
        )

    def test_teacher_v3_is_reused_with_all_four_aspects(self):
        record = {
            "id": 7,
            "sample_hash": "hash-7",
            "rationale_contract": "aspect_specific_v3",
            "label_format": "semantic",
            "gold": "appearance=R1 aroma=R2 palate=SAME taste=MISSING",
            "quality_status": "accepted",
            "finish_reason": "eos",
            "quality_check": "format_eos_v1",
            "aspects": ASPECTS,
            "rationale": {
                "appearance": "Persistent head contrasts with sparse visual detail.",
                "aroma": "Citrus and pine appear only in the second description.",
                "palate": "Both describe smooth, medium-bodied mouthfeel.",
                "taste": "Flavor details appear only in the first description.",
            },
        }
        request = {
            "id": 7,
            "sample_hash": "hash-7",
            "gold": record["gold"],
            "prediction": "...",
            "wrong_aspects": ["aroma", "taste"],
            "request_key": "request-7",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "teacher.jsonl"
            path.write_text(json.dumps(record) + "\n")
            self.ns["TEACHER_FULL_PATH"] = str(path)
            self.ns["prepared"] = {
                "train": [
                    {"id": 7, "sample_hash": "hash-7", "gold": record["gold"]}
                ]
            }
            accepted, rejected, _ = self.ns["join_teacher_full"]([request])
        self.assertEqual(rejected, {})
        self.assertEqual(len(accepted), 1)
        self.assertEqual(set(accepted[0]["teacher_rationale"]), set(ASPECTS))
        self.assertEqual(accepted[0]["teacher_contract"], "aspect_specific_v3")


if __name__ == "__main__":
    unittest.main()
