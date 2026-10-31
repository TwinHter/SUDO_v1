"""CPU smoke tests for V3-strict priority and high-before-low Student sampling."""
import ast
import importlib.util
import json
from pathlib import Path
import random
import re
import unittest
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments" / 'training'


def notebook_function(notebook_name, function_name):
    notebook = json.loads((EXPERIMENTS / notebook_name).read_text())
    source = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )
    tree = ast.parse(source)
    node = next(
        item for item in tree.body
        if isinstance(item, ast.FunctionDef) and item.name == function_name
    )
    namespace = {"random": random}
    exec(compile(ast.Module(body=[node], type_ignores=[]), notebook_name, "exec"), namespace)
    return namespace[function_name]


def notebook_function_with_namespace(notebook_name, function_name, namespace):
    notebook = json.loads((EXPERIMENTS / notebook_name).read_text())
    source = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )
    tree = ast.parse(source)
    node = next(
        item for item in tree.body
        if isinstance(item, ast.FunctionDef) and item.name == function_name
    )
    exec(compile(ast.Module(body=[node], type_ignores=[]), notebook_name, "exec"), namespace)
    return namespace[function_name]


SCRIPT = ROOT / "tools" / "revalidate_teacher_v4.py"
SPEC = importlib.util.spec_from_file_location("revalidate_teacher_v4", SCRIPT)
REVALIDATE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(REVALIDATE)


class TeacherPriorityTests(unittest.TestCase):
    def test_v3_v4_notebooks_compile(self):
        for path in sorted(EXPERIMENTS.glob("*_V[34].ipynb")):
            notebook = json.loads(path.read_text())
            for index, cell in enumerate(notebook["cells"]):
                if cell.get("cell_type") == "code":
                    compile("".join(cell.get("source", [])), f"{path}:cell-{index}", "exec")

    def test_student_uses_high_before_low(self):
        for notebook in (
            "SUDO_Student_Distillation_V3.ipynb",
            "SUDO_Student_Rationale_V4.ipynb",
        ):
            sample_mix = notebook_function(notebook, "sample_mix")
            labels = [("label", "user", f"label-{index}") for index in range(4)]
            high = [(index, ("high", "user", f"high-{index}")) for index in range(5)]
            low = [(100 + index, ("low", "user", f"low-{index}")) for index in range(3)]
            _, info = sample_mix(labels, high, low, 0.5, 42)
            self.assertEqual(info["target_auxiliary"], 4)
            self.assertEqual(info["selected_high_slots"], 4)
            self.assertEqual(info["selected_low_slots"], 0)

            _, info = sample_mix(labels, high[:3], low, 0.4, 42)
            self.assertEqual(info["target_auxiliary"], 6)
            self.assertEqual(info["selected_high_slots"], 3)
            self.assertEqual(info["selected_low_slots"], 3)
            self.assertEqual(info["repeated_slots_after_all_unique_exhausted"], 0)

    def test_student_v3_accepts_only_declared_token_grounded_low(self):
        record = {
            "id": 7,
            "sample_hash": "sample",
            "label_format": "semantic",
            "teacher_condition": "gold",
            "teacher_supervision": "evidence",
            "rationale_contract": "sudo_gold_evidence_v3",
            "quality_status": "accepted",
            "finish_reason": "eos",
            "quality_check": "format_eos_multispan_grounded_v4",
            "quality_priority": "low",
            "priority_reasons": ["token_grounded_noncontiguous"],
            "low_priority_validation_policy": "token_grounded_noncontiguous_balanced_v1",
            "gold": "appearance=R1 aroma=MISSING palate=MISSING taste=MISSING",
            "rationale": {
                "appearance": {
                    "review_1": "dark head",
                    "review_2": "pale foam",
                },
                "aroma": {"review_1": "NONE", "review_2": "NONE"},
                "palate": {"review_1": "NONE", "review_2": "NONE"},
                "taste": {"review_1": "NONE", "review_2": "NONE"},
            },
        }
        row = {
            "id": 7,
            "sample_hash": "sample",
            "gold": record["gold"],
            "reviewText_1": "A dark amber pour with a lasting head.",
            "reviewText_2": "Pale gold beneath soft foam.",
        }
        for notebook in (
            "SUDO_Student_Distillation_V3.ipynb",
            "SUDO_Student_LabelFirst_V3.ipynb",
        ):
            namespace = {
                "re": re,
                "unicodedata": unicodedata,
                "MAX_EVIDENCE_WORDS": 12,
                "ACTIVE_LABEL_FORMAT": "semantic",
                "TEACHER_CONDITION": "gold",
                "TEACHER_SUPERVISION": "evidence",
                "RATIONALE_CONTRACT": "sudo_gold_evidence_v3",
                "ASPECTS": ["appearance", "aroma", "palate", "taste"],
                "LOW_PRIORITY_VALIDATION_POLICY": "token_grounded_noncontiguous_balanced_v1",
                "TEACHER_LABEL_RE": re.compile(
                    r"(?<![A-Za-z0-9_])(R1|R2|SAME|MISSING)(?![A-Za-z0-9_])", re.I
                ),
                "TEACHER_NUMERIC_RELATION_RE": re.compile(
                    r"\b(?:appearance|aroma|palate|taste)\b\s*(?:=|:|\bis\b)\s*"
                    r"(?:-1|0|1|null)\b", re.I
                ),
            }
            for function_name in (
                "normalize_grounding_text",
                "evidence_chunk_is_grounded",
                "evidence_chunk_words_are_grounded",
                "canonical_evidence_side",
                "gold_relation",
                "validated_supervision",
            ):
                notebook_function_with_namespace(notebook, function_name, namespace)
            normalized, problem = namespace["validated_supervision"](record, row)
            self.assertIsNone(problem)
            self.assertEqual(normalized["appearance"]["review_1"], "dark head")

            invalid = dict(record)
            invalid.pop("low_priority_validation_policy")
            _, problem = namespace["validated_supervision"](invalid, row)
            self.assertEqual(problem, "low priority validation policy mismatch")

            hallucinated = dict(record)
            hallucinated["rationale"] = dict(record["rationale"])
            hallucinated["rationale"]["appearance"] = {
                "review_1": "dark pineapple", "review_2": "pale foam"
            }
            _, problem = namespace["validated_supervision"](hallucinated, row)
            self.assertIn("ungrounded evidence chunk", problem)

    def test_v4_priority_reports_relaxation_reasons(self):
        record = {
            "prompt": (
                "Review 1:\nalpha beta gamma delta epsilon zeta eta theta iota kappa "
                "lambda mu nu. citrus hops and light pine character.\n\n"
                "Review 2:\npale gold and white foam.\n\nGold labels:\n"
                "appearance=R1 aroma=R1 palate=MISSING taste=MISSING"
            ),
            "raw_output": "placeholder",
        }
        rationale = {
            aspect: {"review_1": "NONE", "review_2": "NONE"}
            for aspect in REVALIDATE.ASPECTS
        }
        rationale["aroma"] = {
            "review_1": "citrus light pine character",
            "review_2": "NONE",
        }
        rationale["appearance"] = {
            "review_1": "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu",
            "review_2": "pale gold",
        }
        record["raw_output"] = REVALIDATE.canonical_raw(rationale)
        reasons = REVALIDATE.v3_priority_reasons(record, rationale)
        self.assertIn("token_grounded_noncontiguous", reasons)
        self.assertIn("evidence_words_over_v3_limit", reasons)
        recovered = REVALIDATE.v3_priority_reasons(
            record, rationale, recovered_from_review=True
        )
        self.assertIn("recovered_from_quality_review", recovered)

    def test_student_v4_priority_supports_explanation_and_removes_stale_reason(self):
        namespace = {
            "TEACHER_SUPERVISION": "explanation",
            "inferred_v3_priority_reasons": lambda *args: (_ for _ in ()).throw(
                AssertionError("evidence inference must not run for explanation")
            ),
        }
        teacher_priority = notebook_function_with_namespace(
            "SUDO_Student_Rationale_V4.ipynb", "teacher_priority", namespace
        )
        priority, reasons, problem = teacher_priority({}, {}, {"appearance": "text"})
        self.assertEqual((priority, reasons, problem),
                         ("high", ["passes_native_validator"], None))

        namespace["TEACHER_SUPERVISION"] = "evidence"
        namespace["inferred_v3_priority_reasons"] = (
            lambda *args: ["token_grounded_noncontiguous"]
        )
        priority, reasons, problem = teacher_priority(
            {"quality_priority": "high", "priority_reasons": ["passes_v3_strict"]},
            {}, {},
        )
        self.assertEqual(priority, "low")
        self.assertNotIn("passes_v3_strict", reasons)
        self.assertIn("token_grounded_noncontiguous", reasons)
        self.assertIsNone(problem)


if __name__ == "__main__":
    unittest.main()
