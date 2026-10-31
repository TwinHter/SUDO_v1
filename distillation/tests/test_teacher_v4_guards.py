"""CPU regressions for V4 evidence validation and interrupted Kaggle runs."""
import ast
import contextlib
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
import time
from types import SimpleNamespace
import unicodedata
import unittest
from unittest.mock import patch

import numpy as np


EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments" / 'training'
TEACHER = "SUDO_Teacher_Supervision_V4.ipynb"
STUDENT = "SUDO_Student_Rationale_V4.ipynb"


def tree(filename):
    notebook = json.loads((EXPERIMENTS / filename).read_text())
    return ast.parse("\n".join("".join(c["source"]) for c in notebook["cells"]
                               if c["cell_type"] == "code"))


def load(filename, names, namespace):
    nodes = [node for node in tree(filename).body
             if (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names)
             or (isinstance(node, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id in names for t in node.targets))]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), filename, "exec"), namespace)
    return namespace


class V4GuardsTests(unittest.TestCase):
    def setUp(self):
        self.ns = dict(re=re, unicodedata=unicodedata, math=math, json=json,
                       hashlib=hashlib, Path=Path, np=np, os=os, time=time,
                       random=random, gc=gc, TEACHER_SUPERVISION="evidence",
                       TEACHER_CONDITION="gold", MAX_EVIDENCE_WORDS=14,
                       HIGH_PRIORITY_MAX_EVIDENCE_WORDS=12, MAX_RATIONALE_WORDS=14,
                       RATIONALE_CONTRACT="sudo_gold_evidence_v4",
                       QUALITY_POLICY="format_eos_multispan_token_grounded_v5")
        load(TEACHER, {
            "numeric_gold", "RATIONALE_LABEL_RE", "VERDICT_RE",
            "NUMERIC_TARGET_RELATION_RE", "EVIDENCE_TARGET_RELATION_RE",
            "normalize_grounding_text", "evidence_span_is_grounded",
            "evidence_span_is_v3_grounded", "v3_priority_reasons",
            "gold_relation_for_aspect", "supervision_problem",
            "evidence_contains_target_label", "parse_evidence_side",
            "normalized_response_lines", "parse_rationales", "read_jsonl",
            "teacher_record_key", "VALIDATION_REVISION", "validated_cached_record",
            "TeacherInputTooLong", "EVIDENCE_VALIDATION_FEEDBACK",
            "teacher_retry_suffix", "tokenize_teacher_prompt", "teacher_worker_main",
            "run_teacher_format",
        }, self.ns)
        self.row = {"id": 0, "reviewText_1": "same sweet flavor",
                    "reviewText_2": "bright amber", "gold": "taste=MISSING"}
        self.req = {"id": 0, "prompt_hash": "prompt", "sample_hash": "sample",
                    "request_key": None, "row": self.row, "aspects": ["taste"],
                    "prompt": "reviews"}
        self.raw = "taste: Review 1: same sweet flavor | Review 2: NONE"
        self.rec = {**{k: self.req[k] for k in ("id", "prompt_hash", "sample_hash", "request_key")},
                    "raw_output": self.raw, "gold": self.row["gold"],
                    "quality_status": "accepted", "finish_reason": "eos",
                    "rationale_contract": self.ns["RATIONALE_CONTRACT"],
                    "quality_check": self.ns["QUALITY_POLICY"],
                    "teacher_condition": "gold", "teacher_supervision": "evidence"}

    def test_gold_mapping_rejects_fractional_and_boolean_values(self):
        for filename in (TEACHER, STUDENT):
            ns = load(filename, {"numeric_gold"}, {"np": np, "math": math})
            for value in (0.9, -1.5, 2.8, True, False, np.bool_(True), float("inf")):
                with self.subTest(filename=filename, value=value):
                    with self.assertRaises(ValueError):
                        ns["numeric_gold"](value)
            for value, expected in ((1, 1), (-1.0, -1), ("0", 0), (2, None),
                                    (None, None), (float("nan"), None)):
                self.assertEqual(ns["numeric_gold"](value), expected)

    def test_two_few_shots_are_grounded_and_use_full_four_aspect_contract(self):
        load(TEACHER, {"configure_teacher_prompts", "teacher_messages"}, self.ns)
        aspects = ["appearance", "aroma", "palate", "taste"]
        for label_format in ("semantic", "numeric"):
            for condition in ("gold", "no_gold"):
                for cap in (8, 12, 14):
                    self.ns.update(ACTIVE_LABEL_FORMAT=label_format,
                                   TEACHER_CONDITION=condition,
                                   MAX_EVIDENCE_WORDS=cap, MODE="full")
                    self.ns["configure_teacher_prompts"]()
                    examples = self.ns["TEACHER_EXAMPLES"]
                    self.assertEqual(len(examples), 2)
                    for index, example in enumerate(examples):
                        user = example["user"]
                        first, second = user.split("Review 1:\n", 1)[1].split("\n\nReview 2:\n", 1)
                        second = second.split("\n\n", 1)[0]
                        gold = ("appearance=R1 aroma=R2 palate=MISSING taste=SAME" if index == 0
                                else "appearance=MISSING aroma=MISSING palate=MISSING taste=SAME")
                        if label_format == "numeric":
                            gold = gold.replace("R1", "1").replace("R2", "-1").replace("MISSING", "null").replace("SAME", "0")
                        row = {"reviewText_1": first, "reviewText_2": second}
                        parsed = self.ns["parse_rationales"](example["assistant"], aspects, gold, row)
                        self.assertIsNotNone(parsed, (label_format, condition, cap, index))
                        self.assertEqual(self.ns["v3_priority_reasons"](
                            example["assistant"], parsed, aspects, row), [])
                        self.assertEqual("Gold labels:" in user, condition == "gold")
                    for is_qwen in (True, False):
                        messages = self.ns["teacher_messages"]("actual request", is_qwen)
                        self.assertEqual([m["role"] for m in messages],
                                         ["system", "user", "assistant", "user", "assistant", "user"])
                        self.assertEqual(messages[-1]["content"], "actual request" if is_qwen
                                         else [{"type": "text", "text": "actual request"}])
        self.ns["MODE"] = "hard"
        self.assertEqual(len(self.ns["teacher_messages"]("actual", True)), 2)
        self.ns.update(MODE="full", TEACHER_SUPERVISION="explanation")
        self.ns["configure_teacher_prompts"]()
        self.assertEqual(len(self.ns["teacher_messages"]("actual", True)), 2)
        self.ns.update(TEACHER_SUPERVISION="evidence", TEACHER_EXAMPLES=[{}, {}, {}])
        with self.assertRaises(AssertionError):
            self.ns["teacher_messages"]("actual", True)

    def test_second_few_shot_is_in_generation_cache_signature(self):
        load(TEACHER, {"configure_teacher_prompts", "teacher_prompt", "requests_for_mode"}, self.ns)
        self.ns.update(
            ACTIVE_LABEL_FORMAT="semantic", MODE="full", ASPECTS=["appearance", "aroma", "palate", "taste"],
            TEACHER_MODEL="Qwen/Qwen3-8B", MAX_NEW_TOKENS=384, MAX_INPUT_TOKENS=2048,
            PROMPT_REVISION="p4-same-examples", QUANT_4BIT=True, MAX_SAMPLES=None,
            active_start_from=lambda: None, active_extra_ids=lambda: [], retry_ids_from_path=lambda: None,
            prepared={"train": [{**self.row, "sample_hash": "sample", "input": "reviews"}]},
            signature=lambda value: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest(),
        )
        self.ns["configure_teacher_prompts"]()
        with contextlib.redirect_stdout(io.StringIO()):
            before = self.ns["requests_for_mode"]()[0]["prompt_hash"]
            self.ns["TEACHER_EXAMPLES"][1]["assistant"] += "changed example"
            after = self.ns["requests_for_mode"]()[0]["prompt_hash"]
        self.assertNotEqual(before, after)

    def test_compact_prompt_keeps_evidence_constraints_and_dynamic_caps(self):
        load(TEACHER, {"configure_teacher_prompts"}, self.ns)
        for label_format in ("semantic", "numeric"):
            for cap in (8, 12, 14):
                self.ns.update(ACTIVE_LABEL_FORMAT=label_format, MAX_EVIDENCE_WORDS=cap)
                self.ns["configure_teacher_prompts"]()
                full = self.ns["TEACHER_FULL_SYSTEM"]
                for rule in ("Gold labels are authoritative", "each review independently",
                             "negation, intensity, qualifiers and scope", "every word occurs in its review",
                             "both NONE only when neither", "ignoring case/punctuation",
                             "without inventing sentiment or preference", "no synonyms or new inflections",
                             "no required chunk count", "appearance, aroma, palate, taste order",
                             f"At most {cap} total words across chunks per review/aspect"):
                    self.assertIn(rule, full)
                nonmissing = "R1/R2/SAME" if label_format == "semantic" else "1/-1/0"
                missing = "MISSING" if label_format == "semantic" else "null"
                self.assertIn(f"For {nonmissing}, both sides must be non-NONE", full)
                self.assertIn(f"For {missing}, at least one side must be NONE", full)
                suffix = self.ns["teacher_retry_suffix"](["format failure"])
                self.assertIn(f"at most {cap} words per review/aspect", suffix)
                self.assertIn("requested aspect lines", suffix)
                self.assertIn("Generate a new response following all system rules", suffix)
                self.assertNotIn("Correct it", suffix)
                self.assertNotIn("complete sentences", suffix)

    def test_evaluative_example_and_context_rule_do_not_equate_intensity_with_preference(self):
        load(TEACHER, {"configure_teacher_prompts"}, self.ns)
        self.ns["ACTIVE_LABEL_FORMAT"] = "semantic"
        self.ns["configure_teacher_prompts"]()
        first, second = self.ns["TEACHER_EXAMPLES"]
        self.assertIn("appearance=R1 aroma=R2 palate=MISSING taste=SAME", first["user"])
        self.assertIn("intense citrus aroma is overpowering and unpleasant", first["user"])
        self.assertIn("faint citrus aroma is subtle and delightful", first["user"])
        self.assertIn("aroma: Review 1: intense citrus aroma ; overpowering and unpleasant | Review 2: faint citrus aroma ; subtle and delightful", first["assistant"])
        self.assertIn("not attractive", first["assistant"])
        self.assertIn("palate: Review 1: NONE | Review 2: feels silky on the tongue", first["assistant"])
        system = self.ns["TEACHER_FULL_SYSTEM"]
        self.assertIn("Identify aspects from context", system)
        self.assertIn("Do not invent missing information, sentiment or preference", system)
        self.assertNotIn("do not infer", system.lower())
        self.assertIn("their evaluations are similar or the text does not establish a preference", system)
        self.assertIn("roasted coffee ; dark chocolate", second["assistant"])

    def test_teacher_student_accept_source_words_but_reject_target_relations(self):
        student = load(STUDENT, {
            "TEACHER_LABEL_RE", "TEACHER_NUMERIC_RELATION_RE",
            "EVIDENCE_TARGET_RELATION_RE", "normalize_grounding_text",
            "evidence_chunk_is_grounded", "evidence_contains_target_label",
            "canonical_evidence_side",
        }, dict(re=re, unicodedata=unicodedata, MAX_EVIDENCE_WORDS=14))
        teacher_side = self.ns["parse_evidence_side"]
        for evidence, source in (("same sweet flavor", "the SAME, sweet flavor"),
                                 ("missing hop aroma", "a missing hop aroma"),
                                 ("better flavor", "a better flavor"),
                                 ("sweet;flavor", "sweet flavor")):
            self.assertIsNotNone(teacher_side(evidence, source))
            result, problem = student["canonical_evidence_side"](evidence, source)
            self.assertIsNone(problem)
            self.assertIsNotNone(result)
        for evidence in ("SAME", "MISSING", "R1", "R2 flavor", "taste=SAME",
                         "aroma=-1", "taste: 0", "taste is R2", "invented flavor"):
            source = "R1 R2 SAME MISSING taste aroma is flavor -1 0"
            self.assertIsNone(teacher_side(evidence, source), evidence)
            self.assertIsNotNone(student["canonical_evidence_side"](evidence, source)[1])
        # Free-form explanation still uses its original strict label check.
        self.assertEqual(self.ns["supervision_problem"](
            "The same sweet flavor is present.", require_sentence=True), "contains target label")

    def test_tail_recovery_preserves_prefix_and_allows_safe_append(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "out.jsonl"
            fragment = b'{"text":"\xe1\xbb'
            p.write_bytes(b'{"id":1}\n' + fragment)
            with self.assertRaises((json.JSONDecodeError, UnicodeDecodeError)):
                self.ns["read_jsonl"](p)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(self.ns["read_jsonl"](p, recover_tail=True), [{"id": 1}])
            self.assertEqual(next(Path(folder).glob("*.bin")).read_bytes(), fragment)
            with p.open("a") as handle:
                handle.write('{"id":2}\n')
            self.assertEqual(self.ns["read_jsonl"](p), [{"id": 1}, {"id": 2}])

    def test_complete_or_middle_corruption_is_never_silently_removed(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "out.jsonl"
            for raw in (b'{"id":1}\nBROKEN\n', b'BROKEN\n{"id":2}\n'):
                p.write_bytes(raw)
                with self.assertRaises(json.JSONDecodeError):
                    self.ns["read_jsonl"](p, recover_tail=True)
                self.assertEqual(p.read_bytes(), raw)

    def test_valid_final_record_without_newline_gets_separator(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "out.jsonl"
            p.write_text('{"id":1}')
            self.assertEqual(self.ns["read_jsonl"](p, recover_tail=True), [{"id": 1}])
            self.assertEqual(p.read_bytes(), b'{"id":1}\n')

    def test_shard_merge_retains_completed_records_outside_selection(self):
        run = next(x for x in tree(TEACHER).body if isinstance(x, ast.FunctionDef)
                   and x.name == "run_teacher_format")
        merge = next(x for x in run.body if isinstance(x, ast.FunctionDef)
                     and x.name == "merge_shard")
        with tempfile.TemporaryDirectory() as folder:
            target, shard = Path(folder) / "out.jsonl", Path(folder) / "shard.jsonl"
            other = {**self.rec, "id": 1}
            shard.write_text("\n".join(json.dumps(r) for r in (self.rec, other)) + "\n")
            self.ns.update(output_path=target, saved={}, request_keys=set())
            exec(compile(ast.Module(body=[merge], type_ignores=[]), "merge_shard", "exec"), self.ns)
            self.assertEqual(self.ns["merge_shard"](shard), 2)
            self.assertEqual({r["id"] for r in self.ns["read_jsonl"](target)}, {0, 1})
            self.assertFalse(shard.exists())
            # Recovered duplicates do not add duplicate examples.
            shard.write_text(json.dumps(self.rec) + "\n")
            self.assertEqual(self.ns["merge_shard"](shard), 0)

    def test_cache_identity_and_current_validation_are_checked(self):
        validate = self.ns["validated_cached_record"]
        self.assertIsNotNone(validate(self.rec, self.req))
        for field in ("sample_hash", "request_key", "prompt_hash"):
            changed = {**self.rec, field: "different"}
            self.assertIsNone(validate(changed, self.req))
        for changed in ({**self.rec, "finish_reason": "length"},
                        {**self.rec, "raw_output": "taste: Review 1: pineapple | Review 2: NONE"}):
            self.assertIsNone(validate(changed, self.req))

    def test_cached_priority_is_recomputed_when_only_high_cap_changes(self):
        validate = self.ns["validated_cached_record"]
        high = validate(self.rec, self.req)
        self.assertEqual(high["quality_priority"], "high")
        self.ns["HIGH_PRIORITY_MAX_EVIDENCE_WORDS"] = 2
        low = validate(high, self.req)
        self.assertEqual(low["quality_priority"], "low")
        self.assertEqual(low["high_priority_max_evidence_words"], 2)
        self.ns["HIGH_PRIORITY_MAX_EVIDENCE_WORDS"] = 12
        self.assertEqual(validate(low, self.req)["quality_priority"], "high")

    def test_cached_run_persists_priority_and_keeps_unselected_history(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stem = "teacher_full_gold_evidence_Qwen3-8B_semantic_151026_p3-independent-context"
            output = root / (stem + ".jsonl")
            output.write_text("\n".join(json.dumps(r) for r in (
                {**self.rec, "quality_priority": "high"}, {**self.rec, "id": 9})) + "\n")
            (root / (stem + "_gpu0.jsonl")).write_text(json.dumps({**self.rec, "id": 10}) + "\n")
            self.ns.update(
                ROOT=root, RUN_DATE="151026", MODE="full", ACTIVE_LABEL_FORMAT="semantic",
                TEACHER_MODEL="Qwen/Qwen3-8B", PROMPT_REVISION="p3-independent-context",
                QUANT_4BIT=True, NUM_GPUS=2, RETRIES=2, SEED=42, PRINT_SAMPLES=0,
                MAX_INPUT_TOKENS=2048, MAX_REVIEW_CHARS=None,
                HIGH_PRIORITY_MAX_EVIDENCE_WORDS=2,
                requests_for_mode=lambda: [self.req], active_start_from=lambda: None,
                retry_ids_from_path=lambda: None, active_extra_ids=lambda: [],
                active_retry_ids_path=lambda: None, cpu_rss_gb=lambda: 1.,
                fmt_metric=lambda value: str(value),
                AutoTokenizer=SimpleNamespace(from_pretrained=lambda _: "tokenizer"),
                tokenize_teacher_prompt=lambda *args: {"input_ids": SimpleNamespace(shape=(1, 10))},
                torch=SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 2,
                    empty_cache=lambda: None)),
            )
            with contextlib.redirect_stdout(io.StringIO()):
                self.ns["run_teacher_format"]()
            records = {r["id"]: r for r in self.ns["read_jsonl"](output)}
            self.assertEqual(set(records), {0, 9, 10})
            self.assertEqual(records[0]["quality_priority"], "low")
            self.assertEqual(records[0]["high_priority_max_evidence_words"], 2)
            metrics = json.loads((root / (stem + "_run_metrics.json")).read_text())
            self.assertEqual(metrics["fresh_attempted"], 0)
            self.assertEqual(metrics["valid_outputs"], 1)

    def test_evidence_preflight_checks_retry_before_launch(self):
        self.ns.update(
            torch=SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 2)),
            NUM_GPUS=2, RETRIES=2, TEACHER_MODEL="Qwen/Qwen3-8B", PRINT_SAMPLES=0,
            MAX_REVIEW_CHARS=None, requests_for_mode=lambda: [self.req],
            MODE="full", ACTIVE_LABEL_FORMAT="semantic", QUANT_4BIT=True,
            PROMPT_REVISION="p3-independent-context", RUN_DATE="151026",
            active_start_from=lambda: None, active_extra_ids=lambda: [],
            retry_ids_from_path=lambda: None,
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda _: "tokenizer"),
        )
        calls = []
        def tokenize(processor, is_qwen, prompt):
            calls.append(prompt)
            if len(prompt) > 50:
                raise self.ns["TeacherInputTooLong"]("retry exceeds cap")
            return {"input_ids": SimpleNamespace(shape=(1, 10))}
        self.ns["tokenize_teacher_prompt"] = tokenize
        with tempfile.TemporaryDirectory() as folder:
            self.ns["ROOT"] = Path(folder)
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(self.ns["TeacherInputTooLong"]):
                self.ns["run_teacher_format"]()
        self.assertGreater(len(calls), 1)
        self.assertIn("Previous evidence response failed validation", calls[-1])

    def test_worker_input_overflow_rejects_one_request_then_continues(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            requests = [self.req, {**self.req, "id": 1}]
            (root / "input.jsonl").write_text("\n".join(json.dumps(r) for r in requests) + "\n")
            calls = []
            def generate(*args):
                calls.append(args[-1])
                if len(calls) == 2:
                    raise self.ns["TeacherInputTooLong"]("Teacher input=2100 tokens exceeds cap")
                finish = "length" if len(calls) == 1 else "eos"
                return self.raw, .1, 20, {"finish_reason": finish, "input_tokens": 100, "output_tokens": 20}
            self.ns.update(
                MODE="full", ACTIVE_LABEL_FORMAT="semantic", TEACHER_MODEL="fake",
                PROMPT_REVISION="p3-independent-context", QUANT_4BIT=True,
                RETRIES=2, SEED=42, PRINT_SAMPLES=0, TEACHER_FULL_SYSTEM="system",
                active_start_from=lambda: None, cpu_rss_gb=lambda: 1., generate_one=generate,
                load_teacher=lambda: ("model", "processor", True),
                torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None,
                    reset_peak_memory_stats=lambda: None, empty_cache=lambda: None)),
                gpu_metrics=lambda: {"gpu_peak_allocated_gb": 1., "gpu_peak_reserved_gb": 1.},
            )
            env = dict(SUDO_GPU_ID="0", SUDO_SHARD_INPUT=str(root / "input.jsonl"),
                       SUDO_SHARD_OUTPUT=str(root / "out.jsonl"),
                       SUDO_SHARD_STATUS=str(root / "status"), SUDO_SHARD_METRICS=str(root / "metrics"))
            with patch.dict(os.environ, env), contextlib.redirect_stdout(io.StringIO()):
                self.ns["teacher_worker_main"]()
            accepted = self.ns["read_jsonl"](root / "out.jsonl")
            rejected = self.ns["read_jsonl"](root / "quality_review_out.jsonl")
            self.assertEqual([r["id"] for r in accepted], [1])
            self.assertEqual([r["id"] for r in rejected], [0])
            self.assertIn("2100", rejected[0]["problems"][0])
            self.assertEqual((root / "status").read_text(), "2")
            self.assertEqual(len(calls), 3)


if __name__ == "__main__":
    unittest.main()
