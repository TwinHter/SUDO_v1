import json
import ast
import random
import re
import unittest
import unicodedata
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments" / 'training'


def notebook_source(relative):
    path = EXPERIMENTS / relative
    payload = json.loads(path.read_text())
    return path, payload, "\n\n".join(
        "".join(cell.get("source", []))
        for cell in payload["cells"]
        if cell.get("cell_type") == "code"
    )


def extracted_functions(relative, names, namespace):
    _, _, source = notebook_source(relative)
    tree = ast.parse(source)
    nodes = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in names
    ]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), relative, "exec"), namespace)
    return namespace


class V2ExperimentTests(unittest.TestCase):
    def test_all_v2_code_cells_compile(self):
        notebooks = sorted(EXPERIMENTS.glob("*_V2.ipynb"))
        self.assertEqual(len(notebooks), 5)
        for path in notebooks:
            payload = json.loads(path.read_text())
            for index, cell in enumerate(payload["cells"]):
                if cell.get("cell_type") == "code":
                    compile("".join(cell.get("source", [])), f"{path}:cell-{index}", "exec")

    def test_teacher_has_independent_condition_and_supervision_contracts(self):
        _, _, source = notebook_source(
            "SUDO_Teacher_Supervision_V2.ipynb"
        )
        self.assertIn('TEACHER_CONDITION = "gold"', source)
        self.assertIn('TEACHER_SUPERVISION = "explanation"', source)
        self.assertIn('{"gold", "no_gold"}', source)
        self.assertIn('{"explanation", "evidence"}', source)
        self.assertIn("if TEACHER_CONDITION=='gold'", source)
        self.assertIn("Review 1: <phrase or NONE> | Review 2: <phrase or NONE>", source)
        self.assertIn("teacher_condition", source)
        self.assertIn("teacher_supervision", source)
        self.assertIn("evidence_span_is_grounded", source)
        self.assertIn("NUMERIC_TARGET_RELATION_RE", source)
        self.assertIn("format_eos_evidence_grounded_v3", source)

    def test_teacher_evidence_grounding_and_numeric_leakage_smoke(self):
        ns = extracted_functions(
            "SUDO_Teacher_Supervision_V2.ipynb",
            {
                "normalize_grounding_text",
                "evidence_span_is_grounded",
                "supervision_problem",
                "parse_rationales",
            },
            {
                "re": re,
                "unicodedata": unicodedata,
                "TEACHER_SUPERVISION": "evidence",
                "MAX_RATIONALE_WORDS": 15,
                "MAX_EVIDENCE_WORDS": 14,
                "RATIONALE_LABEL_RE": re.compile(
                    r"(?<![A-Za-z0-9_])(R1|R2|SAME|MISSING)(?![A-Za-z0-9_])",
                    re.I,
                ),
                "VERDICT_RE": re.compile(
                    r"\b(?:better|best|worse|preferred|preferable|winner|superior|inferior|equal|same)\b",
                    re.I,
                ),
                "NUMERIC_TARGET_RELATION_RE": re.compile(
                    r"\b(?:appearance|aroma|palate|taste)\b\s*(?:=|:|\bis\b)\s*(?:-1|0|1|null)\b",
                    re.I,
                ),
            },
        )
        row = {
            "reviewText_1": "A Dark-Amber body with a creamy head.",
            "reviewText_2": "White foam fades quickly.",
        }
        valid = "appearance: Review 1: dark amber | Review 2: white, foam"
        self.assertIsNotNone(ns["parse_rationales"](valid, ["appearance"], row=row))
        invalid = "appearance: Review 1: ruby body | Review 2: white foam"
        self.assertIsNone(ns["parse_rationales"](invalid, ["appearance"], row=row))
        self.assertEqual(
            ns["supervision_problem"]("aroma=-1", require_sentence=False),
            "contains numeric target relation",
        )
        self.assertIsNone(
            ns["supervision_problem"]("Review 1 has citrus notes", require_sentence=False)
        )
        ns["TEACHER_SUPERVISION"] = "explanation"
        self.assertEqual(
            ns["parse_rationales"](
                "appearance: An unquoted but valid free-form sentence.",
                ["appearance"],
                row=row,
            )["appearance"],
            "An unquoted but valid free-form sentence.",
        )

    def test_label_first_v2_weights_label_tokens_and_keeps_label_only_rows(self):
        _, _, source = notebook_source(
            "SUDO_Student_LabelFirst_V2.ipynb"
        )
        self.assertIn("class LabelFirstWeightedTrainer", source)
        self.assertIn("LABEL_TOKEN_WEIGHT = 8.0", source)
        self.assertIn("AUX_TOKEN_WEIGHT = 1.0", source)
        self.assertIn("labels=[(LABEL_FIRST_SYSTEM", source)
        self.assertIn("for row in prepared['train']", source)
        self.assertIn("target=row['gold']+'\\n'+AUX_MARKER", source)
        self.assertIn("decoded=[text.splitlines()[0].strip() for text in decoded]", source)
        self.assertIn("targets=labels[...,1:]", source)
        self.assertIn("weights=weights[...,1:]", source)
        self.assertIn("return_offsets_mapping=True", source)
        self.assertIn("def aligned_target_weights", source)
        self.assertIn("def debug_label_weight_spans", source)
        self.assertNotIn("label_tokens=len(tok(label_text", source)

    def test_label_first_offset_alignment_smoke(self):
        class CharacterTokenizer:
            is_fast = True
            eos_token = "§"

            def __call__(self, text, **kwargs):
                return {
                    "input_ids": list(range(len(text))),
                    "offset_mapping": [(i, i + 1) for i in range(len(text))],
                }

        ns = extracted_functions(
            "SUDO_Student_LabelFirst_V2.ipynb",
            {"aligned_target_weights"},
            {
                "AUX_MARKER": "<EVIDENCE>",
                "LABEL_TOKEN_WEIGHT": 8.0,
                "AUX_TOKEN_WEIGHT": 1.0,
            },
        )
        target = "appearance=R1 aroma=R2 palate=SAME taste=MISSING\n<EVIDENCE>\ntext"
        _, weights, label_count = ns["aligned_target_weights"](
            CharacterTokenizer(), target
        )
        boundary = target.index("\n<EVIDENCE>\n")
        self.assertEqual(label_count, boundary)
        self.assertTrue(all(weight == 8.0 for weight in weights[:boundary]))
        self.assertTrue(all(weight == 1.0 for weight in weights[boundary:]))

    def test_standard_student_v2_keeps_full_label_and_auxiliary_tasks_separate(self):
        _, _, source = notebook_source("SUDO_Student_Distillation_V2.ipynb")
        self.assertIn('RUN_STRATEGIES = ["rationale"]', source)
        self.assertIn('TEACHER_SUPERVISION = "evidence"', source)
        self.assertIn("labels=[label_example(row) for row in prepared['train']]", source)
        self.assertIn("auxiliary=[rationale_example", source)
        self.assertIn("sample_mix(labels,auxiliary,TRAIN['rationale_label_fraction'],SEED)", source)
        self.assertIn("adapter=run_training('rationale',examples,validation_task='label')", source)
        self.assertIn("evaluate_run('rationale',adapter,task='label')", source)

    def test_soft_kd_uses_length_normalized_auxiliary_scores_and_metadata(self):
        _, _, source = notebook_source("SUDO_SoftLabel_KD_V2.ipynb")
        self.assertIn("class SoftKDTrainer", source)
        self.assertIn("chosen=logp.gather", source)
        self.assertIn("scores.append((chosen*mask).sum(-1)/token_counts)", source)
        self.assertIn("scores.extend(((chosen*mask).sum(-1)/token_counts)", source)
        self.assertIn("student_scores=torch.cat(scores).view(batch,len(ASPECTS),4)", source)
        self.assertIn("kl_div(student_logp,teacher", source)
        self.assertIn("gold_loss+float(KD['lambda'])*kd_loss", source)
        for field in (
            "sample_hash",
            "teacher_model",
            "label_format",
            "temperature",
            "candidate_order",
            "probabilities",
            "length_normalized_sequence_scores",
            "candidate_token_counts",
            "score_normalization",
            "kd_task",
        ):
            self.assertIn(field, source)
        self.assertIn('KD_TASK = "aspect_level_auxiliary"', source)
        self.assertIn("log_candidate_tokenization", source)

    def test_hard_v2_preserves_joint_task_and_has_hard_sft_control(self):
        _, _, source = notebook_source(
            "SUDO_Student_Hard_V2.ipynb"
        )
        self.assertIn('STAGE2_MODE = "hard_kd"', source)
        self.assertIn("'hard_kd','hard_sft'", source)
        self.assertIn("normal_rows=[row for row in prepared['train'] if row['id'] not in hard_id_set]", source)
        self.assertIn("hard_sft_example", source)
        self.assertIn("return label_example(row,weight)", source)
        self.assertIn("join_teacher_hard", source)
        self.assertIn("rec.get('request_key')", source)
        self.assertIn("rec.get('aspects')==req['wrong_aspects']", source)
        self.assertIn("hard_evidence_example", source)
        self.assertIn("Requested aspects:", source)
        self.assertIn("MIN_WRONG_ASPECTS = 2", source)
        self.assertIn("def is_hard_example", source)
        self.assertIn("wrong_aspect_count", source)
        self.assertIn("deterministic_hard_cap", source)
        self.assertNotIn("stratified_hard_cap", source)
        self.assertIn("normal_labels={row['id']:label_example(row)", source)
        self.assertIn("hard_labels={row['id']:hard_sft_example", source)
        self.assertIn("sample_stage2_mix(normal_labels,hard_labels,evidence", source)
        self.assertIn("'systems':[LABEL_SYSTEM,HARD_LABEL_SYSTEM,HARD_EVIDENCE_SYSTEM]", source)
        self.assertNotIn("HARD_EVIDENCE_SYSTEM_V3", source)
        self.assertNotIn("HARD_EVIDENCE_SYSTEM_V4", source)
        self.assertIn("parsed_stage1_prediction", source)
        self.assertIn("wrong_transitions", source)
        self.assertIn("stage1_checkpoint", source)

    def test_hard_definition_and_shared_full_label_mix_smoke(self):
        ns = extracted_functions(
            "SUDO_Student_Hard_V2.ipynb",
            {
                "is_hard_example",
                "deterministic_pool_sample",
                "zero_loss_control",
                "sample_stage2_mix",
            },
            {
                "MIN_WRONG_ASPECTS": 2,
                "random": random,
                "math": __import__("math"),
                "NUM_GPUS": 2,
                "TRAIN_BATCH_SIZE": 1,
                "GRAD_ACCUM_STEPS": 4,
                "TRAIN": {"epochs": 2},
            },
        )
        self.assertFalse(ns["is_hard_example"](["aroma"]))
        self.assertTrue(ns["is_hard_example"](["aroma", "taste"]))
        normal = {i: ("normal", "user", f"normal-{i}", 1.0) for i in range(7)}
        hard = {
            100 + i: ("hard", "user", f"hard-{i}", 1.0) for i in range(3)
        }
        evidence = {
            100 + i: ("evidence", "user", f"evidence-{i}", 1.0)
            for i in range(3)
        }
        sft, sft_info = ns["sample_stage2_mix"](
            normal, hard, {}, 0.30, 0.20, 42, "hard_sft"
        )
        kd, kd_info = ns["sample_stage2_mix"](
            normal, hard, evidence, 0.30, 0.20, 42, "hard_kd"
        )
        self.assertEqual(sft_info["selected_normal_ids"], kd_info["selected_normal_ids"])
        self.assertEqual(sft_info["selected_hard_ids"], kd_info["selected_hard_ids"])
        self.assertEqual(sft_info["auxiliary_id_schedule"], kd_info["auxiliary_id_schedule"])
        self.assertEqual(sft_info["gold_pool_size"], 10)
        self.assertEqual(sft_info["hard_gold_count"], 3)
        self.assertAlmostEqual(sft_info["actual_hard_label_fraction"], 0.30)
        self.assertEqual(sft_info["total_training_examples"], kd_info["total_training_examples"])
        self.assertEqual(
            sft_info["effective_total_optimizer_steps"],
            kd_info["effective_total_optimizer_steps"],
        )
        self.assertEqual(sft_info["zero_loss_control_count"], 2)
        self.assertEqual(kd_info["teacher_evidence_count"], 2)
        self.assertEqual(sum(item[3] == 0.0 for item in sft), 2)
        self.assertEqual(sum(item[0] == "evidence" for item in kd), 2)
