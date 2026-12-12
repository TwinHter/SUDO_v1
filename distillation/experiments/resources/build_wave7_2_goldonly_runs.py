"""Build Gold-Only pw=0.90 seed 123/2026 notebooks using Run 28's runtime.

Only static syntax, settings and worker-capture checks; no tests or training.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import re
from pathlib import Path
from pprint import pformat

from build_wave6_2_runs import ROLES, literal_settings, source


ROOT = Path(__file__).resolve().parents[2]
BEST = ROOT / "experiments/training/best_student"
PARENT = BEST / "wave5_6_runs/Run28_V39_Sem1Tok_GoldOnly_PW07_PWeight05_17B_s42.ipynb"
OUT = BEST / "wave7_2_goldonly_runs"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
RUNS = [(31, 123), (32, 2026)]


def build():
    parent = json.loads(PARENT.read_text())
    reference = literal_settings(source(parent["cells"][2]))
    OUT.mkdir(parents=True, exist_ok=True)
    for run, seed in RUNS:
        nb = copy.deepcopy(parent)
        output_dir = f"/kaggle/working/best_student_w7_r{run}_goldonly_pw09_p05_s{seed}"
        title = (f"V3.9 Wave 7 — Run {run}: Gold-Only, pw=0.90, p_w=0.5, "
                 f"seed={seed} — Kaggle 2×T4")
        nb["cells"][0]["source"] = (
            f"# {title}\n\n"
            "Dùng runtime Gold-Only Run 28, đổi pw thành 0.90 theo yêu cầu. K=0, EW=0.0; "
            "chỉ học nhãn Gold, không học evidence của Teacher. "
            f"SEED={seed}, SELECTION_SEED=42.\n\n"
            "Bật GPU T4 ×2 và Internet; gắn `nhphuoc/data-training` cùng "
            "`nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126`, rồi Run All. "
            "Giữ mount Teacher như đối chứng để ghi provenance; K=0/EW=0 nên "
            "không dùng evidence làm target training. Settings đã điền sẵn. "
            "Không gộp với Run 28 s42 (pw=0.70) để tính mean/std.\n"
        ).splitlines(keepends=True)

        settings, removed = re.subn(
            r"(?ms)^# === Run\d+ Settings Override[^\n]*\n.*?(?=^import os\n)",
            "", source(parent["cells"][2]),
        )
        if removed != 1:
            raise ValueError("Unexpected Run 28 Settings layout")
        changes = {
            "SEED": seed, "OUTPUT_DIR": output_dir, "MODEL_REVISION": REVISION,
            "LABEL_ENCODING": "1token_semantic", "EVIDENCE_PAIRS": 0,
            "EVIDENCE_LOSS_WEIGHT": 0.0,
            "DECISION_LOSS": {**reference["DECISION_LOSS"], "presence_pos_weight": 0.9},
        }
        assignments = {n.targets[0].id: n for n in ast.parse(settings).body
                       if isinstance(n, ast.Assign) and len(n.targets) == 1
                       and isinstance(n.targets[0], ast.Name)}
        lines = settings.splitlines(keepends=True)
        for name, value in sorted(changes.items(), key=lambda x: assignments[x[0]].lineno,
                                  reverse=True):
            node = assignments[name]
            comments = {
                "MODEL_REVISION": "  # Ghim đúng revision của Run 28.",
                "EVIDENCE_PAIRS": "  # Gold-Only: không chọn cặp học evidence.",
                "EVIDENCE_LOSS_WEIGHT": "  # Gold-Only: tắt evidence loss.",
            }
            rendered = pformat(value, sort_dicts=False) if isinstance(value, dict) else json.dumps(value)
            replacement = f"{name} = {rendered}{comments.get(name, '')}\n"
            lines[node.lineno - 1:node.end_lineno] = replacement.splitlines(keepends=True)
        lines[0] = f"# {title}\n"
        settings = "".join(lines)
        nb["cells"][2]["source"] = settings.splitlines(keepends=True)
        actual = literal_settings(settings)
        for name, value in reference.items():
            if actual.get(name) != changes.get(name, value):
                raise ValueError(f"Unexpected setting change: {name}")
        expected = {
            "STUDENT_MODEL": "Qwen/Qwen3-1.7B", "NUM_GPUS": 2,
            "EVIDENCE_PAIRS": 0, "EVIDENCE_LOSS_WEIGHT": 0.0,
            "SEED": seed, "SELECTION_SEED": 42, "RUN_TEST": True,
            "PREPARE_ONLY": False, "ENABLE_K5_GATING": False,
            "ENABLE_SOUP": False, "ENABLE_TRAIN_SWAP": True, "ENABLE_SYM_TTA": True,
            "LABEL_DECISION_WEIGHT": 3.0, "FORMAT_TOKEN_WEIGHT": 0.05,
        }
        if any(actual.get(k) != v for k, v in expected.items()):
            raise ValueError("Settings do not match Gold-Only experiment")
        if (actual["DECISION_LOSS"]["presence_pos_weight"],
            actual["DECISION_LOSS"]["presence_weight"]) != (0.9, 0.5):
            raise ValueError("Presence weights do not match requested pw=0.90, p_w=0.5")

        captured, hashes = [], {}
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            code = source(cell)
            compile(code, f"Run{run}:cell{idx}", "exec")
            cell["outputs"], cell["execution_count"] = [], None
            if idx != 2 and code != source(parent["cells"][idx]):
                raise ValueError("Runtime changed relative to Run 28")
            role = cell.get("metadata", {}).get("sudo_role")
            if role == "driver":
                continue
            tail = ast.parse(code).body[-1]
            call = tail.value if isinstance(tail, ast.Expr) else None
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    and call.func.id == "remember_worker_cell" and len(call.args) == 1
                    and ast.literal_eval(call.args[0]) == role):
                raise ValueError(f"Invalid worker capture: {role}")
            # Preserve the exact prefix captured by remember_worker_cell,
            # including trailing newlines, so hashes match runtime manifests.
            body = "".join(code.splitlines(keepends=True)[:tail.lineno - 1])
            captured.append((role, body))
            hashes[role] = hashlib.sha256(body.encode()).hexdigest()
        if [role for role, _ in captured] != ROLES:
            raise ValueError("Incomplete worker capture")
        # Read the export suffix from the unchanged launcher rather than
        # reconstructing an entry point that could drift from the runtime.
        runtime_tree = ast.parse(dict(captured)["clean_runtime"])
        launcher = next(n for n in runtime_tree.body if isinstance(n, ast.FunctionDef)
                        and n.name == "launch_clean_label_first")
        export = next(n for n in ast.walk(launcher) if isinstance(n, ast.Call)
                      and isinstance(n.func, ast.Attribute) and n.func.attr == "write_text"
                      and isinstance(n.func.value, ast.Name) and n.func.value.id == "script")
        worker_tail = ast.literal_eval(export.args[0].right)
        worker = "\n\n".join(body for _, body in captured) + worker_tail
        compile(worker, f"Run{run}:worker", "exec")
        nb["metadata"]["sudo_experiment"].update({
            "variant": f"v39-w7-r{run}-goldonly-pw09-p05-s{seed}",
            "parent": str(PARENT.relative_to(ROOT)),
            "parent_sha256": hashlib.sha256(PARENT.read_bytes()).hexdigest(),
            "runtime_reference_run": 28, "shared_source_hashes": hashes,
            "full_training_verified": False,
            "static_checks": "code_cells_and_captured_worker_compile; literal_settings_match",
        })
        nb["metadata"]["sudo_experiment"].pop("reference_seed42_run", None)
        dest = OUT / f"Run{run}_V39_Sem1Tok_GoldOnly_PW09_PWeight05_17B_s{seed}.ipynb"
        dest.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
        print(f"Built {dest.name}: K=0, EW=0, pw=0.9, p_w=0.5, seed={seed}")


if __name__ == "__main__":
    build()
