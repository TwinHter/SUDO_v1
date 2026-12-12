"""Build matched seed-123 notebooks from Wave 5 Run 23/27.

Only notebook syntax, literal settings and worker capture are checked here.
No settings/runtime execution, dependency installation, tests or training.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BEST = ROOT / "experiments/training/best_student"
OUT = BEST / "wave6_2_runs"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
ROLES = ["settings", "prompts", "setup", "data", "metrics",
         "baseline_helpers", "source_spans", "clean_runtime"]
RUNS = [(29, 23, "05", 0.5), (30, 27, "10", 1.0)]


def source(cell):
    return "".join(cell["source"])


def literal_settings(code):
    values = {}
    for node in ast.parse(code).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            name = node.targets[0]
            if isinstance(name, ast.Name):
                try:
                    values[name.id] = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    pass
    return values


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    for run, reference_run, tag, pw in RUNS:
        original = BEST / "wave5_6_runs" / (
            f"Run{reference_run}_V39_Sem1Tok_PW{tag}_PWeight05_17B_s42.ipynb"
        )
        parent = json.loads(original.read_text())
        nb = copy.deepcopy(parent)
        output_dir = f"/kaggle/working/best_student_w6_r{run}_pw{tag}_p05_s123"
        title = (f"V3.9 Wave 6 — Run {run}: pw={pw:.2f}, p_w=0.5, "
                 "seed=123 — Kaggle 2×T4")
        nb["cells"][0]["source"] = (
            f"# {title}\n\n"
            f"Đối chứng seed 42: Run {reference_run}. Train mới từ cùng base model; "
            "SEED=123, SELECTION_SEED=42, K=1660, LDW/FTW/EW=3.0/0.05/0.5.\n\n"
            "Bật GPU T4 ×2 và Internet; gắn `nhphuoc/data-training` cùng "
            "`nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126`, rồi Run All. "
            "Settings đã điền sẵn; best checkpoint chọn bằng Val, sau đó chạy Test.\n"
        ).splitlines(keepends=True)

        settings = source(nb["cells"][2])
        settings, removed = re.subn(
            r"(?ms)^# === Run\d+ Settings Override[^\n]*\n.*?(?=^import os\n)",
            "", settings,
        )
        if removed != 1:
            raise ValueError(f"Unexpected Settings override layout: {original}")
        changes = {
            "SEED": 123, "OUTPUT_DIR": output_dir,
            "MODEL_REVISION": REVISION, "LABEL_ENCODING": "1token_semantic",
        }
        lines = settings.splitlines(keepends=True)
        assignments = {node.targets[0].id: node for node in ast.parse(settings).body
                       if isinstance(node, ast.Assign) and len(node.targets) == 1
                       and isinstance(node.targets[0], ast.Name)}
        for name, value in changes.items():
            node = assignments[name]
            if node.lineno != node.end_lineno:
                raise ValueError(f"Expected single-line setting: {name}")
            comment = "  # Ghim đúng revision của Run 23/27." if name == "MODEL_REVISION" else ""
            lines[node.lineno - 1] = f"{name} = {json.dumps(value)}{comment}\n"
        lines[0] = f"# {title}\n"
        settings = "".join(lines)
        nb["cells"][2]["source"] = settings.splitlines(keepends=True)

        actual = literal_settings(settings)
        reference = literal_settings(source(parent["cells"][2]))
        for name, value in reference.items():
            expected = changes.get(name, value)
            if actual.get(name) != expected:
                raise ValueError(f"Unexpected setting change: {name}")
        if (actual["DECISION_LOSS"]["presence_pos_weight"],
            actual["DECISION_LOSS"]["presence_weight"],
            actual["SEED"], actual["SELECTION_SEED"], actual["NUM_GPUS"],
            actual["EVIDENCE_PAIRS"], actual["RUN_TEST"], actual["PREPARE_ONLY"]
        ) != (pw, 0.5, 123, 42, 2, 1660, True, False):
            raise ValueError("Run settings do not match requested experiment")

        captured, hashes = [], {}
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            code = source(cell)
            compile(code, f"Run{run}:cell{idx}", "exec")
            cell["execution_count"], cell["outputs"] = None, []
            if idx != 2 and code != source(parent["cells"][idx]):
                raise ValueError("Runtime changed relative to seed-42 notebook")
            role = cell.get("metadata", {}).get("sudo_role")
            if role == "driver":
                continue
            tree = ast.parse(code)
            tail = tree.body[-1]
            call = tail.value if isinstance(tail, ast.Expr) else None
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    and call.func.id == "remember_worker_cell" and len(call.args) == 1
                    and ast.literal_eval(call.args[0]) == role):
                raise ValueError(f"Invalid worker capture: {role}")
            body = "\n".join(code.splitlines()[:tail.lineno - 1]).rstrip() + "\n"
            captured.append((role, body))
            hashes[role] = hashlib.sha256(body.encode()).hexdigest()
        if [role for role, _ in captured] != ROLES:
            raise ValueError("Incomplete worker capture")
        compile("\n".join(body for _, body in captured), f"Run{run}:worker", "exec")

        nb["metadata"]["sudo_experiment"].update({
            "variant": f"v39-w6-r{run}-sem1tok-pw{tag}-p05-s123",
            "parent": str(original.relative_to(ROOT)),
            "parent_sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
            "reference_seed42_run": reference_run,
            "shared_source_hashes": hashes,
            "full_training_verified": False,
            "static_checks": "code_cells_and_captured_worker_compile; literal_settings_match",
        })
        dest = OUT / f"Run{run}_V39_Sem1Tok_PW{tag}_PWeight05_17B_s123.ipynb"
        dest.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
        print(f"Built {dest.name}: pw={pw}, p_w=0.5, seed=123, out={output_dir}")


if __name__ == "__main__":
    build()
