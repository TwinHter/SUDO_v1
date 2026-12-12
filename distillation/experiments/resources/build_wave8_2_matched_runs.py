"""Build missing pw=0.90/p_w=0.5 controls: Gold-Only s42 and Main s2026.

Checks are static only: settings, code syntax and exact worker export.
No settings execution, model calls, tests or training.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path
from pprint import pformat

from build_wave6_2_runs import ROLES, literal_settings, source


ROOT = Path(__file__).resolve().parents[2]
BEST = ROOT / "experiments/training/best_student"
PARENT = BEST / "wave7_2_goldonly_runs/Run31_V39_Sem1Tok_GoldOnly_PW09_PWeight05_17B_s123.ipynb"
OUT = BEST / "wave8_2_matched_runs"
RUNS = [(33, "GoldOnly", 42, 0, 0.0, 31, 20),
        (34, "Main", 2026, 1660, 0.5, 26, 32)]


def build():
    parent = json.loads(PARENT.read_text())
    reference = literal_settings(source(parent["cells"][2]))
    OUT.mkdir(parents=True, exist_ok=True)
    for run, family, seed, quota, weight, runtime_run, paired_run in RUNS:
        nb = copy.deepcopy(parent)
        tag = "goldonly" if family == "GoldOnly" else "main"
        output_dir = f"/kaggle/working/best_student_w8_r{run}_{tag}_pw09_p05_s{seed}"
        title = (f"V3.9 Wave 8 — Run {run}: {family}, pw=0.90, p_w=0.5, "
                 f"seed={seed} — Kaggle 2×T4")
        supervision = ("Chỉ học nhãn Gold, không có evidence targets. " if quota == 0 else
                       "Học nhãn Gold và auxiliary evidence của Teacher trên 1.660 cặp. ")
        nb["cells"][0]["source"] = (
            f"# {title}\n\n"
            f"K={quota}, EW={weight}; SEED={seed}, SELECTION_SEED=42. "
            + supervision + f"Đối chứng cùng seed: Run {paired_run}. "
            "Train mới từ base model, không cần checkpoint cũ.\n\n"
            "Bật GPU T4 ×2 và Internet; gắn `nhphuoc/data-training` cùng "
            "`nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126` bản raw, rồi Run All. "
            "Settings và output riêng đã điền sẵn. Gold-Only vẫn giữ mount Teacher "
            "để preparation/provenance chạy như các đối chứng. "
            "Best checkpoint chọn bằng Val F1 (tie-band 0.001, Exact/later epoch), sau đó chạy Test.\n"
        ).splitlines(keepends=True)

        changes = {"SEED": seed, "OUTPUT_DIR": output_dir,
                   "EVIDENCE_PAIRS": quota, "EVIDENCE_LOSS_WEIGHT": weight}
        settings = source(parent["cells"][2])
        assignments = {n.targets[0].id: n for n in ast.parse(settings).body
                       if isinstance(n, ast.Assign) and len(n.targets) == 1
                       and isinstance(n.targets[0], ast.Name)}
        lines = settings.splitlines(keepends=True)
        for name, value in sorted(changes.items(), key=lambda item: assignments[item[0]].lineno,
                                  reverse=True):
            node = assignments[name]
            lines[node.lineno - 1:node.end_lineno] = [f"{name} = {pformat(value)}\n"]
        lines[0] = f"# {title}\n"
        settings = "".join(lines)
        nb["cells"][2]["source"] = settings.splitlines(keepends=True)
        actual = literal_settings(settings)
        if actual != {**reference, **changes}:
            raise ValueError("Unexpected change outside the requested settings")
        expected = {
            "STUDENT_MODEL": "Qwen/Qwen3-1.7B",
            "MODEL_REVISION": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
            "LABEL_ENCODING": "1token_semantic", "DECISION_LOSS_MODE": "4logit",
            "NUM_GPUS": 2, "QUANT_4BIT": True, "SELECTION_SEED": 42,
            "RUN_TEST": True, "PREPARE_ONLY": False,
            "ENABLE_TRAIN_SWAP": True, "ENABLE_SYM_TTA": True,
            "ENABLE_K5_GATING": False, "ENABLE_SOUP": False,
            "LABEL_DECISION_WEIGHT": 3.0, "FORMAT_TOKEN_WEIGHT": 0.05,
        }
        if any(actual.get(k) != v for k, v in expected.items()):
            raise ValueError("Settings do not match the paired experiment")
        if (actual["DECISION_LOSS"]["presence_pos_weight"],
            actual["DECISION_LOSS"]["presence_weight"]) != (0.9, 0.5):
            raise ValueError("Incorrect presence weights")

        captured, hashes = [], {}
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            code = source(cell)
            compile(code, f"Run{run}:cell{idx}", "exec")
            cell["outputs"], cell["execution_count"] = [], None
            if idx != 2 and code != source(parent["cells"][idx]):
                raise ValueError("Runtime differs from the executed parent")
            role = cell.get("metadata", {}).get("sudo_role")
            if role == "driver":
                continue
            tail = ast.parse(code).body[-1]
            call = tail.value if isinstance(tail, ast.Expr) else None
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    and call.func.id == "remember_worker_cell" and len(call.args) == 1
                    and ast.literal_eval(call.args[0]) == role):
                raise ValueError(f"Invalid worker capture: {role}")
            body = "".join(code.splitlines(keepends=True)[:tail.lineno - 1])
            captured.append((role, body))
            hashes[role] = hashlib.sha256(body.encode()).hexdigest()
        if [role for role, _ in captured] != ROLES:
            raise ValueError("Incomplete worker capture")
        tree = ast.parse(dict(captured)["clean_runtime"])
        launcher = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                        and n.name == "launch_clean_label_first")
        export = next(n for n in ast.walk(launcher) if isinstance(n, ast.Call)
                      and isinstance(n.func, ast.Attribute) and n.func.attr == "write_text"
                      and isinstance(n.func.value, ast.Name) and n.func.value.id == "script")
        worker_tail = ast.literal_eval(export.args[0].right)
        compile("\n\n".join(body for _, body in captured) + worker_tail, f"Run{run}:worker", "exec")
        nb["metadata"]["sudo_experiment"] = {
            "version": "3.9", "variant": f"v39-w8-r{run}-{tag}-pw09-p05-s{seed}",
            "platform": "kaggle_2xT4", "parent": str(PARENT.relative_to(ROOT)),
            "parent_sha256": hashlib.sha256(PARENT.read_bytes()).hexdigest(),
            "runtime_reference_run": runtime_run, "paired_reference_run": paired_run,
            "shared_source_hashes": hashes, "full_training_verified": False,
            "static_checks": "code_cells_and_exact_exported_worker_compile; literal_settings_match",
        }
        dest = OUT / f"Run{run}_V39_Sem1Tok_{family}_PW09_PWeight05_17B_s{seed}.ipynb"
        dest.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
        print(f"Built {dest.name}: K={quota}, EW={weight}, pw=0.9, p_w=0.5, seed={seed}")


if __name__ == "__main__":
    build()
