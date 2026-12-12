"""Build six Main experiments at fixed pw=0.90, p_w=0.5, train swap OFF.

Run35–37: drop standalone format-token CE only, seeds42/123/2026.
Prompt/serialization/teacher-forcing/constrained decoding remain unchanged;
the evidence objective still includes boilerplate within each evidence line.
Run38: reference at seed2026.
Run39: EW1.0 at seed2026. Run40: Main reference at seed42.
Runs38–40 keep format0.05. All runs keep LR2e-4.
Only static checks; no model/tests/training.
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
PARENT = BEST / "wave8_2_matched_runs/Run34_V39_Sem1Tok_Main_PW09_PWeight05_17B_s2026.ipynb"
OUT = BEST / "wave9_6_ablation_runs"
SEEDS = (42, 123, 2026)
BASELINES = {42: 20, 123: 26, 2026: 34}
RUNS = ([(35 + i, "NoFormatNoSwap", "nofmt_noswap", seed, 0.0, 0.5, 2e-4)
         for i, seed in enumerate(SEEDS)] + [
    (38, "NoSwapReference", "noswap_ref", 2026, 0.05, 0.5, 2e-4),
    (39, "NoSwapEW1", "noswap_ew1", 2026, 0.05, 1.0, 2e-4),
    (40, "NoSwapReference", "noswap_ref", 42, 0.05, 0.5, 2e-4),
])


def captured_sources(nb, run):
    captured, hashes = [], {}
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        code = source(cell)
        compile(code, f"Run{run}:cell{idx}", "exec")
        cell["outputs"], cell["execution_count"] = [], None
        role = cell.get("metadata", {}).get("sudo_role")
        if role == "driver":
            continue
        tail = ast.parse(code).body[-1]
        call = tail.value if isinstance(tail, ast.Expr) else None
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                and call.func.id == "remember_worker_cell" and len(call.args) == 1
                and ast.literal_eval(call.args[0]) == role):
            raise ValueError(f"Invalid terminal worker capture: {role}")
        body = "".join(code.splitlines(keepends=True)[:tail.lineno - 1])
        captured.append((role, body))
        hashes[role] = hashlib.sha256(body.encode()).hexdigest()
    if [role for role, _ in captured] != ROLES:
        raise ValueError("Incomplete or reordered worker capture")
    runtime = ast.parse(dict(captured)["clean_runtime"])
    launcher = next(n for n in runtime.body if isinstance(n, ast.FunctionDef)
                    and n.name == "launch_clean_label_first")
    export = next(n for n in ast.walk(launcher) if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Attribute) and n.func.attr == "write_text"
                  and isinstance(n.func.value, ast.Name) and n.func.value.id == "script")
    worker_tail = ast.literal_eval(export.args[0].right)
    compile("\n\n".join(body for _, body in captured) + worker_tail, f"Run{run}:worker", "exec")
    return hashes


def build():
    parent = json.loads(PARENT.read_text())
    reference = literal_settings(source(parent["cells"][2]))
    expected = {
        "STUDENT_MODEL": "Qwen/Qwen3-1.7B",
        "MODEL_REVISION": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "LABEL_ENCODING": "1token_semantic", "LABEL_FORMAT": ["semantic"],
        "DECISION_LOSS_MODE": "4logit", "NUM_GPUS": 2, "QUANT_4BIT": True,
        "EVIDENCE_PAIRS": 1660, "EVIDENCE_LOSS_WEIGHT": 0.5, "SELECTION_SEED": 42,
        "LABEL_DECISION_WEIGHT": 3.0, "FORMAT_TOKEN_WEIGHT": 0.05,
        "ENABLE_TRAIN_SWAP": True, "ENABLE_SYM_TTA": True,
        "ENABLE_K5_GATING": False, "ENABLE_SOUP": False,
        "LABEL_SMOOTHING": 0.0, "LOCALIZATION": {"lambda_loc": 0.0},
        "RUN_TEST": True, "PREPARE_ONLY": False,
        "DATASET_PATH": "/kaggle/input/datasets/nhphuoc/data-training",
        "TEACHER_FULL_PATH": "/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl",
    }
    if any(reference.get(k) != v for k, v in expected.items()):
        raise ValueError("Parent no longer matches the fixed Main configuration")
    if reference["DECISION_LOSS"] != {
        "presence_pos_weight": 0.9, "presence_weight": 0.5,
        "active_targets": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "same_margin_weight": 0.0, "same_tau": 1.0,
    }:
        raise ValueError("Unexpected decision loss settings")
    parent_hashes = parent["metadata"]["sudo_experiment"]["shared_source_hashes"]
    OUT.mkdir(parents=True, exist_ok=True)
    destinations, outputs = set(), set()
    for run, family, tag, seed, format_weight, evidence_weight, learning_rate in RUNS:
        nb = copy.deepcopy(parent)
        output_dir = f"/kaggle/working/best_student_w9_r{run}_{tag}_pw09_p05_s{seed}"
        title = (f"V3.9 Wave 9 — Run {run}: {family}, pw=0.90, p_w=0.5, "
                 f"seed={seed} — Kaggle 2×T4")
        display_title = title.replace("NoFormatNoSwap", "Bỏ standalone format CE / NoSwap")
        change_note = {
            "NoFormatNoSwap": "Chỉ bỏ standalone format-token CE (nhóm -1), FORMAT_TOKEN_WEIGHT=0. "
                              "Giữ nguyên prompt, target, teacher-forcing và decoder. "
                              "Evidence CE vẫn chấm cả token cấu trúc bên trong từng dòng evidence. ",
            "NoSwapReference": f"Mốc Main mới: format0.05/EW0.5/LR2e-4, seed{seed}. ",
            "NoSwapEW1": "So với Run38, chỉ tăng evidence weight0.5 → 1.0. ",
        }[family]
        paired_run = {35: 40, 37: 38, 39: 38}.get(run)
        comparison = (f"Đối chứng không Swap cùng seed: Run{paired_run} (đã chuẩn bị, chưa chạy). "
                      if paired_run else
                      "Chưa có đối chứng không Swap cùng seed cho format0.05/p_w0.5. "
                      if run == 36 else
                      "Dùng làm mốc cho Run37/39 cùng seed2026. " if run == 38 else
                      "Dùng làm mốc cho Run35 cùng seed42. ")
        nb["cells"][0]["source"] = (
            f"# {display_title}\n\n" + change_note +
            "Train Swap OFF theo quyết định mới; Sym-TTA vẫn ON. " + comparison +
            "Giữ nhãn semantic 1-token ` First / Second / Same / Missing`, "
            f"K1660/EW{evidence_weight}, LR{learning_rate:g}, LDW3, SELECTION_SEED=42, 3epochs. "
            "Các Main Run20/26/34 đã chạy có Swap ON, chỉ dùng làm lịch sử khi khác chế độ Swap.\n\n"
            "**Phạm vi đánh giá:** code nạp sẵn tên aspect/dấu `=` và chấm logits của bốn token nhãn. "
            "F1/Exact đo chọn nhãn với decoder có ràng buộc; không đo khả năng tự sinh định dạng tự do. "
            "`format_ce` vẫn được tính/ghi log để theo dõi; với hệ số 0, term riêng này không đóng góp gradient. "
            "Tên file NoFormat là tên viết tắt cho ablation standalone format CE, không phải xoá mọi token cấu trúc.\n\n"
            "Import vào Kaggle, bật GPU T4 ×2 và Internet, attach `nhphuoc/data-training` "
            "và `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126` bản raw, rồi Run All. "
            "Settings/input paths/output riêng đã điền sẵn. Train mới từ cùng base model, "
            "không cần checkpoint cũ hoặc helper upload. Best checkpoint chọn bằng Val F1 "
            "với tie-band 0.001 rồi Exact/later epoch; sau đó chạy Test.\n"
        ).splitlines(keepends=True)
        changes = {"SEED": seed, "OUTPUT_DIR": output_dir,
                   "FORMAT_TOKEN_WEIGHT": format_weight, "ENABLE_TRAIN_SWAP": False,
                   "EVIDENCE_LOSS_WEIGHT": evidence_weight,
                   "TRAIN": {**reference["TRAIN"], "learning_rate": learning_rate}}
        settings = source(parent["cells"][2])
        tree = ast.parse(settings)
        assignments = {n.targets[0].id: n for n in tree.body if isinstance(n, ast.Assign)
                       and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)}
        for name in changes:
            if sum(isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name
                   for t in n.targets) for n in tree.body) != 1:
                raise ValueError(f"Ambiguous top-level setting: {name}")
        lines = settings.splitlines(keepends=True)
        for name, value in sorted(changes.items(), key=lambda x: assignments[x[0]].lineno, reverse=True):
            node = assignments[name]
            lines[node.lineno - 1:node.end_lineno] = (
                f"{name} = {pformat(value, sort_dicts=False)}\n".splitlines(keepends=True))
        lines[0] = f"# {title}\n"
        settings = "".join(lines)
        nb["cells"][2]["source"] = settings.splitlines(keepends=True)
        if literal_settings(settings) != {**reference, **changes}:
            raise ValueError("Unexpected setting change outside the ablation")
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code" and idx != 2 and source(cell) != source(parent["cells"][idx]):
                raise ValueError("Runtime differs from Main Run34")
        hashes = captured_sources(nb, run)
        if any(hashes[role] != parent_hashes[role] for role in ROLES if role != "settings"):
            raise ValueError("Runtime source hash differs from the executed baseline")
        nb["metadata"]["sudo_experiment"] = {
            "version": "3.9", "variant": f"v39-w9-r{run}-{tag}-pw09-p05-s{seed}",
            "platform": "kaggle_2xT4", "parent": str(PARENT.relative_to(ROOT)),
            "parent_sha256": hashlib.sha256(PARENT.read_bytes()).hexdigest(),
            "runtime_reference_run": 34, "historical_main_run": BASELINES[seed],
            "paired_reference_run": paired_run, "paired_reference_status": "prepared_not_run" if paired_run else None,
            "train_swap": False,
            "ablation": family, "shared_source_hashes": hashes,
            "format_loss_contract": {
                "objective": "standalone_format_token_cross_entropy",
                "group_id": -1, "weight": format_weight,
                "evidence_ce_includes_line_boilerplate": True,
                "prompt_target_and_teacher_forcing": "unchanged",
                "decoding": "fixed_aspect_prefixes_four_label_scoring",
                "free_generation_format_quality_measured": False,
            },
            "full_training_verified": False,
            "static_checks": "literal_settings_match; code_cells_and_exact_exported_worker_compile; runtime_hashes_match",
        }
        dest = OUT / f"Run{run}_V39_Sem1Tok_{family}_PW09_PWeight05_17B_s{seed}.ipynb"
        if dest in destinations or output_dir in outputs:
            raise ValueError("Notebook or Kaggle output collision")
        destinations.add(dest)
        outputs.add(output_dir)
        dest.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
        print(f"Built {dest.name}: seed={seed}, FTW={format_weight}, EW={evidence_weight}, "
              f"LR={learning_rate:g}, TrainSwap=False, pw=0.9, p_w=0.5")


if __name__ == "__main__":
    build()
