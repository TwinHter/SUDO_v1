"""Prepare Run37 plus two matched NoSwap experiments; no runtime execution.

Run37 retains its Wave9 executable cells/output identity. New runs use the
executed Run40 runtime, changing only explicit settings for the comparison.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path
from pprint import pformat

from build_wave6_2_runs import ROLES, literal_settings, source
from build_wave9_6_ablation_runs import captured_sources

ROOT = Path(__file__).resolve().parents[2]
BEST = ROOT / "experiments/training/best_student"
WAVE9 = BEST / "wave9_6_ablation_runs"
PARENT = WAVE9 / "Run40_V39_Sem1Tok_NoSwapReference_PW09_PWeight05_17B_s42.ipynb"
OUT = BEST / "wave10_6_runs"
# run, family, seed, K, EW, matched Main run
RUNS = [
    (41, "MainNoSwap", 123, 1660, 0.5, None),
    (45, "EW1NoSwap", 42, 1660, 1.0, 40),
]


def replace_settings(code, changes, title):
    assignments = {}
    for node in ast.parse(code).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in changes:
                if target.id in assignments:
                    raise ValueError(f"Repeated setting: {target.id}")
                assignments[target.id] = node
    if set(assignments) != set(changes):
        raise ValueError("Missing settings")
    lines = code.splitlines(keepends=True)
    for name in sorted(changes, key=lambda k: assignments[k].lineno, reverse=True):
        node = assignments[name]
        lines[node.lineno - 1:node.end_lineno] = (
            f"{name} = {pformat(changes[name], sort_dicts=False)}\n".splitlines(keepends=True)
        )
    lines[0] = f"# {title}\n"
    return "".join(lines)


def build():
    parent = json.loads(PARENT.read_text())
    reference = literal_settings(source(parent["cells"][2]))
    expected = {
        "STUDENT_MODEL": "Qwen/Qwen3-1.7B", "LABEL_ENCODING": "1token_semantic",
        "MODEL_REVISION": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "DECISION_LOSS_MODE": "4logit", "ENABLE_TRAIN_SWAP": False,
        "ENABLE_SYM_TTA": True, "ENABLE_SOUP": False, "ENABLE_K5_GATING": False,
        "FORMAT_TOKEN_WEIGHT": 0.05, "LABEL_DECISION_WEIGHT": 3.0,
        "EVIDENCE_PAIRS": 1660, "EVIDENCE_LOSS_WEIGHT": 0.5,
        "SELECTION_SEED": 42, "RUN_TEST": True, "PREPARE_ONLY": False,
        "NUM_GPUS": 2, "QUANT_4BIT": True,
        "DATASET_PATH": "/kaggle/input/datasets/nhphuoc/data-training",
        "TEACHER_FULL_PATH": "/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl",
    }
    if any(reference.get(k) != v for k, v in expected.items()):
        raise ValueError("Parent differs from the finalized Main recipe")
    if reference["DECISION_LOSS"] != {
        "presence_pos_weight": 0.9, "presence_weight": 0.5,
        "active_targets": [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        "same_margin_weight": 0.0, "same_tau": 1.0,
    }:
        raise ValueError("Unexpected presence/active loss settings")
    if reference["TRAIN"]["epochs"] != {"rationale": 3} or reference["TRAIN"]["learning_rate"] != 2e-4:
        raise ValueError("Unexpected training schedule")
    OUT.mkdir(parents=True, exist_ok=True)
    source37 = next(WAVE9.glob("Run37_*.ipynb"))
    run37 = json.loads(source37.read_text())
    old_codes = [source(c) for c in run37["cells"] if c["cell_type"] == "code"]
    run37["cells"][0]["source"] = (
        "# Run37 — NoFormat NoSwap, seed2026 (gom vào Wave10)\n\n"
        "Cùng thí nghiệm Run37 ở Wave9, chưa có kết quả lưu. Chỉ chạy một trong hai bản. "
        "Giữ nguyên toàn bộ executable cells, settings và OUTPUT_DIR Wave9; không tạo run/seed mới. "
        "Đối chứng Main Run38 cùng seed2026 đã hoàn tất. FTW0 chỉ bỏ standalone format CE nhóm -1; "
        "prompt/target, teacher forcing, evidence-line CE và constrained decoding giữ nguyên. "
        "Nhãn ` First / Second / Same / Missing`; pw0.9/p_w0.5, K1660/EW0.5, "
        "TrainSwap OFF/Sym-TTA ON. GPU T4×2 + Internet, attach cả hai datasets như README rồi Run All.\n"
    ).splitlines(keepends=True)
    run37["metadata"]["sudo_experiment"].update({
        "paired_reference_status": "complete", "batch": "wave10",
        "copied_from": str(source37.relative_to(ROOT)),
        "copied_from_sha256": hashlib.sha256(source37.read_bytes()).hexdigest(),
    })
    hashes37 = captured_sources(run37, 37)
    if old_codes != [source(c) for c in run37["cells"] if c["cell_type"] == "code"]:
        raise ValueError("Run37 executable cells changed")
    if hashes37 != run37["metadata"]["sudo_experiment"]["shared_source_hashes"]:
        raise ValueError("Run37 captured sources changed")
    (OUT / source37.name).write_text(json.dumps(run37, ensure_ascii=False, indent=1) + "\n")
    outputs = {literal_settings(source(run37["cells"][2]))["OUTPUT_DIR"]}
    for run, family, seed, quota, ew, paired in RUNS:
        nb = copy.deepcopy(parent)
        tag = {"MainNoSwap": "main_noswap", "EW1NoSwap": "ew1_noswap"}[family]
        output = f"/kaggle/working/best_student_w10_r{run}_{tag}_pw09_p05_s{seed}"
        if output in outputs:
            raise ValueError("Duplicate output directory")
        outputs.add(output)
        title = f"V3.9 Wave10 — Run{run} {family}, seed{seed}, pw0.9/p_w0.5 — Kaggle T4×2"
        changes = {"SEED": seed, "OUTPUT_DIR": output,
                   "EVIDENCE_PAIRS": quota, "EVIDENCE_LOSS_WEIGHT": ew}
        code = replace_settings(source(parent["cells"][2]), changes, title)
        if literal_settings(code) != {**reference, **changes}:
            raise ValueError("Unexpected setting drift")
        nb["cells"][2]["source"] = code.splitlines(keepends=True)
        reason = {
            "MainNoSwap": "Bổ sung Main seed123, ghép Run40/38 thành ba seed; đối chứng NoFormat Run36.",
            "EW1NoSwap": "Chỉ tăng EW0.5 → 1.0 so với Main Run40 cùng seed42; lặp nhánh EW1 ở seed thứ hai sau Run39 seed2026. Không thay recipe Main EW0.5.",
        }[family]
        nb["cells"][0]["source"] = (
            f"# {title}\n\n{reason}\n\n"
            f"TrainSwap OFF, Sym-TTA ON, semantic 1-token ` First / Second / Same / Missing`, "
            f"K{quota}/EW{ew}, LDW3/FTW0.05, selection seed42, LR2e-4, 3epochs. "
            "Không đổi prompt/template, hard-active/presence loss, evaluator hoặc runtime so với Run40. "
            "Val/Test chỉ nhận reviews; inference chấm4 nhãn với aspect prefixes nạp sẵn. "
            "Best checkpoint chọn bằng Val F1, tie-band0.001 rồi Exact/later epoch; sau đó Test.\n\n"
            "Import Kaggle, bật GPU T4×2 + Internet; attach `nhphuoc/data-training` và "
            "`nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126`, rồi Run All. "
            "Train mới từ pinned base model, không cần checkpoint/helper upload. Settings và OUTPUT_DIR riêng đã điền sẵn.\n"
        ).splitlines(keepends=True)
        for i, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code" and i != 2 and source(cell) != source(parent["cells"][i]):
                raise ValueError("Runtime differs from executed Run40")
        hashes = captured_sources(nb, run)
        if any(hashes[r] != parent["metadata"]["sudo_experiment"]["shared_source_hashes"][r] for r in ROLES if r != "settings"):
            raise ValueError("Runtime source hash drift")
        nb["metadata"]["sudo_experiment"] = {
            "version": "3.9", "variant": f"v39-w10-r{run}-{tag}-pw09-p05-s{seed}",
            "platform": "kaggle_2xT4", "parent": str(PARENT.relative_to(ROOT)),
            "parent_sha256": hashlib.sha256(PARENT.read_bytes()).hexdigest(),
            "runtime_reference_run": 40, "paired_reference_run": paired,
            "paired_reference_status": "prepared_not_run" if paired == 41 else "complete" if paired else None,
            "train_swap": False, "ablation": family, "batch": "wave10",
            "shared_source_hashes": hashes,
            "format_loss_contract": copy.deepcopy(parent["metadata"]["sudo_experiment"]["format_loss_contract"]),
            "full_training_verified": False,
            "static_checks": "literal_settings; code_cells_and_exported_worker_compile; source_hashes",
        }
        path = OUT / f"Run{run}_V39_Sem1Tok_{family}_PW09_PWeight05_17B_s{seed}.ipynb"
        path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
        print(path.name)
    if len(list(OUT.glob("*.ipynb"))) != 3:
        raise ValueError("Expected exactly three active notebooks")
    print("Prepared three active notebooks; static compilation only, no tests/model/training.")


if __name__ == "__main__":
    build()
