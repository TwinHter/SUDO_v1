"""Build two NoFormat/NoSwap LDW3.5 runs paired with executed Run35/36.

Static notebook/worker compilation only; no training or tests.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from build_wave6_2_runs import ROLES, literal_settings, source
from build_wave9_6_ablation_runs import captured_sources
from build_wave10_6_runs import replace_settings

ROOT = Path(__file__).resolve().parents[2]
BEST = ROOT / "experiments/training/best_student"
OUT = BEST / "wave11_2_ldw35_runs"
RUNS = [(46, 35, 42), (47, 36, 123)]


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    outputs = set()
    for run, paired, seed in RUNS:
        parent_path = next((BEST / "wave9_6_ablation_runs").glob(f"Run{paired}_*.ipynb"))
        parent = json.loads(parent_path.read_text())
        reference = literal_settings(source(parent["cells"][2]))
        expected = {
            "SEED": seed, "LABEL_DECISION_WEIGHT": 3.0,
            "FORMAT_TOKEN_WEIGHT": 0.0, "EVIDENCE_LOSS_WEIGHT": 0.5,
            "EVIDENCE_PAIRS": 1660, "SELECTION_SEED": 42,
            "ENABLE_TRAIN_SWAP": False, "ENABLE_SYM_TTA": True,
            "LABEL_ENCODING": "1token_semantic", "DECISION_LOSS_MODE": "4logit",
            "RUN_TEST": True, "PREPARE_ONLY": False, "NUM_GPUS": 2,
        }
        if any(reference.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Unexpected parent recipe: Run{paired}")
        nb = copy.deepcopy(parent)
        output = f"/kaggle/working/best_student_w11_r{run}_ldw35_nofmt_noswap_pw09_p05_s{seed}"
        if output in outputs:
            raise ValueError("Duplicate output directory")
        outputs.add(output)
        title = f"Run{run} — LDW3.5 / EW0.5 / NoFormat / NoSwap, seed{seed} — Kaggle T4×2"
        changes = {"LABEL_DECISION_WEIGHT": 3.5, "OUTPUT_DIR": output}
        settings = replace_settings(source(parent["cells"][2]), changes, title)
        if literal_settings(settings) != {**reference, **changes}:
            raise ValueError("Unexpected setting change outside LDW/output")
        nb["cells"][2]["source"] = settings.splitlines(keepends=True)
        nb["cells"][0]["source"] = (
            f"# {title}\n\n"
            f"So trực tiếp với Run{paired} cùng seed{seed}: chỉ tăng trọng số loss nhãn "
            "LABEL_DECISION_WEIGHT 3.0 → 3.5. EW giữ0.5, standalone format weight0. "
            "Loss = 3.5 × decision_loss + 0.5 × weighted_aspect_evidence_ce. "
            "Tỷ lệ hệ số decision:evidence là7:1; không đồng nghĩa tỷ lệ gradient hoặc token.\n\n"
            "Giữ TrainSwap OFF, Lockstep Sym-TTA ON, semantic 1-token "
            "` First / Second / Same / Missing`, pw0.9/p_w0.5, K1660/selection seed42, "
            "LR2e-4/3epochs. No K5/Soup/ordinal soft/SAME margin/localization/label smoothing. "
            "Bỏ format ở đây chỉ bỏ standalone CE nhóm -1; prompt/target/teacher forcing, "
            "evidence-line CE và constrained4-label decoding giữ nguyên. Format CE vẫn có thể được log.\n\n"
            "Import Kaggle, bật GPU T4×2 + Internet, attach `nhphuoc/data-training` và "
            "`nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126` bản raw, rồi Run All. "
            "Settings và OUTPUT_DIR riêng đã điền sẵn; train mới từ pinned Qwen3-1.7B, "
            "không cần checkpoint/helper upload. Best chọn bằng Val Macro-Class F1, tie-band0.001 "
            "rồi Exact/later epoch; sau đó Test. Val/Test chỉ nhận reviews.\n"
        ).splitlines(keepends=True)
        for i, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code" and i != 2 and source(cell) != source(parent["cells"][i]):
                raise ValueError("Shared runtime changed")
        hashes = captured_sources(nb, run)
        if any(hashes[r] != parent["metadata"]["sudo_experiment"]["shared_source_hashes"][r]
               for r in ROLES if r != "settings"):
            raise ValueError("Captured runtime hash drift")
        nb["metadata"]["sudo_experiment"] = {
            "version": "3.9", "variant": f"v39-w11-r{run}-ldw35-nofmt-noswap-pw09-p05-s{seed}",
            "platform": "kaggle_2xT4", "batch": "wave11",
            "parent": str(parent_path.relative_to(ROOT)),
            "parent_sha256": hashlib.sha256(parent_path.read_bytes()).hexdigest(),
            "runtime_reference_run": paired, "paired_reference_run": paired,
            "paired_reference_status": "complete", "train_swap": False,
            "ablation": "LDW3.5_NoFormatNoSwap", "label_decision_weight": 3.5,
            "shared_source_hashes": hashes,
            "format_loss_contract": copy.deepcopy(parent["metadata"]["sudo_experiment"]["format_loss_contract"]),
            "full_training_verified": False,
            "static_checks": "literal_settings; code_cells_and_exported_worker_compile; source_hashes",
        }
        path = OUT / f"Run{run}_V39_Sem1Tok_LDW35_NoFormatNoSwap_PW09_PWeight05_17B_s{seed}.ipynb"
        path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
        print(path.name)
    if len(list(OUT.glob("*.ipynb"))) != 2:
        raise ValueError("Expected exactly two notebooks")
    print("Prepared two notebooks; no tests/model/training executed.")


if __name__ == "__main__":
    build()
