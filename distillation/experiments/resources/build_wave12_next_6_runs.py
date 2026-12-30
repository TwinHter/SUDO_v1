"""Bundle five 1.7B runs to complete three-seed groups, then one 0.6B run.

Existing run identities/settings are preserved. No tests or model execution.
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
OUT = BEST / "wave12_next_6_runs"
COPIES = [(37, "wave10_6_runs"), (41, "wave10_6_runs"),
          (46, "wave11_2_ldw35_runs"), (47, "wave11_2_ldw35_runs")]
REV06 = "c1899de289a04d12100db370d81485cdf75e47ca"


def write_notebook(nb, path):
    nb["metadata"]["sudo_experiment"]["report_family"] = "Proposed method (V3.9)"
    hashes = captured_sources(nb, path.stem)
    if hashes != nb["metadata"]["sudo_experiment"]["shared_source_hashes"]:
        raise ValueError("Captured source hashes do not match metadata")
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    for run, folder in COPIES:
        p = next((BEST / folder).glob(f"Run{run}_*.ipynb"))
        nb = json.loads(p.read_text())
        nb["metadata"]["sudo_experiment"]["execution_batch"] = "wave12"
        nb["metadata"]["sudo_experiment"]["batch_copy_source"] = str(p.relative_to(ROOT))
        write_notebook(nb, OUT / p.name)
    for run, parent_run, folder, seed, model06 in [
        (48, 46, "wave11_2_ldw35_runs", 2026, False),
        (49, 41, "wave10_6_runs", 42, True),
    ]:
        p = next((BEST / folder).glob(f"Run{parent_run}_*.ipynb"))
        parent = json.loads(p.read_text())
        reference = literal_settings(source(parent["cells"][2]))
        nb = copy.deepcopy(parent)
        changes = {"SEED": seed}
        if model06:
            family = "MainNoSwap"
            size = "06B"
            output = "/kaggle/working/best_student_w12_r49_main_noswap_pw09_p05_06b_s42"
            changes.update(STUDENT_MODEL="Qwen/Qwen3-0.6B", MODEL_REVISION=REV06)
            description = (
                "CHẠY SAU Run37/41/46/47/48 hoàn tất và đã tổng hợp đủ ba seed cho Main, "
                "NoFormat và LDW3.5 1.7B. Đây là slot scaling đầu tiên, chưa phải nhóm0.6B ba seed. "
                "So với Main Run40 seed42: chỉ đổi model/revision từ1.7B sang0.6B; "
                "giữ3epochs/LR2e-4/LDW3/FTW0.05/EW0.5. Không tự thay recipe từ Test hoặc "
                "từ kết quả LDW3.5 sắp chạy. Model nhỏ chưa được chạy với recipe này. "
            )
            paired, paired_status = 40, "complete"
        else:
            family = "LDW35_NoFormatNoSwap"
            size = "17B"
            output = "/kaggle/working/best_student_w12_r48_ldw35_nofmt_noswap_pw09_p05_s2026"
            description = (
                "Seed thứ ba cho LDW3.5/FTW0/EW0.5, ghép Run46/47 s42/123. "
                "Đối chứng Run37 cùng seed2026, chỉ khác LDW3.0→3.5. "
                "Run37 cần hoàn tất để có đối chứng, không đổi settings theo kết quả Test. "
            )
            paired, paired_status = 37, "prepared_not_run"
        changes["OUTPUT_DIR"] = output
        title = f"Run{run} — {family}, {size}, seed{seed}, pw0.9/p_w0.5 — Kaggle T4×2"
        settings = replace_settings(source(parent["cells"][2]), changes, title)
        if literal_settings(settings) != {**reference, **changes}:
            raise ValueError("Unexpected settings drift")
        nb["cells"][2]["source"] = settings.splitlines(keepends=True)
        nb["cells"][0]["source"] = (
            f"# {title}\n\n{description}\n\n"
            "TrainSwap OFF / Lockstep Sym-TTA ON; semantic 1-token "
            "` First / Second / Same / Missing`, hard-active + presence decision loss, "
            "pw0.9/p_w0.5, K1660, selection seed42. No K5/Soup/ordinal soft/SAME margin/"
            "localization/label smoothing. Prompt/target, evidence CE, constrained4-label decoder "
            "và runtime giữ nguyên. NoFormat chỉ bỏ standalone format CE nhóm -1.\n\n"
            "Bật GPU T4×2 + Internet; attach `nhphuoc/data-training` và "
            "`nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126` raw rồi Run All. "
            "Train mới từ pinned base model, không cần checkpoint/helper upload. "
            "Settings/output riêng đã điền sẵn. Best chọn bằng Val F1, tie-band0.001 rồi "
            "Exact/later epoch; Test sau selection, input chỉ reviews. "
            "Notebook kiểm token contract/lengths trước training, không truncate.\n"
        ).splitlines(keepends=True)
        for i, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code" and i != 2 and source(cell) != source(parent["cells"][i]):
                raise ValueError("Runtime changed")
        hashes = captured_sources(nb, run)
        if any(hashes[r] != parent["metadata"]["sudo_experiment"]["shared_source_hashes"][r]
               for r in ROLES if r != "settings"):
            raise ValueError("Runtime hashes changed")
        nb["metadata"]["sudo_experiment"] = {
            "version": "3.9", "variant": f"v39-w12-r{run}-{family}-{size}-s{seed}",
            "batch": "wave12", "platform": "kaggle_2xT4",
            "parent": str(p.relative_to(ROOT)), "parent_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "runtime_reference_run": 40 if model06 else 35,
            "paired_reference_run": paired, "paired_reference_status": paired_status,
            "train_swap": False, "ablation": family,
            "shared_source_hashes": hashes,
            "format_loss_contract": copy.deepcopy(parent["metadata"]["sudo_experiment"]["format_loss_contract"]),
            "run_after_completed": [37, 41, 46, 47, 48] if model06 else [],
            "full_training_verified": False,
            "static_checks": "literal_settings; code_cells_and_exported_worker_compile; source_hashes",
        }
        name = f"Run{run}_V39_Sem1Tok_{family}_PW09_PWeight05_{size}_s{seed}.ipynb"
        write_notebook(nb, OUT / name)
    outputs = []
    for p in sorted(OUT.glob("*.ipynb")):
        nb = json.loads(p.read_text())
        outputs.append(literal_settings(source(nb["cells"][2]))["OUTPUT_DIR"])
        print(p.name)
    if len(outputs) != 6 or len(set(outputs)) != 6:
        raise ValueError("Expected six distinct experiments/output directories")
    print("Prepared six notebooks; static compilation only, no tests/model/training.")


if __name__ == "__main__":
    build()
