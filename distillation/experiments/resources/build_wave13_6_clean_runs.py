"""Generate Wave 13: 6 clean minimal-recipe Kaggle 2xT4 notebooks.

Finalized minimal recipe (no L_format, no pw tuning, no Train Swap):
- Qwen/Qwen3-1.7B pinned rev 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
- Semantic 1-token labels: ' First' / ' Second' / ' Same' / ' Missing'
- Two-stage 4-logit decision loss: unweighted Presence BCE (pw=1.0, p_w=0.5) + Hard 3-class CE
- FORMAT_TOKEN_WEIGHT = 0.0 (no standalone format CE)
- ENABLE_TRAIN_SWAP = False, ENABLE_SYM_TTA = True
- Runs 50/51/52: Main (K=1660, EW=0.5), seeds 42 / 123 / 2026
- Runs 53/54/55: Gold-Only ablation (K=0, EW=0.0), seeds 42 / 123 / 2026

Static build & verification only; no unit tests, model loading, or training.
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
PARENT = BEST / "wave9_6_ablation_runs/Run35_V39_Sem1Tok_NoFormatNoSwap_PW09_PWeight05_17B_s42.ipynb"
OUT = BEST / "wave13_6_clean_runs"

CLEAN_DECISION_LOSS = {
    "presence_pos_weight": 1.0,
    "presence_weight": 0.5,
    "active_targets": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    "same_margin_weight": 0.0,
    "same_tau": 1.0,
}
UNIFORM_ASPECT_AUX_WEIGHTS = {
    "appearance": 1.0,
    "aroma": 1.0,
    "palate": 1.0,
    "taste": 1.0,
}

# (run_id, family, tag, seed, evidence_pairs, evidence_weight)
RUNS = [
    (50, "MainClean", "main_clean", 42, 1660, 0.5),
    (51, "MainClean", "main_clean", 123, 1660, 0.5),
    (52, "MainClean", "main_clean", 2026, 1660, 0.5),
    (53, "GoldOnlyClean", "goldonly_clean", 42, 0, 0.0),
    (54, "GoldOnlyClean", "goldonly_clean", 123, 0, 0.0),
    (55, "GoldOnlyClean", "goldonly_clean", 2026, 0, 0.0),
]


def build() -> None:
    parent = json.loads(PARENT.read_text(encoding="utf-8"))
    reference = literal_settings(source(parent["cells"][2]))
    expected_parent = {
        "STUDENT_MODEL": "Qwen/Qwen3-1.7B",
        "MODEL_REVISION": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "LABEL_ENCODING": "1token_semantic",
        "DECISION_LOSS_MODE": "4logit",
        "ENABLE_TRAIN_SWAP": False,
        "ENABLE_SYM_TTA": True,
        "ENABLE_SOUP": False,
        "ENABLE_K5_GATING": False,
        "FORMAT_TOKEN_WEIGHT": 0.0,
        "LABEL_DECISION_WEIGHT": 3.0,
        "SELECTION_SEED": 42,
        "RUN_TEST": True,
        "PREPARE_ONLY": False,
        "NUM_GPUS": 2,
        "QUANT_4BIT": True,
        "DATASET_PATH": "/kaggle/input/datasets/nhphuoc/data-training",
        "TEACHER_FULL_PATH": (
            "/kaggle/input/datasets/nguyentwinhter/"
            "sudo-teacher-gpt-evidence-semantic-061126/"
            "teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl"
        ),
    }
    for k, v in expected_parent.items():
        if reference.get(k) != v:
            raise ValueError(f"Parent mismatch for {k}: expected {v!r}, got {reference.get(k)!r}")
    if reference["TRAIN"]["epochs"] != {"rationale": 3} or reference["TRAIN"]["learning_rate"] != 2e-4:
        raise ValueError("Unexpected parent training schedule")

    OUT.mkdir(parents=True, exist_ok=True)
    parent_sha = hashlib.sha256(PARENT.read_bytes()).hexdigest()
    outputs: set[str] = set()

    for run_id, family, tag, seed, quota, ew in RUNS:
        nb = copy.deepcopy(parent)
        output_dir = f"/kaggle/working/best_student_w13_r{run_id}_{tag}_nofmt_noswap_pw10_p05_s{seed}"
        if output_dir in outputs:
            raise ValueError(f"Duplicate OUTPUT_DIR: {output_dir}")
        outputs.add(output_dir)

        title = f"Run{run_id} — {family} (NoFormat, NoSwap, p_w=0.5, unweighted Presence), 1.7B, seed{seed} — Kaggle T4×2"
        changes = {
            "SEED": seed,
            "OUTPUT_DIR": output_dir,
            "EVIDENCE_PAIRS": quota,
            "EVIDENCE_LOSS_WEIGHT": ew,
            "ASPECT_AUX_WEIGHTS": copy.deepcopy(UNIFORM_ASPECT_AUX_WEIGHTS),
            "FORMAT_TOKEN_WEIGHT": 0.0,
            "DECISION_LOSS": copy.deepcopy(CLEAN_DECISION_LOSS),
        }
        new_settings = replace_settings(source(parent["cells"][2]), changes, title)
        parsed = literal_settings(new_settings)
        if parsed != {**reference, **changes}:
            raise ValueError(f"Unexpected settings drift on Run{run_id}")
        nb["cells"][2]["source"] = new_settings.splitlines(keepends=True)

        role_desc = (
            f"Main clean recipe (K={quota}, EW={ew}, FTW=0.0, unweighted Presence BCE p_w=0.5, TrainSwap OFF, Lockstep Sym-TTA ON), seed {seed}."
            if quota > 0
            else f"Gold-Only matched ablation (K=0, EW=0.0, FTW=0.0, unweighted Presence BCE p_w=0.5, TrainSwap OFF, Lockstep Sym-TTA ON), seed {seed}."
        )
        nb["cells"][0]["source"] = (
            f"# {title}\n\n{role_desc}\n\n"
            "Qwen/Qwen3-1.7B pinned rev `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, LoRA r=16/alpha=32/dropout=0.05, "
            "3 epochs, LR=2e-4, effective batch 8 (T4×2 DDP). Semantic 1-token labels ` First / Second / Same / Missing`; "
            "two-stage 4-logit decision loss (0.5 * unweighted Presence BCE + Hard 3-class Active CE); "
            "uniform aspect evidence weights (`1.0` for all 4 aspects); "
            "no standalone format CE (`FORMAT_TOKEN_WEIGHT=0.0`), no Train Swap, Lockstep Sym-TTA ON; "
            "no K5 gating, no LoRA soup, no ordinal soft targets, no SAME margin, no localization, no label smoothing.\n\n"
            "Import Kaggle, bật **GPU T4×2 + Internet**, attach `nhphuoc/data-training` và "
            "`nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126` raw, rồi **Run All**. "
            "Settings và OUTPUT_DIR riêng đã điền sẵn.\n"
        ).splitlines(keepends=True)

        # Verify all other code cells are bit-for-bit identical to executed Run35
        for i, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code" and i != 2 and source(cell) != source(parent["cells"][i]):
                raise ValueError(f"Runtime cell {i} drifted from parent Run35")
            if cell["cell_type"] == "code":
                cell["outputs"] = []
                cell["execution_count"] = None

        hashes = captured_sources(nb, f"Run{run_id}")
        if any(
            hashes[r] != parent["metadata"]["sudo_experiment"]["shared_source_hashes"][r]
            for r in ROLES
            if r != "settings"
        ):
            raise ValueError(f"Runtime source hash mismatch on Run{run_id}")

        nb["metadata"]["sudo_experiment"] = {
            "version": "3.9",
            "report_family": "Proposed method (V3.9 Clean)",
            "variant": f"v39-w13-r{run_id}-{tag}-nofmt-noswap-pw10-p05-s{seed}",
            "batch": "wave13",
            "platform": "kaggle_2xT4",
            "parent": str(PARENT.relative_to(ROOT)),
            "parent_sha256": parent_sha,
            "runtime_reference_run": 35,
            "train_swap": False,
            "ablation": family,
            "shared_source_hashes": hashes,
            "format_loss_contract": copy.deepcopy(parent["metadata"]["sudo_experiment"]["format_loss_contract"]),
            "full_training_verified": False,
            "static_checks": "literal_settings; code_cells_and_exported_worker_compile; source_hashes",
        }

        fname = f"Run{run_id}_V39_Sem1Tok_{family}_NoFormatNoSwap_PW10_PWeight05_17B_s{seed}.ipynb"
        out_path = OUT / fname
        out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"Wrote {out_path.name} -> {output_dir}")

    if len(list(OUT.glob("*.ipynb"))) != 6:
        raise ValueError("Expected exactly 6 notebooks in wave13_6_clean_runs")
    print("Prepared 6 Wave 13 clean notebooks; static compilation and hash checks passed.")


if __name__ == "__main__":
    build()
