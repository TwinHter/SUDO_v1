"""Generate Wave 17: 6 Qwen3-0.6B Kaggle 2xT4 notebooks for Paper 2 finalized method (Loc-Only) + missing ablations.

Matched 1-to-1 with existing 3-seed Qwen3-0.6B Gold-Only Clean (r59/r60/r61, 3 epochs, pw=0.9, p_w=0.5):
- Base model: Qwen/Qwen3-0.6B pinned rev c1899de289a04d12100db370d81485cdf75e47ca
- Semantic 1-token labels: ' First' / ' Second' / ' Same' / ' Missing'
- LABEL_DECISION_WEIGHT = 3.0, FORMAT_TOKEN_WEIGHT = 0.0, EVIDENCE_LOSS_WEIGHT = 0.0
- ENABLE_TRAIN_SWAP = False, ENABLE_SYM_TTA = True, ENABLE_K5_GATING = False, ENABLE_SOUP = False
- Aux weights: ASPECT_AUX_WEIGHTS removed (EVIDENCE_LOSS_MODE="content_token_mean");
  LOCALIZATION["aspect_weights"] = None (unweighted valid-group mean, natural data-proportional).
- Runs 74/75/76: Full Model (0.6B Loc08, lambda_loc=0.8, K=1,660, 4logit), seeds 42 / 123 / 2026
  (also yields 3-seed w/o Symmetric Inference via original_only_metrics)
- Runs 77/78/79: w/o Two-Stage 4-Logit Loss (0.6B Loc08 + Vocab CE: DECISION_LOSS_MODE="vocab_ce"), seeds 42 / 123 / 2026
  (paired with existing 3-seed 0.6B w/o Span Localization r59/r60/r61 -> complete 3-seed Full + 3 core ablations)

Static build & verification only; no unit tests, model loading, or training.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from build_best_student import definitions
from build_wave6_2_runs import ROLES, literal_settings, source
from build_wave9_6_ablation_runs import captured_sources
from build_wave10_6_runs import replace_settings
from build_wave14_6_06b_bplus_runs import insert_after_setting, remove_setting

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BEST = ROOT / "experiments/training/best_student"
PARENT = BEST / "wave9_6_ablation_runs/Run35_V39_Sem1Tok_NoFormatNoSwap_PW09_PWeight05_17B_s42.ipynb"
OUT = BEST / "wave17_6_06b_loc_runs"

REV06 = "c1899de289a04d12100db370d81485cdf75e47ca"
DECISION_LOSS_PW09 = {
    "presence_pos_weight": 0.9,
    "presence_weight": 0.5,
    "active_targets": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    "same_margin_weight": 0.0,
    "same_tau": 1.0,
}

# (run_id, family, tag, seed, lambda_loc, evidence_pairs, decision_loss_mode, desc)
RUNS = [
    (74, "Loc08", "loc08", 42, 0.8, 1660, "4logit", "Full Model (Loc08, Two-Stage 4-Logit)"),
    (75, "Loc08", "loc08", 123, 0.8, 1660, "4logit", "Full Model (Loc08, Two-Stage 4-Logit)"),
    (76, "Loc08", "loc08", 2026, 0.8, 1660, "4logit", "Full Model (Loc08, Two-Stage 4-Logit)"),
    (77, "Loc08VocabCE", "loc08_vocabce", 42, 0.8, 1660, "vocab_ce", "w/o Two-Stage 4-Logit Loss (Vocab CE)"),
    (78, "Loc08VocabCE", "loc08_vocabce", 123, 0.8, 1660, "vocab_ce", "w/o Two-Stage 4-Logit Loss (Vocab CE)"),
    (79, "Loc08VocabCE", "loc08_vocabce", 2026, 0.8, 1660, "vocab_ce", "w/o Two-Stage 4-Logit Loss (Vocab CE)"),
]


def build_clean_runtime_cell() -> str:
    return (
        definitions(HERE / "rationale_localization.py", ["pair_windows", "compute_error_audit"])
        + "\n"
        + (HERE / "student_label_first_clean.py").read_text(encoding="utf-8")
        + "\nremember_worker_cell('clean_runtime')\n"
    )


def loc_config(lam: float) -> dict:
    if lam <= 0.0:
        return {"lambda_loc": 0.0}
    return {
        "lambda_loc": lam,
        "dim": 128,
        "head_lr": 5e-4,
        "rho": 0.1,
        "mass_weight": 0.25,
        "calibrate_prior": True,
        "drop_trailing_text": True,
        "aspect_weights": None,
    }


def guard_empty_teacher_lookup(settings_code: str) -> str:
    old = "    if not _Path(TEACHER_FULL_PATH).is_file():"
    new = "    if TEACHER_FULL_PATH and not _Path(TEACHER_FULL_PATH).is_file():"
    if old not in settings_code:
        raise ValueError("Expected teacher path guard line not found in Cell 2")
    return settings_code.replace(old, new, 1)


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

    runtime_cell_source = build_clean_runtime_cell()
    compile(runtime_cell_source, "wave17:clean_runtime", "exec")

    OUT.mkdir(parents=True, exist_ok=True)
    for old_nb in OUT.glob("Run*.ipynb"):
        old_nb.unlink()
    parent_sha = hashlib.sha256(PARENT.read_bytes()).hexdigest()
    outputs: set[str] = set()
    rows_readme = []

    for run_id, family, tag, seed, lam, quota, loss_mode, desc in RUNS:
        nb = copy.deepcopy(parent)
        output_dir = f"/kaggle/working/best_student_w17_r{run_id}_{tag}_nofmt_noswap_pw09_p05_06b_s{seed}"
        if output_dir in outputs:
            raise ValueError(f"Duplicate OUTPUT_DIR: {output_dir}")
        outputs.add(output_dir)

        title = f"Run{run_id} — V3.9 {family} ({desc}, NoFormat, NoSwap, pw0.9/p_w0.5), 0.6B, seed{seed} — Kaggle T4×2"
        loc_cfg = loc_config(lam)
        changes = {
            "STUDENT_MODEL": "Qwen/Qwen3-0.6B",
            "MODEL_REVISION": REV06,
            "SEED": seed,
            "OUTPUT_DIR": output_dir,
            "EVIDENCE_PAIRS": quota,
            "EVIDENCE_LOSS_WEIGHT": 0.0,
            "FORMAT_TOKEN_WEIGHT": 0.0,
            "DECISION_LOSS_MODE": loss_mode,
            "DECISION_LOSS": copy.deepcopy(DECISION_LOSS_PW09),
            "LOCALIZATION": loc_cfg,
        }
        if quota == 0:
            changes["TEACHER_FULL_PATH"] = ""

        new_settings = replace_settings(source(parent["cells"][2]), changes, title)
        new_settings = remove_setting(new_settings, "ASPECT_AUX_WEIGHTS")
        new_settings = insert_after_setting(
            new_settings,
            "EVIDENCE_LOSS_WEIGHT",
            "EVIDENCE_LOSS_MODE",
            "content_token_mean",
            "No hardcoded per-aspect aux weights; EW=0.0 in Loc-Only/Gold-Only.",
        )
        new_settings = guard_empty_teacher_lookup(new_settings)

        parsed = literal_settings(new_settings)
        expected_parsed = {k: v for k, v in reference.items() if k != "ASPECT_AUX_WEIGHTS"}
        expected_parsed.update(changes)
        expected_parsed["EVIDENCE_LOSS_MODE"] = "content_token_mean"
        if parsed != expected_parsed:
            raise ValueError(f"Unexpected settings drift on Run{run_id}: {set(parsed) ^ set(expected_parsed)}")
        nb["cells"][2]["source"] = new_settings.splitlines(keepends=True)
        nb["cells"][16]["source"] = runtime_cell_source.splitlines(keepends=True)

        attach_note = (
            "attach **`nhphuoc/data-training`** (không cần attach Teacher dataset), rồi **Run All**."
            if quota == 0
            else "attach `nhphuoc/data-training` và `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126` raw, rồi **Run All**."
        )
        nb["cells"][0]["source"] = (
            f"# {title}\n\n"
            f"Paper 2 Qwen3-0.6B evaluation — {desc} "
            f"(`lambda_loc={lam}`, `K={quota:,}`, `EW=0.0`, `DECISION_LOSS_MODE='{loss_mode}'`, "
            f"`aspect_weights=None`, seed {seed}).\n\n"
            f"Qwen/Qwen3-0.6B pinned rev `{REV06}`, LoRA r=16/alpha=32/dropout=0.05, "
            "3 epochs, LR=2e-4 (LoRA) / 5e-4 (loc head), effective batch 8 (T4×2 DDP). "
            "Semantic 1-token labels ` First / Second / Same / Missing`; "
            "no trailing `<EVIDENCE>` text generation (`EVIDENCE_LOSS_WEIGHT=0.0`), no standalone format CE "
            "(`FORMAT_TOKEN_WEIGHT=0.0`), Train Swap OFF, Lockstep Sym-TTA ON, No K5/Soup/SAME margin/LS.\n\n"
            f"Import Kaggle, bật **GPU T4×2 + Internet**, {attach_note}\n"
        ).splitlines(keepends=True)

        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code" and idx not in (2, 16) and source(cell) != source(parent["cells"][idx]):
                raise ValueError(f"Unexpected cell {idx} drift from parent Run35")
            if cell["cell_type"] == "code":
                cell["execution_count"] = None
                cell["outputs"] = []
                compile(source(cell), f"Run{run_id}:cell{idx}", "exec")

        hashes = captured_sources(nb, f"Run{run_id}")
        parent_hashes = parent["metadata"]["sudo_experiment"]["shared_source_hashes"]
        for r in ROLES:
            if r not in ("settings", "clean_runtime") and hashes[r] != parent_hashes[r]:
                raise ValueError(f"Unexpected runtime hash mismatch for role {r} on Run{run_id}")
        if hashes["clean_runtime"] == parent_hashes["clean_runtime"]:
            raise ValueError(f"Expected updated clean_runtime hash on Run{run_id}")
        if "class CleanAspectSpanHead" not in runtime_cell_source:
            raise ValueError(f"Run{run_id} missing CleanAspectSpanHead in clean_runtime")
        if "def clean_localization_loss" not in runtime_cell_source:
            raise ValueError(f"Run{run_id} missing clean_localization_loss in clean_runtime")
        if "ASPECT_AUX_WEIGHTS" in new_settings:
            raise ValueError(f"Run{run_id} should not retain ASPECT_AUX_WEIGHTS")

        nb["metadata"]["sudo_experiment"] = {
            "version": "3.9",
            "report_family": f"Qwen3-0.6B Paper 2 ({family})",
            "variant": f"v39-w17-r{run_id}-{tag}-nofmt-noswap-pw09-p05-06b-s{seed}",
            "batch": "wave17",
            "platform": "kaggle_2xT4",
            "parent": str(PARENT.relative_to(ROOT)),
            "parent_sha256": parent_sha,
            "runtime_reference_run": 35,
            "model": "Qwen/Qwen3-0.6B",
            "model_revision": REV06,
            "train_swap": False,
            "localization": loc_cfg,
            "decision_loss_mode": loss_mode,
            "evidence_pairs": quota,
            "ablation": family,
            "shared_source_hashes": hashes,
            "output_dir": output_dir,
        }

        out_path = OUT / f"Run{run_id}_V39_Sem1Tok_{family}_NoFormatNoSwap_PW09_PWeight05_06B_s{seed}.ipynb"
        out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        rows_readme.append((run_id, out_path.name, desc, seed, lam, quota, loss_mode, output_dir))
        print(f"Wrote {out_path.name} -> {output_dir} (K={quota}, lambda_loc={lam}, loss={loss_mode})")

    readme_lines = [
        "# Wave 17 — 6 Runs Qwen3-0.6B: Paper 2 Finalized Method (`Loc08`) + Missing Ablations (Run 74–79)\n\n",
        f"Bộ 6 notebook `Qwen/Qwen3-0.6B` (`rev {REV06}`, 3 epochs, LR `2e-4` LoRA / `5e-4` loc head, effective batch 8 trên 2×T4, `pw=0.9, p_w=0.5, FTW=0.0, EW=0.0, NoSwap, Sym-TTA ON`) khớp 1–1 với 3 run `0.6B Gold-Only Clean` đã có (`Run 59–61`):\n",
        "- **Aux weights:** Không còn hardcode `ASPECT_AUX_WEIGHTS`; `LOCALIZATION['aspect_weights'] = None` (trung bình đều theo nhóm `(review, aspect)` hợp lệ, tự động theo tỷ lệ dữ liệu).\n\n",
        "| # | Notebook | Vai trò | Seed | `lambda_loc` | `K` | `DECISION_LOSS_MODE` | `OUTPUT_DIR` |\n",
        "|---:|---|---|---:|---:|---:|---|---|\n",
    ]
    for run_id, name, desc, seed, lam, quota, loss_mode, output_dir in rows_readme:
        readme_lines.append(
            f"| {run_id} | `{name}` | {desc} | {seed} | `{lam}` | `{quota}` | `{loss_mode}` | `{output_dir}` |\n"
        )
    readme_lines.extend([
        "\n## Cách chạy trên Kaggle\n",
        "1. Import từng `.ipynb`, bật **GPU T4×2 + Internet**.\n",
        "2. Cả 6 run (`Run 74–79`) đều attach `nhphuoc/data-training` và `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126` raw.\n",
        "3. Bấm **Run All**.\n",
    ])
    (OUT / "README.md").write_text("".join(readme_lines), encoding="utf-8")
    print(f"Wrote {OUT / 'README.md'}")


if __name__ == "__main__":
    build()
