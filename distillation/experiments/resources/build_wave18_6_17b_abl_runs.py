"""Generate Wave 18: 6 Kaggle 2xT4 notebooks — 3x Qwen3-1.7B w/o Method 2 + 3x Llama-3.2-1B-Instruct Full Model.

- Runs 80/81/82: Qwen/Qwen3-1.7B (rev 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e)
  w/o Method 2 — Two-Stage 4-Logit Loss (Loc08 + Vocab CE, lambda_loc=0.8, K=1,660,
  DECISION_LOSS_MODE="vocab_ce", EW=0.0, FTW=0.0, NoSwap, Sym-TTA ON), seeds 42 / 123 / 2026.
  Replaces single-seed legacy Block (b) in Paper 2 Table IV with a 3-seed matched Loc08 ablation.
- Runs 83/84/85: unsloth/Llama-3.2-1B-Instruct (ungated exact mirror of meta-llama/Llama-3.2-1B-Instruct,
  pinned rev 5a8abab4a5d6f164389b1079fb721cfab8d7126c)
  Full Model (Loc08, lambda_loc=0.8, K=1,660, DECISION_LOSS_MODE="4logit", pw=0.9, p_w=0.5,
  EW=0.0, FTW=0.0, NoSwap, Sym-TTA ON), seeds 42 / 123 / 2026.
  Cross-architecture generalization test outside the Qwen family (also yields 3-seed Orig vs Sym).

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
OUT = BEST / "wave18_6_17b_abl_runs"

REV_QWEN17 = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
MODEL_LLAMA1B = "unsloth/Llama-3.2-1B-Instruct"
REV_LLAMA1B = "5a8abab4a5d6f164389b1079fb721cfab8d7126c"

DECISION_LOSS_PW09 = {
    "presence_pos_weight": 0.9,
    "presence_weight": 0.5,
    "active_targets": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    "same_margin_weight": 0.0,
    "same_tau": 1.0,
}

# (run_id, model, rev, model_short, model_slug, family, tag, seed, lambda_loc, quota, loss_mode, desc)
RUNS = [
    (
        80, "Qwen/Qwen3-1.7B", REV_QWEN17, "17B", "17b",
        "Loc08VocabCE", "loc08_vocabce", 42, 0.8, 1660, "vocab_ce",
        "Qwen3-1.7B w/o Method 2 (Loc08 + Vocab CE)",
    ),
    (
        81, "Qwen/Qwen3-1.7B", REV_QWEN17, "17B", "17b",
        "Loc08VocabCE", "loc08_vocabce", 123, 0.8, 1660, "vocab_ce",
        "Qwen3-1.7B w/o Method 2 (Loc08 + Vocab CE)",
    ),
    (
        82, "Qwen/Qwen3-1.7B", REV_QWEN17, "17B", "17b",
        "Loc08VocabCE", "loc08_vocabce", 2026, 0.8, 1660, "vocab_ce",
        "Qwen3-1.7B w/o Method 2 (Loc08 + Vocab CE)",
    ),
    (
        83, MODEL_LLAMA1B, REV_LLAMA1B, "Llama32_1B", "llama32_1b",
        "Loc08", "loc08", 42, 0.8, 1660, "4logit",
        "Llama-3.2-1B-Instruct Full Model (Loc08, Two-Stage 4-Logit)",
    ),
    (
        84, MODEL_LLAMA1B, REV_LLAMA1B, "Llama32_1B", "llama32_1b",
        "Loc08", "loc08", 123, 0.8, 1660, "4logit",
        "Llama-3.2-1B-Instruct Full Model (Loc08, Two-Stage 4-Logit)",
    ),
    (
        85, MODEL_LLAMA1B, REV_LLAMA1B, "Llama32_1B", "llama32_1b",
        "Loc08", "loc08", 2026, 0.8, 1660, "4logit",
        "Llama-3.2-1B-Instruct Full Model (Loc08, Two-Stage 4-Logit)",
    ),
]


def build_clean_runtime_cell() -> str:
    return (
        definitions(HERE / "rationale_localization.py", ["pair_windows", "compute_error_audit"])
        + "\n"
        + (HERE / "student_label_first_clean.py").read_text(encoding="utf-8")
        + "\nremember_worker_cell('clean_runtime')\n"
    )


def allow_llama_in_setup(setup_code: str) -> str:
    old = "assert STUDENT_MODEL in {'Qwen/Qwen3-1.7B','Qwen/Qwen3-0.6B'}"
    new = "assert STUDENT_MODEL in {'Qwen/Qwen3-1.7B','Qwen/Qwen3-0.6B','unsloth/Llama-3.2-1B-Instruct'}"
    if old not in setup_code:
        raise ValueError("Expected STUDENT_MODEL assertion not found in Cell 6")
    return setup_code.replace(old, new, 1)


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
        "MODEL_REVISION": REV_QWEN17,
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
    compile(runtime_cell_source, "wave18:clean_runtime", "exec")
    setup_llama_source = allow_llama_in_setup(source(parent["cells"][6]))
    compile(setup_llama_source, "wave18:setup_llama", "exec")

    OUT.mkdir(parents=True, exist_ok=True)
    for old_nb in OUT.glob("Run*.ipynb"):
        old_nb.unlink()
    parent_sha = hashlib.sha256(PARENT.read_bytes()).hexdigest()
    outputs: set[str] = set()
    rows_readme = []

    for run_id, model, rev, model_short, model_slug, family, tag, seed, lam, quota, loss_mode, desc in RUNS:
        nb = copy.deepcopy(parent)
        output_dir = f"/kaggle/working/best_student_w18_r{run_id}_{tag}_nofmt_noswap_pw09_p05_{model_slug}_s{seed}"
        if output_dir in outputs:
            raise ValueError(f"Duplicate OUTPUT_DIR: {output_dir}")
        outputs.add(output_dir)

        title = f"Run{run_id} — V3.9 {family} ({desc}, NoFormat, NoSwap, pw0.9/p_w0.5), {model_short}, seed{seed} — Kaggle T4×2"
        loc_cfg = loc_config(lam)
        changes = {
            "STUDENT_MODEL": model,
            "MODEL_REVISION": rev,
            "SEED": seed,
            "OUTPUT_DIR": output_dir,
            "EVIDENCE_PAIRS": quota,
            "EVIDENCE_LOSS_WEIGHT": 0.0,
            "FORMAT_TOKEN_WEIGHT": 0.0,
            "DECISION_LOSS_MODE": loss_mode,
            "DECISION_LOSS": copy.deepcopy(DECISION_LOSS_PW09),
            "LOCALIZATION": loc_cfg,
        }

        new_settings = replace_settings(source(parent["cells"][2]), changes, title)
        new_settings = remove_setting(new_settings, "ASPECT_AUX_WEIGHTS")
        new_settings = insert_after_setting(
            new_settings,
            "EVIDENCE_LOSS_WEIGHT",
            "EVIDENCE_LOSS_MODE",
            "content_token_mean",
            "No hardcoded per-aspect aux weights; EW=0.0 in Loc-Only.",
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

        is_llama = model == MODEL_LLAMA1B
        if is_llama:
            nb["cells"][6]["source"] = setup_llama_source.splitlines(keepends=True)

        nb["cells"][0]["source"] = (
            f"# {title}\n\n"
            f"Paper 2 Wave 18 — {desc} "
            f"(`lambda_loc={lam}`, `K={quota:,}`, `EW=0.0`, `DECISION_LOSS_MODE='{loss_mode}'`, "
            f"`pw=0.9`, `p_w=0.5`, seed {seed}).\n\n"
            f"`{model}` pinned rev `{rev}`, LoRA r=16/alpha=32/dropout=0.05, "
            "3 epochs, LR=2e-4 (LoRA) / 5e-4 (loc head), effective batch 8 (T4×2 DDP). "
            "Semantic 1-token labels ` First / Second / Same / Missing`; "
            "no trailing `<EVIDENCE>` text generation (`EVIDENCE_LOSS_WEIGHT=0.0`), no standalone format CE "
            "(`FORMAT_TOKEN_WEIGHT=0.0`), Train Swap OFF, Lockstep Sym-TTA ON, No K5/Soup/SAME margin/LS.\n\n"
            "Import Kaggle, bật **GPU T4×2 + Internet**, attach **`nhphuoc/data-training`** và "
            "**`nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126`** raw, rồi **Run All**.\n"
        ).splitlines(keepends=True)

        allowed_diff_cells = (2, 6, 16) if is_llama else (2, 16)
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code" and idx not in allowed_diff_cells and source(cell) != source(parent["cells"][idx]):
                raise ValueError(f"Unexpected cell {idx} drift from parent Run35")
            if cell["cell_type"] == "code":
                cell["execution_count"] = None
                cell["outputs"] = []
                compile(source(cell), f"Run{run_id}:cell{idx}", "exec")

        hashes = captured_sources(nb, f"Run{run_id}")
        parent_hashes = parent["metadata"]["sudo_experiment"]["shared_source_hashes"]
        allowed_diff_roles = ("settings", "setup", "clean_runtime") if is_llama else ("settings", "clean_runtime")
        for r in ROLES:
            if r not in allowed_diff_roles and hashes[r] != parent_hashes[r]:
                raise ValueError(f"Unexpected runtime hash mismatch for role {r} on Run{run_id}")
        if hashes["clean_runtime"] == parent_hashes["clean_runtime"]:
            raise ValueError(f"Expected updated clean_runtime hash on Run{run_id}")
        if "class CleanAspectSpanHead" not in runtime_cell_source:
            raise ValueError(f"Run{run_id} missing CleanAspectSpanHead in clean_runtime")
        if "date_string='26 Jul 2024'" not in runtime_cell_source:
            raise ValueError(f"Run{run_id} missing deterministic non-Qwen chat template in clean_runtime")
        if "ASPECT_AUX_WEIGHTS" in new_settings:
            raise ValueError(f"Run{run_id} should not retain ASPECT_AUX_WEIGHTS")

        nb["metadata"]["sudo_experiment"] = {
            "version": "3.9",
            "report_family": f"{model_short} Paper 2 ({family})",
            "variant": f"v39-w18-r{run_id}-{tag}-nofmt-noswap-pw09-p05-{model_slug}-s{seed}",
            "batch": "wave18",
            "platform": "kaggle_2xT4",
            "parent": str(PARENT.relative_to(ROOT)),
            "parent_sha256": parent_sha,
            "runtime_reference_run": 35,
            "model": model,
            "model_revision": rev,
            "train_swap": False,
            "localization": loc_cfg,
            "decision_loss_mode": loss_mode,
            "evidence_pairs": quota,
            "ablation": family,
            "shared_source_hashes": hashes,
            "output_dir": output_dir,
        }

        out_path = OUT / f"Run{run_id}_V39_Sem1Tok_{family}_NoFormatNoSwap_PW09_PWeight05_{model_short}_s{seed}.ipynb"
        out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        rows_readme.append((run_id, out_path.name, model, desc, seed, lam, quota, loss_mode, output_dir))
        print(f"Wrote {out_path.name} -> {output_dir} (model={model}, K={quota}, lambda_loc={lam}, loss={loss_mode})")

    readme_lines = [
        "# Wave 18 — 6 Runs: 3× `Qwen3-1.7B` w/o Method 2 (`Vocab CE`) + 3× `Llama-3.2-1B-Instruct` Full Model (`Run 80–85`)\n\n",
        "Bộ 6 notebook trên 2×T4 (`3 epochs`, `LR=2e-4` LoRA / `5e-4` loc head, `eff batch=8`, `pw=0.9`, `p_w=0.5`, `FTW=0.0`, `EW=0.0`, `NoSwap`, `Sym-TTA ON`):\n",
        f"- **Runs 80–82 (`Qwen/Qwen3-1.7B`, rev `{REV_QWEN17}`):** w/o Method 2 (`Loc08 + Vocab CE`) — khóa chặt bảng Ablation 3-seed trên `1.7B` (xóa Block (b) 1-seed cũ).\n",
        f"- **Runs 83–85 (`{MODEL_LLAMA1B}`, ungated exact mirror of `meta-llama/Llama-3.2-1B-Instruct`, rev `{REV_LLAMA1B}`):** Full Model (`Loc08`, Two-Stage 4-Logit + Sym-TTA) — kiểm chứng tổng quát hóa sang kiến trúc ngoài Qwen (không cần HF token trên Kaggle).\n\n",
        "| # | Notebook | Model | Vai trò | Seed | `lambda_loc` | `K` | `DECISION_LOSS_MODE` | `OUTPUT_DIR` |\n",
        "|---:|---|---|---|---:|---:|---:|---|---|\n",
    ]
    for run_id, name, model, desc, seed, lam, quota, loss_mode, output_dir in rows_readme:
        readme_lines.append(
            f"| {run_id} | `{name}` | `{model}` | {desc} | {seed} | `{lam}` | `{quota}` | `{loss_mode}` | `{output_dir}` |\n"
        )
    readme_lines.extend([
        "\n## Cách chạy trên Kaggle\n",
        "1. Import từng `.ipynb`, bật **GPU T4×2 + Internet**.\n",
        "2. Cả 6 run (`Run 80–85`) đều attach **`nhphuoc/data-training`** và **`nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126`** raw.\n",
        "3. `Run 83–85` dùng `unsloth/Llama-3.2-1B-Instruct` (ungated) nên **không cần HF token**; nên chạy thử `Run 83` trước ~5 phút để xác nhận preflight + tokenizer Llama-3.2 qua mượt rồi chạy song song `Run 84–85`.\n",
        "4. Bấm **Run All**.\n",
    ])
    (OUT / "README.md").write_text("".join(readme_lines), encoding="utf-8")
    print(f"Wrote {OUT / 'README.md'}")


if __name__ == "__main__":
    build()
