"""Generate Wave 15: 6 Qwen3-1.7B Kaggle 2xT4 notebooks for 4-Channel Aspect Span Localization (Loc-Only).

Direct representation grounding from GPT0611 teacher spans on review hidden states:
- Base model: Qwen/Qwen3-1.7B pinned rev 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
- Semantic 1-token labels: ' First' / ' Second' / ' Same' / ' Missing'
- Two-stage 4-logit decision loss: Presence BCE (pw=0.9, p_w=0.5) + Hard 3-class Active CE
- LABEL_DECISION_WEIGHT = 3.0, FORMAT_TOKEN_WEIGHT = 0.0, EVIDENCE_LOSS_WEIGHT = 0.0
- ENABLE_TRAIN_SWAP = False, ENABLE_SYM_TTA = True, ENABLE_K5_GATING = False, ENABLE_SOUP = False
- Training-only 4-channel AspectSpanHead (dim=128, head_lr=5e-4, rho=0.1, mass_weight=0.25,
  calibrate_prior=True, PU loss pos_ce + rho*bg_ce + mass_weight*mass, drop_trailing_text=True,
  aspect_weights=None -> data-proportional valid-group mean) discarded at inference (0 ms extra latency).
- Runs 62/63/64: Loc03 (lambda_loc=0.3), seeds 42 / 123 / 2026
- Runs 65/66/67: Loc08 (lambda_loc=0.8), seeds 42 / 123 / 2026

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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BEST = ROOT / "experiments/training/best_student"
PARENT = BEST / "wave9_6_ablation_runs/Run35_V39_Sem1Tok_NoFormatNoSwap_PW09_PWeight05_17B_s42.ipynb"
OUT = BEST / "wave15_6_loc_runs"

REV17 = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
DECISION_LOSS_PW09 = {
    "presence_pos_weight": 0.9,
    "presence_weight": 0.5,
    "active_targets": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    "same_margin_weight": 0.0,
    "same_tau": 1.0,
}

# (run_id, family, tag, seed, lambda_loc)
RUNS = [
    (62, "Loc03", "loc03", 42, 0.3),
    (63, "Loc03", "loc03", 123, 0.3),
    (64, "Loc03", "loc03", 2026, 0.3),
    (65, "Loc08", "loc08", 42, 0.8),
    (66, "Loc08", "loc08", 123, 0.8),
    (67, "Loc08", "loc08", 2026, 0.8),
]


def build_clean_runtime_cell() -> str:
    return (
        definitions(HERE / "rationale_localization.py", ["pair_windows", "compute_error_audit"])
        + "\n"
        + (HERE / "student_label_first_clean.py").read_text(encoding="utf-8")
        + "\nremember_worker_cell('clean_runtime')\n"
    )


def loc_config(lam: float) -> dict:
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


def build() -> None:
    parent = json.loads(PARENT.read_text(encoding="utf-8"))
    reference = literal_settings(source(parent["cells"][2]))
    expected_parent = {
        "STUDENT_MODEL": "Qwen/Qwen3-1.7B",
        "MODEL_REVISION": REV17,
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
    compile(runtime_cell_source, "wave15:clean_runtime", "exec")

    OUT.mkdir(parents=True, exist_ok=True)
    for old_nb in OUT.glob("Run*.ipynb"):
        old_nb.unlink()
    parent_sha = hashlib.sha256(PARENT.read_bytes()).hexdigest()
    outputs: set[str] = set()
    rows_readme = []

    for run_id, family, tag, seed, lam in RUNS:
        nb = copy.deepcopy(parent)
        output_dir = f"/kaggle/working/best_student_w15_r{run_id}_{tag}_nofmt_noswap_pw09_p05_17b_s{seed}"
        if output_dir in outputs:
            raise ValueError(f"Duplicate OUTPUT_DIR: {output_dir}")
        outputs.add(output_dir)

        title = (
            f"Run{run_id} — V3.9 {family} (4-Ch Span Localization, Loc-Only, "
            f"lambda_loc={lam}, NoFormat, NoSwap, pw0.9/p_w0.5), 1.7B, seed{seed} — Kaggle T4×2"
        )
        loc_cfg = loc_config(lam)
        changes = {
            "SEED": seed,
            "OUTPUT_DIR": output_dir,
            "EVIDENCE_PAIRS": 1660,
            "EVIDENCE_LOSS_WEIGHT": 0.0,
            "FORMAT_TOKEN_WEIGHT": 0.0,
            "DECISION_LOSS": copy.deepcopy(DECISION_LOSS_PW09),
            "LOCALIZATION": loc_cfg,
        }
        new_settings = replace_settings(source(parent["cells"][2]), changes, title)
        parsed = literal_settings(new_settings)
        expected_parsed = {**reference, **changes}
        if parsed != expected_parsed:
            raise ValueError(f"Unexpected settings drift on Run{run_id}: {set(parsed) ^ set(expected_parsed)}")
        nb["cells"][2]["source"] = new_settings.splitlines(keepends=True)
        nb["cells"][16]["source"] = runtime_cell_source.splitlines(keepends=True)

        nb["cells"][0]["source"] = (
            f"# {title}\n\n"
            f"Direct representation grounding via training-only 4-channel Aspect Span Localization "
            f"(`lambda_loc={lam}`, `dim=128`, `head_lr=5e-4`, `rho=0.1`, `mass_weight=0.25`, `drop_trailing_text=True`, "
            f"`aspect_weights=None` -> natural valid-span frequency), `K=1,660`, `EW=0.0`, seed {seed}.\n\n"
            f"Qwen/Qwen3-1.7B pinned rev `{REV17}`, LoRA r=16/alpha=32/dropout=0.05, "
            "3 epochs, LR=2e-4 (LoRA) / 5e-4 (loc head), effective batch 8 (T4×2 DDP). "
            "Semantic 1-token labels ` First / Second / Same / Missing`; "
            "two-stage 4-logit decision loss (0.5 * Presence BCE pw=0.9 + Hard 3-class Active CE); "
            "no trailing `<EVIDENCE>` text generation (`EVIDENCE_LOSS_WEIGHT=0.0`), no standalone format CE "
            "(`FORMAT_TOKEN_WEIGHT=0.0`), Train Swap OFF, Lockstep Sym-TTA ON, No K5/Soup/SAME margin/LS.\n\n"
            "Import Kaggle, bật **GPU T4×2 + Internet**, attach `nhphuoc/data-training` và "
            "`nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126` raw, rồi **Run All**. "
            "Settings và OUTPUT_DIR riêng đã điền sẵn.\n"
        ).splitlines(keepends=True)

        # Verify all other code cells (except settings=2 and clean_runtime=16) are bit-for-bit identical to Run35
        for i, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code" and i not in (2, 16) and source(cell) != source(parent["cells"][i]):
                raise ValueError(f"Unexpected cell {i} drift from parent Run35")
            if cell["cell_type"] == "code":
                cell["outputs"] = []
                cell["execution_count"] = None

        hashes = captured_sources(nb, f"Run{run_id}")
        parent_hashes = parent["metadata"]["sudo_experiment"]["shared_source_hashes"]
        for r in ROLES:
            if r not in ("settings", "clean_runtime") and hashes[r] != parent_hashes[r]:
                raise ValueError(f"Unexpected runtime hash mismatch for role {r} on Run{run_id}")
        if hashes["clean_runtime"] == parent_hashes["clean_runtime"]:
            raise ValueError(f"Expected updated clean_runtime hash on Run{run_id}")

        nb["metadata"]["sudo_experiment"] = {
            "version": "3.9",
            "report_family": "Proposed method (V3.9 4-Ch Span Localization)",
            "variant": f"v39-w15-r{run_id}-{tag}-nofmt-noswap-pw09-p05-17b-s{seed}",
            "batch": "wave15",
            "platform": "kaggle_2xT4",
            "parent": str(PARENT.relative_to(ROOT)),
            "parent_sha256": parent_sha,
            "runtime_reference_run": 35,
            "train_swap": False,
            "localization": loc_cfg,
            "ablation": family,
            "shared_source_hashes": hashes,
            "format_loss_contract": {
                "standalone_format_ce_weight": 0.0,
                "trailing_evidence_text_attached": False,
                "evidence_loss_weight": 0.0,
                "localization_pu_formula": "pos_ce + rho * bg_ce + mass_weight * mass",
            },
            "full_training_verified": False,
            "static_checks": "literal_settings; code_cells_and_exported_worker_compile; source_hashes",
        }

        fname = f"Run{run_id}_V39_Sem1Tok_{family}_NoFormatNoSwap_PW09_PWeight05_17B_s{seed}.ipynb"
        out_path = OUT / fname
        out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"Wrote {out_path.name} -> {output_dir}")
        rows_readme.append((run_id, fname, family, seed, lam, output_dir))

    if len(list(OUT.glob("*.ipynb"))) != 6:
        raise ValueError("Expected exactly 6 notebooks in wave15_6_loc_runs")

    readme_lines = [
        "# Wave 15 — 6 Runs `Qwen3-1.7B` 4-Channel Aspect Span Localization (`Loc-Only`, `pw=0.9, p_w=0.5, FTW=0.0, NoSwap, Sym-TTA ON`)\n",
        "\n",
        "Bộ 6 notebook `Qwen/Qwen3-1.7B` (`rev 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, 3 epochs, LR `2e-4` LoRA / `5e-4` loc head, effective batch 8 trên 2×T4) đánh trực tiếp tín hiệu GPT teacher spans vào **review hidden states** (bỏ sinh chuỗi `<EVIDENCE>` phía sau nhãn, `EW=0.0`, vứt head lúc suy luận → **0 ms latency thêm**):\n",
        "- **4-Channel `CleanAspectSpanHead`** (`dim=128`, FP32, PU prior-calibrated BCE `pos_ce + rho * bg_ce` với `rho=0.1` + within-review softmax mass `0.25`, `aspect_weights=None` → trung bình đều theo nhóm `(review, aspect)` có span hợp lệ, tự động theo tỷ lệ dữ liệu, không hardcode hệ số).\n",
        "- Giữ đồng bộ Main `NoFormat NoSwap`: `LDW=3.0`, `FTW=0.0`, `pw=0.9, p_w=0.5`, `K=1,660`, `Train Swap OFF`, `Lockstep Sym-TTA ON`, `No K5 / No Soup / No SAME Margin`.\n",
        "- Chia 2 mức cường độ $\\lambda_{\\mathrm{loc}}$ trên đủ 3 seed (`42 / 123 / 2026`): **Loc03 (`0.3`, tỷ lệ chuẩn tương đương V3.3 `0.1` dưới `LDW=3.0`)** và **Loc08 (`0.8`, áp lực representation mạnh hơn ~2.7×)**.\n",
        "\n",
        "| # | Notebook | Nhóm | Seed | `lambda_loc` | `K` / `EW` | `pw / p_w` | `OUTPUT_DIR` |\n",
        "|---:|---|---|---:|---:|---|---|---|\n",
    ]
    for idx, (rid, fname, fam, seed, lam, odir) in enumerate(rows_readme, 1):
        readme_lines.append(
            f"| {idx} | [Run{rid} {fam} s{seed}]({fname}) | **{fam}** | {seed} | `{lam}` | `1,660` / `0.0` | `0.9 / 0.5` | `{odir}` |\n"
        )
    readme_lines.extend([
        "\n",
        "## Cách chạy trên Kaggle\n",
        "Import từng notebook vào Kaggle, bật **GPU T4×2 + Internet**, attach đủ 2 datasets rồi **Run All**:\n",
        "- Gold: `nhphuoc/data-training`\n",
        "- Teacher GPT raw: `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126`\n",
        "\n",
        "Builder: [build_wave15_6_loc_runs.py](../../../resources/build_wave15_6_loc_runs.py).\n",
    ])
    (OUT / "README.md").write_text("".join(readme_lines), encoding="utf-8")
    print(f"Wrote {OUT / 'README.md'}")


if __name__ == "__main__":
    build()
