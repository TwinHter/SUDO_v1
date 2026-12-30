"""Generate Wave 14: 6 Qwen3-0.6B runs comparing Main (B+ content-only token-level evidence CE) vs Gold-Only.

Recipe (Train Swap OFF, Sym-TTA ON, pw=0.9, p_w=0.5, FTW=0.0, 3 epochs, LR=2e-4):
- Base model: Qwen/Qwen3-0.6B pinned rev c1899de289a04d12100db370d81485cdf75e47ca
- Semantic 1-token labels: ' First' / ' Second' / ' Same' / ' Missing'
- Two-stage 4-logit decision loss: Presence BCE (pw=0.9, p_w=0.5) + Hard 3-class CE
- FORMAT_TOKEN_WEIGHT = 0.0 (no standalone format CE)
- EVIDENCE_LOSS_MODE = "content_token_mean" (Method B+: unweighted token-level mean CE over
  the 8 evidence value spans <chunks or NONE>; boilerplate tokens are assigned to group -1;
  no hardcoded per-aspect auxiliary weights)
- Runs 56/57/58: Main B+ (K=1,660, EW=0.5), seeds 42 / 123 / 2026
- Runs 59/60/61: Gold-Only matched control (K=0, EW=0.0), seeds 42 / 123 / 2026

Static build & verification only; no unit tests, model loading, or training.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path
from pprint import pformat

from build_best_student import definitions
from build_wave6_2_runs import ROLES, literal_settings, source
from build_wave9_6_ablation_runs import captured_sources
from build_wave10_6_runs import replace_settings

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BEST = ROOT / "experiments/training/best_student"
PARENT = BEST / "wave9_6_ablation_runs/Run35_V39_Sem1Tok_NoFormatNoSwap_PW09_PWeight05_17B_s42.ipynb"
OUT = BEST / "wave14_6_06b_bplus_runs"

REV06 = "c1899de289a04d12100db370d81485cdf75e47ca"
DECISION_LOSS_PW09 = {
    "presence_pos_weight": 0.9,
    "presence_weight": 0.5,
    "active_targets": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    "same_margin_weight": 0.0,
    "same_tau": 1.0,
}

# (run_id, family, tag, seed, evidence_pairs, evidence_weight)
RUNS = [
    (56, "MainBPlus", "main_bplus", 42, 1660, 0.5),
    (57, "MainBPlus", "main_bplus", 123, 1660, 0.5),
    (58, "MainBPlus", "main_bplus", 2026, 1660, 0.5),
    (59, "GoldOnlyClean", "goldonly_clean", 42, 0, 0.0),
    (60, "GoldOnlyClean", "goldonly_clean", 123, 0, 0.0),
    (61, "GoldOnlyClean", "goldonly_clean", 2026, 0, 0.0),
]


def remove_setting(code: str, name: str) -> str:
    tree = ast.parse(code)
    target_node = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == name:
                if target_node is not None:
                    raise ValueError(f"Repeated setting: {name}")
                target_node = node
    if target_node is None:
        raise ValueError(f"Setting not found to remove: {name}")
    lines = code.splitlines(keepends=True)
    del lines[target_node.lineno - 1 : target_node.end_lineno]
    return "".join(lines)


def insert_after_setting(code: str, anchor: str, name: str, value: object, comment: str = "") -> str:
    tree = ast.parse(code)
    anchor_node = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == name:
                raise ValueError(f"Setting already exists: {name}")
            if node.targets[0].id == anchor:
                anchor_node = node
    if anchor_node is None:
        raise ValueError(f"Anchor setting not found: {anchor}")
    lines = code.splitlines(keepends=True)
    suffix = f"  # {comment}" if comment else ""
    inserted = f"{name} = {pformat(value, sort_dicts=False)}{suffix}\n"
    lines.insert(anchor_node.end_lineno, inserted)
    return "".join(lines)


def build_clean_runtime_cell() -> str:
    return (
        definitions(HERE / "rationale_localization.py", ["pair_windows", "compute_error_audit"])
        + "\n"
        + (HERE / "student_label_first_clean.py").read_text(encoding="utf-8")
        + "\nremember_worker_cell('clean_runtime')\n"
    )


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
    compile(runtime_cell_source, "wave14:clean_runtime", "exec")

    OUT.mkdir(parents=True, exist_ok=True)
    parent_sha = hashlib.sha256(PARENT.read_bytes()).hexdigest()
    outputs: set[str] = set()
    rows_readme = []

    for run_id, family, tag, seed, quota, ew in RUNS:
        nb = copy.deepcopy(parent)
        output_dir = f"/kaggle/working/best_student_w14_r{run_id}_{tag}_nofmt_noswap_pw09_p05_06b_s{seed}"
        if output_dir in outputs:
            raise ValueError(f"Duplicate OUTPUT_DIR: {output_dir}")
        outputs.add(output_dir)

        title = f"Run{run_id} — {family} (B+ Content-Token Evidence CE, NoFormat, NoSwap, pw0.9/p_w0.5), 0.6B, seed{seed} — Kaggle T4×2"
        changes = {
            "STUDENT_MODEL": "Qwen/Qwen3-0.6B",
            "MODEL_REVISION": REV06,
            "SEED": seed,
            "OUTPUT_DIR": output_dir,
            "EVIDENCE_PAIRS": quota,
            "EVIDENCE_LOSS_WEIGHT": ew,
            "FORMAT_TOKEN_WEIGHT": 0.0,
            "DECISION_LOSS": copy.deepcopy(DECISION_LOSS_PW09),
        }
        new_settings = replace_settings(source(parent["cells"][2]), changes, title)
        new_settings = remove_setting(new_settings, "ASPECT_AUX_WEIGHTS")
        new_settings = insert_after_setting(
            new_settings,
            anchor="EVIDENCE_LOSS_WEIGHT",
            name="EVIDENCE_LOSS_MODE",
            value="content_token_mean",
            comment="Method B+: unweighted token-level mean CE over evidence value spans only (no boilerplate, no aspect weights).",
        )
        parsed = literal_settings(new_settings)
        expected_parsed = {k: v for k, v in reference.items() if k != "ASPECT_AUX_WEIGHTS"}
        expected_parsed.update(changes)
        expected_parsed["EVIDENCE_LOSS_MODE"] = "content_token_mean"
        if parsed != expected_parsed:
            raise ValueError(f"Unexpected settings drift on Run{run_id}: {set(parsed) ^ set(expected_parsed)}")
        nb["cells"][2]["source"] = new_settings.splitlines(keepends=True)
        nb["cells"][16]["source"] = runtime_cell_source.splitlines(keepends=True)

        role_desc = (
            f"Qwen3-0.6B Main B+ (K={quota}, EW={ew}, EVIDENCE_LOSS_MODE='content_token_mean', FTW=0.0, pw=0.9/p_w=0.5, TrainSwap OFF, Lockstep Sym-TTA ON), seed {seed}."
            if quota > 0
            else f"Qwen3-0.6B Gold-Only matched control (K=0, EW=0.0, FTW=0.0, pw=0.9/p_w=0.5, TrainSwap OFF, Lockstep Sym-TTA ON), seed {seed}."
        )
        nb["cells"][0]["source"] = (
            f"# {title}\n\n{role_desc}\n\n"
            f"Qwen/Qwen3-0.6B pinned rev `{REV06}`, LoRA r=16/alpha=32/dropout=0.05, "
            "3 epochs, LR=2e-4, effective batch 8 (T4×2 DDP). Semantic 1-token labels ` First / Second / Same / Missing`; "
            "two-stage 4-logit decision loss (0.5 * Presence BCE pw=0.9 + Hard 3-class Active CE); "
            "Method B+ evidence loss (`content_token_mean`: unweighted token-level mean CE over the 8 `<chunks or NONE>` value spans, "
            "masking boilerplate to group -1, zero hardcoded per-aspect weights); "
            "no standalone format CE (`FORMAT_TOKEN_WEIGHT=0.0`), no Train Swap, Lockstep Sym-TTA ON; "
            "no K5 gating, no LoRA soup, no ordinal soft targets, no SAME margin, no localization, no label smoothing.\n\n"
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

        # Compile every code cell and verify captured_sources + full concatenated standalone worker script
        hashes = captured_sources(nb, f"Run{run_id}")
        parent_hashes = parent["metadata"]["sudo_experiment"]["shared_source_hashes"]
        for r in ROLES:
            if r not in ("settings", "clean_runtime") and hashes[r] != parent_hashes[r]:
                raise ValueError(f"Unexpected runtime hash mismatch for role {r} on Run{run_id}")
        if hashes["clean_runtime"] == parent_hashes["clean_runtime"]:
            raise ValueError(f"Expected updated clean_runtime hash on Run{run_id}")

        nb["metadata"]["sudo_experiment"] = {
            "version": "3.9",
            "report_family": "Proposed method (V3.9 B+ 0.6B)",
            "variant": f"v39-w14-r{run_id}-{tag}-nofmt-noswap-pw09-p05-06b-s{seed}",
            "batch": "wave14",
            "platform": "kaggle_2xT4",
            "parent": str(PARENT.relative_to(ROOT)),
            "parent_sha256": parent_sha,
            "runtime_reference_run": 35,
            "train_swap": False,
            "evidence_loss_mode": "content_token_mean",
            "ablation": family,
            "shared_source_hashes": hashes,
            "format_loss_contract": copy.deepcopy(parent["metadata"]["sudo_experiment"]["format_loss_contract"]),
            "full_training_verified": False,
            "static_checks": "literal_settings; code_cells_and_exported_worker_compile; source_hashes",
        }

        fname = f"Run{run_id}_V39_Sem1Tok_{family}_NoFormatNoSwap_PW09_PWeight05_06B_s{seed}.ipynb"
        out_path = OUT / fname
        out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"Wrote {out_path.name} -> {output_dir}")
        rows_readme.append((run_id, fname, family, seed, quota, ew, output_dir))

    if len(list(OUT.glob("*.ipynb"))) != 6:
        raise ValueError("Expected exactly 6 notebooks in wave14_6_06b_bplus_runs")

    readme_lines = [
        "# Wave 14 — 6 Runs `Qwen3-0.6B` đối chứng `Main B+` vs `Gold-Only` (`pw=0.9, p_w=0.5, FTW=0.0, NoSwap, Sym-TTA ON`)\n",
        "\n",
        "Bộ 6 notebook `Qwen/Qwen3-0.6B` (`rev c1899de289a04d12100db370d81485cdf75e47ca`, 3 epochs, LR `2e-4`, effective batch 8 trên 2×T4) kiểm định trực tiếp đóng góp của Teacher evidence trên backbone nhỏ với **Phương án B+ (`EVIDENCE_LOSS_MODE='content_token_mean'`)**:\n",
        "- Loại bỏ hoàn toàn hằng số cứng `ASPECT_AUX_WEIGHTS` (`0.4 / 0.75`).\n",
        "- Loại bỏ `43.9%` token boilerplate (`aspect: Review 1: ... | Review 2: \\n`) khỏi `L_evidence` (đưa về `group = -1`, không tính loss khi `FTW = 0.0`).\n",
        "- Tính unweighted token-level mean CE trên đúng 8 vùng giá trị `<chunks or NONE>` của 4 aspect.\n",
        "- Giữ `pw = 0.9, p_w = 0.5`, `LDW = 3.0`, `FTW = 0.0`, `Train Swap OFF`, `Lockstep Sym-TTA ON`, `No K5 / No Soup / No SAME Margin`.\n",
        "\n",
        "| # | Notebook | Nhóm | Seed | `K` / `EW` | `EVIDENCE_LOSS_MODE` | `pw / p_w` | `OUTPUT_DIR` |\n",
        "|---:|---|---|---:|---|---|---|---|\n",
    ]
    for idx, (rid, fname, fam, seed, q, ew, odir) in enumerate(rows_readme, 1):
        label = "**Main B+**" if q > 0 else "**Gold-Only**"
        readme_lines.append(
            f"| {idx} | [Run{rid} {fam} s{seed}]({fname}) | {label} | {seed} | `{q:,}` / `{ew}` | `content_token_mean` | `0.9 / 0.5` | `{odir}` |\n"
        )
    readme_lines.extend([
        "\n",
        "## Cách chạy trên Kaggle\n",
        "Import từng notebook vào Kaggle, bật **GPU T4×2 + Internet**, attach đủ 2 datasets rồi **Run All**:\n",
        "- Gold: `nhphuoc/data-training`\n",
        "- Teacher GPT raw: `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126`\n",
        "\n",
        "Mỗi run xuất sẵn cả `Sym-TTA ON` lẫn `Original-Only` (`No Sym-TTA`) trên Val và Test.\n",
        "\n",
        "Builder: [build_wave14_6_06b_bplus_runs.py](../../../resources/build_wave14_6_06b_bplus_runs.py).\n",
    ])
    (OUT / "README.md").write_text("".join(readme_lines), encoding="utf-8")
    print("Prepared 6 Wave 14 0.6B notebooks + README; static compilation and hash checks passed.")


if __name__ == "__main__":
    build()
