"""Generate 6 ready-to-upload Kaggle notebooks for Wave 2 (Qwen3-1.7B) in best_student/wave2_6_runs/.

Each notebook:
  - Uses standard Kaggle `/kaggle/input` paths (attach the 2 datasets via Add Input; Settings
    retains its built-in `/kaggle/input` path auto-discovery fallback).
  - Populates the exact run-specific hyperparams directly in the Settings cell (Cell 2, no manual copy-paste).
  - Runs static `ast.parse()` + `compile()` on every code cell,
    plus dry-run `exec` of the Settings cell to verify every hyperparam value.
"""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BEST_DIR = ROOT / "experiments/training/best_student"
OUT_DIR = BEST_DIR / "wave2_6_runs"

V39_BASE = BEST_DIR / "SUDO_V3_9_BestStudent_Full_Kaggle.ipynb"
V31_BASE = BEST_DIR / "SUDO_V3_1_New_Kaggle.ipynb"


RUNS = [
    {
        "filename": "Run07_V39_DropFormat_17B_s42.ipynb",
        "base": V39_BASE,
        "family": "v39",
        "banner": "# Run 07 — V3.9 Drop Format Loss (`FORMAT_TOKEN_WEIGHT=0.0`, `LDW=3.0`, `EW=0.5`, `K=1660`, `1.7B`, `seed=42`)\n\n",
        "header_comment": "# Run 07: V3.9 Drop Format Loss (FTW=0.0, chỉ giữ Target 3.0 + Evidence 0.5) — Qwen3-1.7B, seed=42, Kaggle 2xT4.",
        "overrides": {
            "FORMAT_TOKEN_WEIGHT": 0.0,
            "LABEL_DECISION_WEIGHT": 3.0,
            "EVIDENCE_LOSS_WEIGHT": 0.5,
            "EVIDENCE_PAIRS": 1660,
            "SEED": 42,
            "SELECTION_SEED": 42,
            "OUTPUT_DIR": "/kaggle/working/best_student_r7_nofmt_17b_s42",
        },
        "override_block": (
            "# === Run 07 Settings Override (đã điền sẵn — không cần sửa) ===\n"
            "FORMAT_TOKEN_WEIGHT = 0.0\n"
            "SEED = 42\n"
            "SELECTION_SEED = 42\n"
            'OUTPUT_DIR = "/kaggle/working/best_student_r7_nofmt_17b_s42"\n'
        ),
    },
    {
        "filename": "Run08_V39_EqualLoss_NoFmt_17B_s42.ipynb",
        "base": V39_BASE,
        "family": "v39",
        "banner": "# Run 08 — V3.9 Equal Loss 1:1 + Drop Format (`LDW=1.0`, `FTW=0.0`, `EW=1.0`, `K=1660`, `1.7B`, `seed=42`)\n\n",
        "header_comment": "# Run 08: V3.9 Equal Weight 1:1 + Drop Format (LDW=1.0, FTW=0.0, EW=1.0) — Qwen3-1.7B, seed=42, Kaggle 2xT4.",
        "overrides": {
            "LABEL_DECISION_WEIGHT": 1.0,
            "FORMAT_TOKEN_WEIGHT": 0.0,
            "EVIDENCE_LOSS_WEIGHT": 1.0,
            "EVIDENCE_PAIRS": 1660,
            "SEED": 42,
            "SELECTION_SEED": 42,
            "OUTPUT_DIR": "/kaggle/working/best_student_r8_eq11_nofmt_17b_s42",
        },
        "override_block": (
            "# === Run 08 Settings Override (đã điền sẵn — không cần sửa) ===\n"
            "LABEL_DECISION_WEIGHT = 1.0\n"
            "FORMAT_TOKEN_WEIGHT = 0.0\n"
            "EVIDENCE_LOSS_WEIGHT = 1.0\n"
            "SEED = 42\n"
            "SELECTION_SEED = 42\n"
            'OUTPUT_DIR = "/kaggle/working/best_student_r8_eq11_nofmt_17b_s42"\n'
        ),
    },
    {
        "filename": "Run09_V39_Ratio21_NoFmt_17B_s42.ipynb",
        "base": V39_BASE,
        "family": "v39",
        "banner": "# Run 09 — V3.9 Ratio 2:1 + Drop Format (`LDW=2.0`, `FTW=0.0`, `EW=1.0`, `K=1660`, `1.7B`, `seed=42`)\n\n",
        "header_comment": "# Run 09: V3.9 Ratio 2:1 + Drop Format (LDW=2.0, FTW=0.0, EW=1.0, Ev = 1/2 Target) — Qwen3-1.7B, seed=42, Kaggle 2xT4.",
        "overrides": {
            "LABEL_DECISION_WEIGHT": 2.0,
            "FORMAT_TOKEN_WEIGHT": 0.0,
            "EVIDENCE_LOSS_WEIGHT": 1.0,
            "EVIDENCE_PAIRS": 1660,
            "SEED": 42,
            "SELECTION_SEED": 42,
            "OUTPUT_DIR": "/kaggle/working/best_student_r9_ratio21_nofmt_17b_s42",
        },
        "override_block": (
            "# === Run 09 Settings Override (đã điền sẵn — không cần sửa) ===\n"
            "LABEL_DECISION_WEIGHT = 2.0\n"
            "FORMAT_TOKEN_WEIGHT = 0.0\n"
            "EVIDENCE_LOSS_WEIGHT = 1.0\n"
            "SEED = 42\n"
            "SELECTION_SEED = 42\n"
            'OUTPUT_DIR = "/kaggle/working/best_student_r9_ratio21_nofmt_17b_s42"\n'
        ),
    },
    {
        "filename": "Run10_V39_Ev2800_17B_s42.ipynb",
        "base": V39_BASE,
        "family": "v39",
        "banner": "# Run 10 — V3.9 More Teacher Evidence (`EVIDENCE_PAIRS=2800` High-priority, `1.7B`, `seed=42`)\n\n",
        "header_comment": "# Run 10: V3.9 More Teacher Evidence (K=2800, 100% High-priority) — Qwen3-1.7B, seed=42, Kaggle 2xT4.",
        "overrides": {
            "LABEL_DECISION_WEIGHT": 3.0,
            "FORMAT_TOKEN_WEIGHT": 0.05,
            "EVIDENCE_LOSS_WEIGHT": 0.5,
            "EVIDENCE_PAIRS": 2800,
            "EVIDENCE_BALANCE": {"max_gap": 1.0, "allow_smaller_quota": True},
            "SEED": 42,
            "SELECTION_SEED": 42,
            "OUTPUT_DIR": "/kaggle/working/best_student_r10_ev2800_17b_s42",
        },
        "override_block": (
            "# === Run 10 Settings Override (đã điền sẵn — không cần sửa) ===\n"
            "EVIDENCE_PAIRS = 2800\n"
            'EVIDENCE_BALANCE = {"max_gap": 1.0, "allow_smaller_quota": True}\n'
            "SEED = 42\n"
            "SELECTION_SEED = 42\n"
            'OUTPUT_DIR = "/kaggle/working/best_student_r10_ev2800_17b_s42"\n'
        ),
    },
    {
        "filename": "Run11_V31New_Rat_17B_s123.ipynb",
        "base": V31_BASE,
        "family": "v31",
        "banner": "# Run 11 — V3.1 Rationale New (`K=1660`, `w=1.0`, `1.7B`, `seed=123`, `SELECTION_SEED=42`)\n\n",
        "header_comment": "# Run 11: V3.1 Rationale New (FP16 merged Test + KV-cache Val fix + swap audit) — Qwen3-1.7B, seed=123, Kaggle 2xT4.",
        "overrides": {
            "EVIDENCE_PAIRS": 1660,
            "EVIDENCE_LOSS_WEIGHT": 1.0,
            "SEED": 123,
            "SELECTION_SEED": 42,
            "OUTPUT_DIR": "/kaggle/working/v31_new_rat_17b_s123",
        },
        "override_block": (
            "# === Run 11 Settings Override (đã điền sẵn — không cần sửa) ===\n"
            "SEED = 123\n"
            "SELECTION_SEED = 42\n"
            'OUTPUT_DIR = "/kaggle/working/v31_new_rat_17b_s123"\n'
        ),
    },
    {
        "filename": "Run12_V31New_Rat_17B_s2026.ipynb",
        "base": V31_BASE,
        "family": "v31",
        "banner": "# Run 12 — V3.1 Rationale New (`K=1660`, `w=1.0`, `1.7B`, `seed=2026`, `SELECTION_SEED=42`)\n\n",
        "header_comment": "# Run 12: V3.1 Rationale New (FP16 merged Test + KV-cache Val fix + swap audit) — Qwen3-1.7B, seed=2026, Kaggle 2xT4.",
        "overrides": {
            "EVIDENCE_PAIRS": 1660,
            "EVIDENCE_LOSS_WEIGHT": 1.0,
            "SEED": 2026,
            "SELECTION_SEED": 42,
            "OUTPUT_DIR": "/kaggle/working/v31_new_rat_17b_s2026",
        },
        "override_block": (
            "# === Run 12 Settings Override (đã điền sẵn — không cần sửa) ===\n"
            "SEED = 2026\n"
            "SELECTION_SEED = 42\n"
            'OUTPUT_DIR = "/kaggle/working/v31_new_rat_17b_s2026"\n'
        ),
    },
]


def _to_lines(text: str) -> list[str]:
    lines = text.splitlines()
    if not lines:
        return []
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def _patch_settings_source(src: str, header_comment: str, override_block: str) -> str:
    # Replace first comment line with run-specific header comment.
    lines = src.splitlines()
    assert lines[0].startswith("#"), f"Unexpected first line in Settings: {lines[0]!r}"
    lines[0] = header_comment
    patched = "\n".join(lines) + "\n"

    # Inject run-specific override block immediately before `import os`.
    marker = "\nimport os\n"
    assert patched.count(marker) == 1, f"Expected single `import os` in Settings, got {patched.count(marker)}"
    patched = patched.replace(marker, "\n" + override_block + marker, 1)
    return patched


def build_all() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for spec in RUNS:
        nb = copy.deepcopy(json.loads(spec["base"].read_text(encoding="utf-8")))

        # Prepend clear run banner to Cell 0 markdown.
        intro = "".join(nb["cells"][0]["source"])
        nb["cells"][0]["source"] = _to_lines(spec["banner"] + intro)

        # Patch Settings cell directly at index 2 (no Auto-Data cell).
        settings_src = "".join(nb["cells"][2]["source"])
        patched_settings = _patch_settings_source(settings_src, spec["header_comment"], spec["override_block"])
        nb["cells"][2]["source"] = _to_lines(patched_settings)

        # Clear any stray outputs/execution counts.
        for cell in nb["cells"]:
            if cell.get("cell_type") == "code":
                cell["outputs"] = []
                cell["execution_count"] = None

        # Static verification: compile EVERY code cell + dry-run exec Settings cell to assert exact overrides.
        for idx, cell in enumerate(nb["cells"]):
            if cell.get("cell_type") != "code":
                continue
            code = "".join(cell["source"])
            ast.parse(code, filename=f"{spec['filename']}#cell_{idx}")
            compile(code, f"{spec['filename']}#cell_{idx}", "exec")

        # Verify Settings cell dry-run (strip remember_worker_cell tail).
        s_code = "".join(nb["cells"][2]["source"])
        marker_pos = s_code.rfind("remember_worker_cell(")
        assert marker_pos != -1, f"Missing remember_worker_cell in {spec['filename']} cell 2"
        ns: dict = {}
        exec(s_code[:marker_pos], ns)
        for key, expected in spec["overrides"].items():
            actual = ns.get(key)
            assert actual == expected, f"{spec['filename']}: {key}={actual!r} != expected {expected!r}"
        assert ns["os"].environ["PYTHONHASHSEED"] == str(spec["overrides"]["SEED"])

        out_path = OUT_DIR / spec["filename"]
        out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(
            f"[OK] {out_path.name} ({out_path.stat().st_size:,} B, {len(nb['cells'])} cells) | "
            f"SEED={ns['SEED']} SEL={ns['SELECTION_SEED']} K={ns['EVIDENCE_PAIRS']} "
            f"EW={ns['EVIDENCE_LOSS_WEIGHT']} "
            + (f"LDW={ns['LABEL_DECISION_WEIGHT']} FTW={ns['FORMAT_TOKEN_WEIGHT']} " if spec["family"] == "v39" else "")
            + f"OUT={ns['OUTPUT_DIR']}"
        )


if __name__ == "__main__":
    build_all()
