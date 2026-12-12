"""Generate 6 ready-to-upload Kaggle notebooks for Wave 3 (V3.9 Semantic 1-Token, Qwen3-1.7B)
in `distillation/experiments/training/best_student/wave3_6_runs/`.

Each notebook:
  - Uses the clean 19-cell Kaggle 2xT4 format from `SUDO_V3_9_BestStudent_Full_Kaggle.ipynb`
    (NO kagglehub auto-data cell; Settings at Cell 2 with `/kaggle/input` auto-discovery).
  - Populates every run-specific hyperparam directly in Cell 2 (zero placeholders).
  - Verifies `ast.parse()` + `compile()` on every code cell, `remember_worker_cell` capture
    compatibility, and dry-run `exec` of Cell 2 asserting every hyperparam.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BEST_DIR = ROOT / "experiments/training/best_student"
OUT_DIR = BEST_DIR / "wave3_6_runs"

V39_BASE = BEST_DIR / "SUDO_V3_9_BestStudent_Full_Kaggle.ipynb"

COMMON_EXPECTED = {
    "STUDENT_VERSION": "3.9",
    "STUDENT_MODEL": "Qwen/Qwen3-1.7B",
    "NUM_GPUS": 2,
    "QUANT_4BIT": True,
    "ENABLE_K5_GATING": False,
    "ENABLE_SOUP": False,
    "ENABLE_SYM_TTA": True,
    "LABEL_ENCODING": "1token_semantic",
    "LABEL_DECISION_WEIGHT": 3.0,
    "FORMAT_TOKEN_WEIGHT": 0.05,
    "SELECTION_SEED": 42,
    "LABEL_SMOOTHING": 0.0,
    "LOCALIZATION": {"lambda_loc": 0.0},
    "DECISION_LOSS": {
        "presence_pos_weight": 0.90,
        "active_targets": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "same_margin_weight": 0.0,
        "same_tau": 1.0,
    },
}

RUNS = [
    {
        "filename": "Run13_V39_Sem1Tok_Main_17B_s42.ipynb",
        "variant": "v39-w3-r13-sem1tok-main-s42",
        "banner": (
            "# Run 13 — V3.9 Semantic 1-Token Main (`First/Second/Same/Missing`, `4logit` Hard CE, "
            "`Swap=True`, `Sym-TTA=True`, `K=1660`, `1.7B`, `seed=42`)\n\n"
        ),
        "header_comment": (
            "# Run 13: V3.9 Semantic 1-Token Main (1token_semantic + 4logit Hard CE + Swap + Sym-TTA, "
            "K=1660, LDW=3.0/FTW=0.05/EW=0.5) — Qwen3-1.7B, seed=42, Kaggle 2xT4."
        ),
        "overrides": {
            "LABEL_ENCODING": "1token_semantic",
            "DECISION_LOSS_MODE": "4logit",
            "ENABLE_TRAIN_SWAP": True,
            "ENABLE_SYM_TTA": True,
            "EVIDENCE_PAIRS": 1660,
            "EVIDENCE_LOSS_WEIGHT": 0.5,
            "LABEL_DECISION_WEIGHT": 3.0,
            "FORMAT_TOKEN_WEIGHT": 0.05,
            "SEED": 42,
            "SELECTION_SEED": 42,
            "OUTPUT_DIR": "/kaggle/working/best_student_w3_r13_sem1tok_main_s42",
        },
        "override_block": (
            "# === Run 13 Settings Override (đã điền sẵn — không cần sửa) ===\n"
            'LABEL_ENCODING = "1token_semantic"\n'
            'DECISION_LOSS_MODE = "4logit"\n'
            "ENABLE_TRAIN_SWAP = True\n"
            "ENABLE_SYM_TTA = True\n"
            "EVIDENCE_PAIRS = 1660\n"
            "EVIDENCE_LOSS_WEIGHT = 0.5\n"
            "LABEL_DECISION_WEIGHT = 3.0\n"
            "FORMAT_TOKEN_WEIGHT = 0.05\n"
            "SEED = 42\n"
            "SELECTION_SEED = 42\n"
            'OUTPUT_DIR = "/kaggle/working/best_student_w3_r13_sem1tok_main_s42"\n'
        ),
    },
    {
        "filename": "Run14_V39_Sem1Tok_Main_17B_s123.ipynb",
        "variant": "v39-w3-r14-sem1tok-main-s123",
        "banner": (
            "# Run 14 — V3.9 Semantic 1-Token Main (`First/Second/Same/Missing`, `4logit` Hard CE, "
            "`Swap=True`, `Sym-TTA=True`, `K=1660`, `1.7B`, `seed=123`)\n\n"
        ),
        "header_comment": (
            "# Run 14: V3.9 Semantic 1-Token Main (1token_semantic + 4logit Hard CE + Swap + Sym-TTA, "
            "K=1660, LDW=3.0/FTW=0.05/EW=0.5) — Qwen3-1.7B, seed=123, Kaggle 2xT4."
        ),
        "overrides": {
            "LABEL_ENCODING": "1token_semantic",
            "DECISION_LOSS_MODE": "4logit",
            "ENABLE_TRAIN_SWAP": True,
            "ENABLE_SYM_TTA": True,
            "EVIDENCE_PAIRS": 1660,
            "EVIDENCE_LOSS_WEIGHT": 0.5,
            "LABEL_DECISION_WEIGHT": 3.0,
            "FORMAT_TOKEN_WEIGHT": 0.05,
            "SEED": 123,
            "SELECTION_SEED": 42,
            "OUTPUT_DIR": "/kaggle/working/best_student_w3_r14_sem1tok_main_s123",
        },
        "override_block": (
            "# === Run 14 Settings Override (đã điền sẵn — không cần sửa) ===\n"
            'LABEL_ENCODING = "1token_semantic"\n'
            'DECISION_LOSS_MODE = "4logit"\n'
            "ENABLE_TRAIN_SWAP = True\n"
            "ENABLE_SYM_TTA = True\n"
            "EVIDENCE_PAIRS = 1660\n"
            "EVIDENCE_LOSS_WEIGHT = 0.5\n"
            "LABEL_DECISION_WEIGHT = 3.0\n"
            "FORMAT_TOKEN_WEIGHT = 0.05\n"
            "SEED = 123\n"
            "SELECTION_SEED = 42\n"
            'OUTPUT_DIR = "/kaggle/working/best_student_w3_r14_sem1tok_main_s123"\n'
        ),
    },
    {
        "filename": "Run15_V39_Sem1Tok_GoldOnly_17B_s42.ipynb",
        "variant": "v39-w3-r15-sem1tok-goldonly-s42",
        "banner": (
            "# Run 15 — V3.9 Semantic 1-Token Gold-Only (`EVIDENCE_PAIRS=0`, `EW=0.0`, "
            "`4logit` Hard CE, `Swap=True`, `Sym-TTA=True`, `1.7B`, `seed=42`)\n\n"
        ),
        "header_comment": (
            "# Run 15: V3.9 Semantic 1-Token Gold-Only (1token_semantic + 4logit Hard CE + Swap + Sym-TTA, "
            "K=0, EW=0.0, LDW=3.0/FTW=0.05) — Qwen3-1.7B, seed=42, Kaggle 2xT4."
        ),
        "overrides": {
            "LABEL_ENCODING": "1token_semantic",
            "DECISION_LOSS_MODE": "4logit",
            "ENABLE_TRAIN_SWAP": True,
            "ENABLE_SYM_TTA": True,
            "EVIDENCE_PAIRS": 0,
            "EVIDENCE_LOSS_WEIGHT": 0.0,
            "LABEL_DECISION_WEIGHT": 3.0,
            "FORMAT_TOKEN_WEIGHT": 0.05,
            "SEED": 42,
            "SELECTION_SEED": 42,
            "OUTPUT_DIR": "/kaggle/working/best_student_w3_r15_sem1tok_goldonly_s42",
        },
        "override_block": (
            "# === Run 15 Settings Override (đã điền sẵn — không cần sửa) ===\n"
            'LABEL_ENCODING = "1token_semantic"\n'
            'DECISION_LOSS_MODE = "4logit"\n'
            "ENABLE_TRAIN_SWAP = True\n"
            "ENABLE_SYM_TTA = True\n"
            "EVIDENCE_PAIRS = 0\n"
            "EVIDENCE_LOSS_WEIGHT = 0.0\n"
            "LABEL_DECISION_WEIGHT = 3.0\n"
            "FORMAT_TOKEN_WEIGHT = 0.05\n"
            "SEED = 42\n"
            "SELECTION_SEED = 42\n"
            'OUTPUT_DIR = "/kaggle/working/best_student_w3_r15_sem1tok_goldonly_s42"\n'
        ),
    },
    {
        "filename": "Run16_V39_Sem1Tok_GoldOnly_17B_s123.ipynb",
        "variant": "v39-w3-r16-sem1tok-goldonly-s123",
        "banner": (
            "# Run 16 — V3.9 Semantic 1-Token Gold-Only (`EVIDENCE_PAIRS=0`, `EW=0.0`, "
            "`4logit` Hard CE, `Swap=True`, `Sym-TTA=True`, `1.7B`, `seed=123`)\n\n"
        ),
        "header_comment": (
            "# Run 16: V3.9 Semantic 1-Token Gold-Only (1token_semantic + 4logit Hard CE + Swap + Sym-TTA, "
            "K=0, EW=0.0, LDW=3.0/FTW=0.05) — Qwen3-1.7B, seed=123, Kaggle 2xT4."
        ),
        "overrides": {
            "LABEL_ENCODING": "1token_semantic",
            "DECISION_LOSS_MODE": "4logit",
            "ENABLE_TRAIN_SWAP": True,
            "ENABLE_SYM_TTA": True,
            "EVIDENCE_PAIRS": 0,
            "EVIDENCE_LOSS_WEIGHT": 0.0,
            "LABEL_DECISION_WEIGHT": 3.0,
            "FORMAT_TOKEN_WEIGHT": 0.05,
            "SEED": 123,
            "SELECTION_SEED": 42,
            "OUTPUT_DIR": "/kaggle/working/best_student_w3_r16_sem1tok_goldonly_s123",
        },
        "override_block": (
            "# === Run 16 Settings Override (đã điền sẵn — không cần sửa) ===\n"
            'LABEL_ENCODING = "1token_semantic"\n'
            'DECISION_LOSS_MODE = "4logit"\n'
            "ENABLE_TRAIN_SWAP = True\n"
            "ENABLE_SYM_TTA = True\n"
            "EVIDENCE_PAIRS = 0\n"
            "EVIDENCE_LOSS_WEIGHT = 0.0\n"
            "LABEL_DECISION_WEIGHT = 3.0\n"
            "FORMAT_TOKEN_WEIGHT = 0.05\n"
            "SEED = 123\n"
            "SELECTION_SEED = 42\n"
            'OUTPUT_DIR = "/kaggle/working/best_student_w3_r16_sem1tok_goldonly_s123"\n'
        ),
    },
    {
        "filename": "Run17_V39_Sem1Tok_NoTrainSwap_17B_s42.ipynb",
        "variant": "v39-w3-r17-sem1tok-noswap-s42",
        "banner": (
            "# Run 17 — V3.9 Semantic 1-Token No Train Swap (`ENABLE_TRAIN_SWAP=False`, `ENABLE_SYM_TTA=True`, "
            "`4logit` Hard CE, `K=1660`, `1.7B`, `seed=42`)\n\n"
        ),
        "header_comment": (
            "# Run 17: V3.9 Semantic 1-Token No Train Swap (1token_semantic + 4logit Hard CE + "
            "Train Swap OFF + Sym-TTA ON, K=1660) — Qwen3-1.7B, seed=42, Kaggle 2xT4."
        ),
        "overrides": {
            "LABEL_ENCODING": "1token_semantic",
            "DECISION_LOSS_MODE": "4logit",
            "ENABLE_TRAIN_SWAP": False,
            "ENABLE_SYM_TTA": True,
            "EVIDENCE_PAIRS": 1660,
            "EVIDENCE_LOSS_WEIGHT": 0.5,
            "LABEL_DECISION_WEIGHT": 3.0,
            "FORMAT_TOKEN_WEIGHT": 0.05,
            "SEED": 42,
            "SELECTION_SEED": 42,
            "OUTPUT_DIR": "/kaggle/working/best_student_w3_r17_sem1tok_noswap_s42",
        },
        "override_block": (
            "# === Run 17 Settings Override (đã điền sẵn — không cần sửa) ===\n"
            'LABEL_ENCODING = "1token_semantic"\n'
            'DECISION_LOSS_MODE = "4logit"\n'
            "ENABLE_TRAIN_SWAP = False\n"
            "ENABLE_SYM_TTA = True\n"
            "EVIDENCE_PAIRS = 1660\n"
            "EVIDENCE_LOSS_WEIGHT = 0.5\n"
            "LABEL_DECISION_WEIGHT = 3.0\n"
            "FORMAT_TOKEN_WEIGHT = 0.05\n"
            "SEED = 42\n"
            "SELECTION_SEED = 42\n"
            'OUTPUT_DIR = "/kaggle/working/best_student_w3_r17_sem1tok_noswap_s42"\n'
        ),
    },
    {
        "filename": "Run18_V39_Sem1Tok_Flat4CE_17B_s42.ipynb",
        "variant": "v39-w3-r18-sem1tok-flat4ce-s42",
        "banner": (
            "# Run 18 — V3.9 Semantic 1-Token Flat 4-Class CE (`DECISION_LOSS_MODE=\"4logit_flat\"`, "
            "`Swap=True`, `Sym-TTA=True`, `K=1660`, `1.7B`, `seed=42`)\n\n"
        ),
        "header_comment": (
            "# Run 18: V3.9 Semantic 1-Token Flat 4-Class CE (1token_semantic + 4logit_flat + "
            "Swap + Sym-TTA, K=1660) — Qwen3-1.7B, seed=42, Kaggle 2xT4."
        ),
        "overrides": {
            "LABEL_ENCODING": "1token_semantic",
            "DECISION_LOSS_MODE": "4logit_flat",
            "ENABLE_TRAIN_SWAP": True,
            "ENABLE_SYM_TTA": True,
            "EVIDENCE_PAIRS": 1660,
            "EVIDENCE_LOSS_WEIGHT": 0.5,
            "LABEL_DECISION_WEIGHT": 3.0,
            "FORMAT_TOKEN_WEIGHT": 0.05,
            "SEED": 42,
            "SELECTION_SEED": 42,
            "OUTPUT_DIR": "/kaggle/working/best_student_w3_r18_sem1tok_flat4ce_s42",
        },
        "override_block": (
            "# === Run 18 Settings Override (đã điền sẵn — không cần sửa) ===\n"
            'LABEL_ENCODING = "1token_semantic"\n'
            'DECISION_LOSS_MODE = "4logit_flat"\n'
            "ENABLE_TRAIN_SWAP = True\n"
            "ENABLE_SYM_TTA = True\n"
            "EVIDENCE_PAIRS = 1660\n"
            "EVIDENCE_LOSS_WEIGHT = 0.5\n"
            "LABEL_DECISION_WEIGHT = 3.0\n"
            "FORMAT_TOKEN_WEIGHT = 0.05\n"
            "SEED = 42\n"
            "SELECTION_SEED = 42\n"
            'OUTPUT_DIR = "/kaggle/working/best_student_w3_r18_sem1tok_flat4ce_s42"\n'
        ),
    },
]

EXPECTED_ROLES = [
    "settings",
    "prompts",
    "setup",
    "data",
    "metrics",
    "baseline_helpers",
    "source_spans",
    "clean_runtime",
]


def _to_lines(text: str) -> list[str]:
    lines = text.splitlines()
    if not lines:
        return []
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def _patch_settings_source(src: str, header_comment: str, override_block: str) -> str:
    lines = src.splitlines()
    assert lines[0].startswith("#"), f"Unexpected first line in Settings: {lines[0]!r}"
    lines[0] = header_comment
    patched = "\n".join(lines) + "\n"

    marker = "\nimport os\n"
    assert patched.count(marker) == 1, f"Expected single `import os` in Settings, got {patched.count(marker)}"
    patched = patched.replace(marker, "\n" + override_block + marker, 1)
    return patched


def build_all() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_nb = json.loads(V39_BASE.read_text(encoding="utf-8"))
    assert len(base_nb["cells"]) == 19, f"Expected 19 cells in base notebook, got {len(base_nb['cells'])}"

    for spec in RUNS:
        nb = copy.deepcopy(base_nb)

        # Prepend clear run banner to Cell 0 markdown.
        intro = "".join(nb["cells"][0]["source"])
        nb["cells"][0]["source"] = _to_lines(spec["banner"] + intro)

        # Patch Settings cell directly at index 2 (no Auto-Data cell).
        settings_src = "".join(nb["cells"][2]["source"])
        patched_settings = _patch_settings_source(settings_src, spec["header_comment"], spec["override_block"])
        nb["cells"][2]["source"] = _to_lines(patched_settings)

        # Keep metadata variant & settings hash in sync.
        if "sudo_experiment" in nb.get("metadata", {}):
            nb["metadata"]["sudo_experiment"]["variant"] = spec["variant"]
            hashes = nb["metadata"]["sudo_experiment"].get("shared_source_hashes")
            if isinstance(hashes, dict):
                marker = "remember_worker_cell('settings')"
                clean_s = patched_settings[: patched_settings.rfind(marker)].rstrip() + "\n"
                hashes["settings"] = hashlib.sha256(clean_s.encode()).hexdigest()

        # Clear any stray outputs/execution counts.
        for cell in nb["cells"]:
            if cell.get("cell_type") == "code":
                cell["outputs"] = []
                cell["execution_count"] = None

        # Static verification: compile EVERY code cell + verify remember_worker_cell compatibility.
        found_roles = []
        for idx, cell in enumerate(nb["cells"]):
            if cell.get("cell_type") != "code":
                continue
            code = "".join(cell["source"])
            ast.parse(code, filename=f"{spec['filename']}#cell_{idx}")
            compile(code, f"{spec['filename']}#cell_{idx}", "exec")
            role = cell.get("metadata", {}).get("sudo_role")
            if role != "driver":
                expected_tail = f"remember_worker_cell('{role}')"
                assert code.rstrip().endswith(expected_tail), (
                    f"{spec['filename']} cell {idx} ({role}) missing tail {expected_tail!r}"
                )
                found_roles.append(role)
        assert found_roles == EXPECTED_ROLES, f"{spec['filename']}: roles {found_roles} != {EXPECTED_ROLES}"

        # Dry-run exec of Settings cell (strip remember_worker_cell tail).
        s_code = "".join(nb["cells"][2]["source"])
        marker_pos = s_code.rfind("remember_worker_cell(")
        assert marker_pos != -1, f"Missing remember_worker_cell in {spec['filename']} cell 2"
        ns: dict = {}
        exec(s_code[:marker_pos], ns)
        for key, expected in {**COMMON_EXPECTED, **spec["overrides"]}.items():
            actual = ns.get(key)
            assert actual == expected, f"{spec['filename']}: {key}={actual!r} != expected {expected!r}"
        assert ns["TRAIN"]["epochs"]["rationale"] == 3
        assert ns["TRAIN"]["learning_rate"] == 2e-4
        assert ns["TRAIN"]["batch_size"] == 1
        assert ns["TRAIN"]["gradient_accumulation"] == 4
        assert ns["TRAIN"]["lora_r"] == 16
        assert ns["TRAIN"]["lora_alpha"] == 32
        assert ns["TRAIN"]["lora_dropout"] == 0.05
        assert ns["os"].environ["PYTHONHASHSEED"] == str(spec["overrides"]["SEED"])

        out_path = OUT_DIR / spec["filename"]
        out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(
            f"[OK] {out_path.name} ({out_path.stat().st_size:,} B, {len(nb['cells'])} cells) | "
            f"ENC={ns['LABEL_ENCODING']} LOSS={ns['DECISION_LOSS_MODE']} "
            f"SWAP={ns['ENABLE_TRAIN_SWAP']} TTA={ns['ENABLE_SYM_TTA']} "
            f"K={ns['EVIDENCE_PAIRS']} EW={ns['EVIDENCE_LOSS_WEIGHT']} "
            f"SEED={ns['SEED']} OUT={ns['OUTPUT_DIR']}"
        )


if __name__ == "__main__":
    build_all()
