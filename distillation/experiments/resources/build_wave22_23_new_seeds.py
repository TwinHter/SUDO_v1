"""Build Wave 22 (seed 7) and Wave 23 (seed 999): 2 folders x 11 notebooks = 22 notebooks.

Covers every trained configuration reported in the current paper results tables
(Tables IV, V, VI + Wave 21 Llama Flat 4-Logit CE) to expand from 3 seeds
(42, 123, 2026) to 5 seeds (7, 42, 123, 999, 2026):
- Qwen3-1.7B (4 runs/seed): Full Model (Loc08), Vocab CE, Flat 4-Logit CE, w/o Span Loc (GoldOnlyClean)
- Llama-3.2-1B-Instruct (4 runs/seed): Full Model (Loc08), Vocab CE, Flat 4-Logit CE, w/o Span Loc (GoldOnlyClean)
- Qwen3-0.6B (3 runs/seed): Full Model (Loc08), Vocab CE, w/o Span Loc (GoldOnlyClean)

Note: Original-order decoding is evaluated automatically from each Full Model checkpoint
(`original_only_metrics`), so it requires no separate training notebook.
Only the settings cell, header markdown, and `sudo_experiment` metadata change. No GPU work.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from build_wave6_2_runs import BEST, ROOT, literal_settings, source
from build_wave9_6_ablation_runs import captured_sources
from build_wave10_6_runs import replace_settings
from build_wave19_20_ablations import GOLD, TEACHER, TEACHER_PATH

BACKBONES = {
    "17B": {
        "model": "Qwen/Qwen3-1.7B",
        "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "parent_run": 65,
        "parent_glob": "wave15_6_loc_runs/Run65_V39_Sem1Tok_Loc08_NoFormatNoSwap_PW09_PWeight05_17B_s42.ipynb",
        "variants": ("full", "vocab_ce", "4logit_flat", "gold_only"),
    },
    "Llama32_1B": {
        "model": "unsloth/Llama-3.2-1B-Instruct",
        "revision": "5a8abab4a5d6f164389b1079fb721cfab8d7126c",
        "parent_run": 83,
        "parent_glob": "wave18_6_17b_abl_runs/Run83_V39_Sem1Tok_Loc08_NoFormatNoSwap_PW09_PWeight05_Llama32_1B_s42.ipynb",
        "variants": ("full", "vocab_ce", "4logit_flat", "gold_only"),
    },
    "06B": {
        "model": "Qwen/Qwen3-0.6B",
        "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
        "parent_run": 74,
        "parent_glob": "wave17_6_06b_loc_runs/Run74_V39_Sem1Tok_Loc08_NoFormatNoSwap_PW09_PWeight05_06B_s42.ipynb",
        "variants": ("full", "vocab_ce", "gold_only"),
    },
}

VARIANTS = {
    "full": (
        "Loc08",
        "Full Model (Loc08)",
        "4logit",
        "Full Model: loss phân cấp 4-logit (pw=0.9, p_w=0.5) + định vị span (K=1660, λ_loc=0.8) + Lockstep Sym-TTA (tự xuất thêm Original-order decoding).",
    ),
    "vocab_ce": (
        "Loc08VocabCE",
        "Vocab CE",
        "vocab_ce",
        "Ablation Full-vocabulary CE tại bốn vị trí nhãn, giữ nguyên Loc08 (K=1660, λ_loc=0.8).",
    ),
    "4logit_flat": (
        "Loc08Flat4CE",
        "Flat 4-Logit CE",
        "4logit_flat",
        "Ablation Flat 4-label CE trên bốn logits nhãn (không trọng số phân cấp), giữ nguyên Loc08 (K=1660, λ_loc=0.8).",
    ),
    "gold_only": (
        "GoldOnlyClean",
        "w/o Span Localization (Gold-Only Clean)",
        "4logit",
        "Ablation bỏ đầu định vị span và toàn bộ dữ liệu teacher (K=0, λ_loc=0.0), giữ nguyên loss phân cấp (pw=0.9, p_w=0.5).",
    ),
}

SEED_WAVES = [
    (22, 7, 104, "wave22_seed7_11_runs"),
    (23, 999, 115, "wave23_seed999_11_runs"),
]


def make_seed_run(
    out: Path,
    wave: int,
    run: int,
    seed: int,
    short: str,
    spec: dict,
    variant_key: str,
    seen_outputs: set[str],
) -> str:
    parent = BEST / spec["parent_glob"]
    if not parent.is_file():
        raise FileNotFoundError(f"Missing parent notebook: {parent}")
    raw = parent.read_bytes()
    nb = json.loads(raw)
    cells = nb["cells"]
    settings = source(cells[2])
    ref = literal_settings(settings)

    model = spec["model"]
    revision = spec["revision"]
    parent_run = spec["parent_run"]

    expected = {
        "STUDENT_MODEL": model,
        "MODEL_REVISION": revision,
        "SEED": 42,
        "LABEL_ENCODING": "1token_semantic",
        "ENABLE_TRAIN_SWAP": False,
        "ENABLE_SYM_TTA": True,
        "LABEL_DECISION_WEIGHT": 3.0,
        "FORMAT_TOKEN_WEIGHT": 0.0,
        "EVIDENCE_LOSS_WEIGHT": 0.0,
        "ENABLE_K5_GATING": False,
        "ENABLE_SOUP": False,
        "LABEL_SMOOTHING": 0.0,
        "DATASET_PATH": f"/kaggle/input/datasets/{GOLD}",
        "TEACHER_FULL_PATH": TEACHER_PATH,
        "EVIDENCE_SELECTION_MODE": "dynamic",
        "EVIDENCE_PAIRS": 1660,
        "SELECTION_SEED": 42,
        "NUM_GPUS": 2,
        "QUANT_4BIT": True,
        "RUN_TEST": True,
        "PREPARE_ONLY": False,
        "DECISION_LOSS_MODE": "4logit",
    }
    for key, value in expected.items():
        if ref.get(key) != value:
            raise ValueError(f"Parent Run{parent_run} unexpected {key}: {ref.get(key)!r}")
    loss, loc, train = ref["DECISION_LOSS"], ref["LOCALIZATION"], ref["TRAIN"]
    if (
        loss["presence_pos_weight"],
        loss["presence_weight"],
        loc["lambda_loc"],
        loc["drop_trailing_text"],
        train["epochs"]["rationale"],
        train["learning_rate"],
        train["batch_size"],
        train["gradient_accumulation"],
    ) != (0.9, 0.5, 0.8, True, 3, 2e-4, 1, 4):
        raise ValueError(f"Parent Run{parent_run} unexpected loss or training setup")

    family, name, loss_mode, description = VARIANTS[variant_key]
    gold_only = variant_key == "gold_only"
    model_name = model.split("/")[-1]
    title = f"Run{run} — {model_name} · {name} · seed {seed}"
    tag = f"w{wave}_r{run}_{family.lower()}_nofmt_noswap_pw09_p05_{short.lower()}_s{seed}"
    output_dir = f"/kaggle/working/best_student_{tag}"
    if output_dir in seen_outputs:
        raise ValueError(f"Duplicate OUTPUT_DIR: {output_dir}")
    seen_outputs.add(output_dir)

    changes: dict = {
        "SEED": seed,
        "OUTPUT_DIR": output_dir,
        "DECISION_LOSS_MODE": loss_mode,
    }
    inputs = f"`{GOLD}`"
    if gold_only:
        changes.update(EVIDENCE_PAIRS=0, LOCALIZATION={"lambda_loc": 0.0}, TEACHER_FULL_PATH="")
        settings = "\n".join(
            line.partition("#")[0].rstrip()
            if line.startswith((
                "ENABLE_K5_GATING =",
                "EVIDENCE_SELECTION_MODE =",
                "SELECTION_SEED =",
                "EVIDENCE_LOSS_MODE =",
            ))
            else line
            for line in settings.split("\n")
        )
        settings = settings.replace(
            'TEACHER_CONDITION = "gold"',
            "# Gold-Only giữ cấu hình chung của Main. K=0 nên không đọc teacher hay chọn span.\n"
            'TEACHER_CONDITION = "gold"',
        )
        settings = settings.replace(
            "if not _Path(TEACHER_FULL_PATH).is_file():",
            "if TEACHER_FULL_PATH and not _Path(TEACHER_FULL_PATH).is_file():",
        )
        if "if TEACHER_FULL_PATH and not _Path(TEACHER_FULL_PATH).is_file():" not in settings:
            raise ValueError(f"Run{run}: missing guard for disabled teacher lookup")
        detail = "K=0, λ_loc=0.0. Loss phân cấp dùng pw=0.9 và p_w=0.5 (không cần gắn Teacher dataset)."
    else:
        inputs += f" và `{TEACHER}` (raw)"
        if variant_key == "full":
            detail = "K=1660 (SELECTION_SEED=42), λ_loc=0.8. Loss phân cấp dùng pw=0.9 và p_w=0.5."
        else:
            detail = "K=1660 (SELECTION_SEED=42), λ_loc=0.8. CE không dùng pw và p_w dù settings giữ giá trị của Main."

    settings = replace_settings(settings, changes, title)
    parsed = literal_settings(settings)
    if parsed != {**ref, **changes}:
        raise ValueError(f"Run{run} unexpected settings drift")
    if parsed["SELECTION_SEED"] != 42:
        raise ValueError(f"Run{run} SELECTION_SEED drifted: {parsed['SELECTION_SEED']!r}")
    if parsed["SEED"] != seed:
        raise ValueError(f"Run{run} SEED mismatch: {parsed['SEED']!r}")

    cells[2]["source"] = settings.splitlines(keepends=True)
    cells[0]["source"] = (
        f"# {title}\n\n"
        f"Mở rộng seed mới (`SEED={seed}`, giữ nguyên `SELECTION_SEED=42`) từ mẫu gốc **Run{parent_run}**. "
        f"{description} {detail}\n\n"
        "3.320 cặp train, 3 epoch, LR LoRA 2e-4, batch hiệu dụng 8. "
        "Chỉ sinh nhãn `First / Second / Same / Missing`. LDW=3, EW=FTW=0, TrainSwap OFF, Sym-TTA ON. "
        "Chọn checkpoint trên Val, báo cáo Test ở checkpoint đã chọn.\n\n"
        f"Bật **GPU T4×2 + Internet**, gắn {inputs}, rồi **Run All**.\n"
    ).splitlines(keepends=True)

    for idx, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
            compile(source(cell), f"Run{run}:cell{idx}", "exec")

    hashes = captured_sources(nb, run)
    parent_hashes = nb["metadata"]["sudo_experiment"]["shared_source_hashes"]
    if hashes != {**parent_hashes, "settings": hashes["settings"]}:
        raise ValueError(f"Run{run} worker differs from parent Run{parent_run} outside settings")

    nb["metadata"]["sudo_experiment"] = {
        "version": "3.9",
        "report_family": f"{model} {name}",
        "batch": f"wave{wave}",
        "variant": "v39-" + tag.replace("_", "-"),
        "platform": "kaggle_2xT4",
        "parent": str(parent.relative_to(ROOT)),
        "parent_sha256": hashlib.sha256(raw).hexdigest(),
        "runtime_reference_run": parent_run,
        "model": model,
        "model_revision": revision,
        "seed": seed,
        "ablation": family,
        "train_swap": False,
        "decision_loss_mode": loss_mode,
        "presence_pos_weight": 0.9,
        "presence_weight": 0.5,
        "localization": changes.get("LOCALIZATION", loc),
        "evidence_pairs": 0 if gold_only else 1660,
        "output_dir": output_dir,
        "shared_source_hashes": hashes,
    }

    filename = f"Run{run}_V39_Sem1Tok_{family}_NoFormatNoSwap_PW09_PWeight05_{short}_s{seed}.ipynb"
    (out / filename).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"W{wave} Run{run:3d} ← Run{parent_run}  {short:10s}  {variant_key:11s}  s{seed:<4d}  {output_dir}")
    dataset_col = "Gold" if gold_only else "Gold + teacher"
    return f"| [Run{run}]({filename}) | `{model_name}` | {name} | {seed} | {dataset_col} |\n"


def build() -> None:
    seen_outputs: set[str] = set()
    for wave, seed, first_run, folder_name in SEED_WAVES:
        out = BEST / folder_name
        out.mkdir(parents=True, exist_ok=True)
        for old_nb in out.glob("Run*.ipynb"):
            old_nb.unlink()

        rows: list[str] = []
        run_id = first_run
        for short, spec in BACKBONES.items():
            for variant_key in spec["variants"]:
                rows.append(
                    make_seed_run(out, wave, run_id, seed, short, spec, variant_key, seen_outputs)
                )
                run_id += 1

        last_run = run_id - 1
        (out / "README.md").write_text(
            f"# Wave {wave} — Seed {seed} (`Run{first_run}–{last_run}`, 11 Notebooks)\n\n"
            f"Mở rộng đầy đủ toàn bộ các cấu hình huấn luyện trong bảng kết quả paper (Bảng IV, V, VI + Llama Flat 4-Logit CE) "
            f"sang **seed mới `{seed}`** (giữ nguyên `SELECTION_SEED = 42`, `pw = 0.9`, `p_w = 0.5`, khớp 1–1 với 3 seed cũ `42, 123, 2026`).\n\n"
            "- **Qwen3-1.7B (4 runs):** `Full Model`, `Vocab CE`, `Flat 4-Logit CE`, `w/o Span Localization`.\n"
            "- **Llama-3.2-1B-Instruct (4 runs):** `Full Model`, `Vocab CE`, `Flat 4-Logit CE`, `w/o Span Localization`.\n"
            "- **Qwen3-0.6B (3 runs):** `Full Model`, `Vocab CE`, `w/o Span Localization`.\n"
            "- *Lưu ý:* `Original-order decoding` được tự tính trong từng notebook `Full Model` nên không cần train riêng.\n\n"
            "| Notebook | Backbone | Cấu hình | Seed | Dữ liệu Kaggle |\n"
            "|---|---|---|---:|---|\n"
            + "".join(rows)
            + "\n## Cách chạy trên Kaggle\n"
            f"- Bật **GPU T4×2 + Internet**, bấm **Run All**.\n"
            f"- 8 notebook có `Loc08` gắn cả 2 dataset: `{GOLD}` và `{TEACHER}` (bản raw).\n"
            f"- 3 notebook `GoldOnlyClean` (`w/o Span Localization`) chỉ cần gắn `{GOLD}`.\n"
            "- Mỗi notebook tự chạy DDP với `OUTPUT_DIR` riêng.\n",
            encoding="utf-8",
        )
        print(f"Wrote {out / 'README.md'} ({len(rows)} notebooks)\n")


if __name__ == "__main__":
    build()
