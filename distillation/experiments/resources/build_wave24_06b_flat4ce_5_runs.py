"""Build Wave 24 (5 notebooks): Qwen3-0.6B Flat 4-Logit CE across all 5 seeds (Run126-130).

Fills the sole remaining blank row in Table VI and Appendix C (`Qwen3-0.6B · Flat 4-label CE`,
w_pres = w_+ = 1, Loc08, K=1660, λ_loc=0.8) across all five seeds (42, 123, 2026, 7, 999),
cloned 1-to-1 from each seed's matched Qwen3-0.6B Full Model parent (`Run74, 75, 76, 112, 123`).

Only the settings cell, header markdown, and `sudo_experiment` metadata change. No GPU work.
"""
from __future__ import annotations

import hashlib
import json

from build_wave6_2_runs import BEST, ROOT, literal_settings, source
from build_wave9_6_ablation_runs import captured_sources
from build_wave10_6_runs import replace_settings
from build_wave19_20_ablations import FAMILIES, GOLD, TEACHER, TEACHER_PATH

WAVE = 24
MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
SHORT = "06B"
MODE = "4logit_flat"

# (run_id, matched_main_run_id, seed)
SPECS = (
    (126, 74, 42),
    (127, 75, 123),
    (128, 76, 2026),
    (129, 112, 7),
    (130, 123, 999),
)


def make_wave24_run(out, run: int, main: int, seed: int, seen_outputs: set[str]) -> str:
    matches = list(BEST.glob(f"wave*/Run{main}_*_Loc08_NoFormatNoSwap_*_{SHORT}_s{seed}.ipynb"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected 1 parent notebook for Run{main} s{seed}, found {matches}")
    parent = matches[0]
    raw = parent.read_bytes()
    nb = json.loads(raw)
    cells = nb["cells"]
    settings = source(cells[2])
    ref = literal_settings(settings)

    expected = {
        "STUDENT_MODEL": MODEL,
        "MODEL_REVISION": REVISION,
        "SEED": seed,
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
            raise ValueError(f"Parent Run{main} unexpected {key}: {ref.get(key)!r}")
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
        raise ValueError(f"Parent Run{main} unexpected loss or training setup")

    family, name, description = FAMILIES[MODE]
    model_name = MODEL.split("/")[-1]
    title = f"Run{run} — {model_name} · {name} · seed {seed}"
    tag = f"w{WAVE}_r{run}_{family.lower()}_nofmt_noswap_pw09_p05_{SHORT.lower()}_s{seed}"
    output_dir = f"/kaggle/working/best_student_{tag}"
    if output_dir in seen_outputs:
        raise ValueError(f"Duplicate OUTPUT_DIR: {output_dir}")
    seen_outputs.add(output_dir)

    changes = {
        "OUTPUT_DIR": output_dir,
        "DECISION_LOSS_MODE": MODE,
    }
    settings = replace_settings(settings, changes, title)
    parsed = literal_settings(settings)
    if parsed != {**ref, **changes}:
        raise ValueError(f"Run{run} unexpected settings drift")
    if parsed["SELECTION_SEED"] != 42 or parsed["SEED"] != seed or parsed["DECISION_LOSS_MODE"] != MODE:
        raise ValueError(f"Run{run} critical settings check failed")

    cells[2]["source"] = settings.splitlines(keepends=True)
    cells[0]["source"] = (
        f"# {title}\n\n"
        f"Đối chiếu trực tiếp với **Run{main}** cùng seed (`SEED={seed}`, giữ nguyên `SELECTION_SEED=42`). "
        f"{description} K=1660, λ_loc=0.8. CE phẳng 4 nhãn bỏ trọng số phân cấp `pw` và `p_w` "
        "(tương đương `w_pres=w_+=1`) dù settings giữ giá trị mặc định của Main.\n\n"
        "3.320 cặp train, 3 epoch, LR LoRA 2e-4, batch hiệu dụng 8. "
        "Chỉ sinh nhãn `First / Second / Same / Missing`. LDW=3, EW=FTW=0, TrainSwap OFF, Sym-TTA ON. "
        "Chọn checkpoint trên Val, báo cáo Test ở checkpoint đã chọn.\n\n"
        f"Bật **GPU T4×2 + Internet**, gắn `{GOLD}` và `{TEACHER}` (raw), rồi **Run All**.\n"
    ).splitlines(keepends=True)

    full_code = []
    for idx, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
            code_src = source(cell)
            compile(code_src, f"Run{run}:cell{idx}", "exec")
            full_code.append(code_src)
    if "'4logit_flat'" not in "\n".join(full_code) and '"4logit_flat"' not in "\n".join(full_code):
        raise ValueError(f"Run{run} missing 4logit_flat runtime support")

    hashes = captured_sources(nb, run)
    parent_hashes = nb["metadata"]["sudo_experiment"]["shared_source_hashes"]
    if hashes != {**parent_hashes, "settings": hashes["settings"]}:
        raise ValueError(f"Run{run} worker differs from parent Run{main} outside settings")

    nb["metadata"]["sudo_experiment"] = {
        "version": "3.9",
        "report_family": f"{MODEL} {name}",
        "batch": f"wave{WAVE}",
        "variant": "v39-" + tag.replace("_", "-"),
        "platform": "kaggle_2xT4",
        "parent": str(parent.relative_to(ROOT)),
        "parent_sha256": hashlib.sha256(raw).hexdigest(),
        "runtime_reference_run": main,
        "model": MODEL,
        "model_revision": REVISION,
        "seed": seed,
        "ablation": family,
        "train_swap": False,
        "decision_loss_mode": MODE,
        "presence_pos_weight": 0.9,
        "presence_weight": 0.5,
        "localization": loc,
        "evidence_pairs": 1660,
        "output_dir": output_dir,
        "shared_source_hashes": hashes,
    }

    filename = f"Run{run}_V39_Sem1Tok_{family}_NoFormatNoSwap_PW09_PWeight05_{SHORT}_s{seed}.ipynb"
    (out / filename).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"W{WAVE} Run{run:3d} ← Run{main:<3d}  {SHORT:4s}  {MODE:11s}  s{seed:<4d}  {output_dir}")
    return f"| [Run{run}]({filename}) | `{model_name}` | {name} | {seed} | Run{main} | Gold + teacher |\n"


def build() -> None:
    out = BEST / "wave24_06b_flat4ce_5_runs"
    out.mkdir(parents=True, exist_ok=True)
    for old_nb in out.glob("Run*.ipynb"):
        old_nb.unlink()

    seen_outputs: set[str] = set()
    rows = [make_wave24_run(out, run, main, seed, seen_outputs) for run, main, seed in SPECS]

    (out / "README.md").write_text(
        f"# Wave {WAVE} — Qwen3-0.6B Flat 4-Logit CE (`Run126–130`, 5 Notebooks)\n\n"
        f"Hoàn thiện **ô duy nhất còn trống** trong Bảng VI và Phụ lục C (`{MODEL}`, rev `{REVISION}`, "
        "`DECISION_LOSS_MODE = '4logit_flat'`, tương đương `w_pres = w_+ = 1`) trên đủ **5 seeds** "
        "(`42, 123, 2026, 7, 999`), sao chép 1–1 từ notebook Main cùng seed (`Run74, 75, 76, 112, 123`).\n\n"
        "Giữ nguyên prompt, nhãn đơn token, `K=1660` (`SELECTION_SEED=42`), `λ_loc=0.8`, `LDW=3.0`, "
        "`EW=FTW=0.0`, TrainSwap OFF, Sym-TTA ON. Chạy xong 5 run này đạt tròn **60/60 runs huấn luyện** đối xứng "
        "cả 3 mô hình nền × 4 cấu hình huấn luyện × 5 seeds (dòng thứ 5 `Original-order decoding` được tự tính trong `Full Model`).\n\n"
        "| Notebook | Backbone | Cấu hình | Seed | Main cùng seed | Dữ liệu Kaggle |\n"
        "|---|---|---|---:|---|---|\n"
        + "".join(rows)
        + "\n## Cách chạy trên Kaggle\n"
        f"- Gắn cả 2 dataset `{GOLD}` và `{TEACHER}` (bản raw) cho cả 5 notebook.\n"
        "- Bật **GPU T4×2 + Internet**, chọn **Run All**.\n"
        "- Mỗi notebook tự chạy DDP với `OUTPUT_DIR` riêng.\n",
        encoding="utf-8",
    )
    print(f"Wrote {out / 'README.md'} ({len(rows)} notebooks)")


if __name__ == "__main__":
    build()
