"""Build Wave 21 (6 notebooks):
- Run98-100: Llama-3.2-1B-Instruct Flat 4-Logit CE (cloned from Wave 18 Run83-85)
- Run101-103: Qwen3-1.7B Loc08 PW1.0 PWeight0.5 (cloned from Wave 15 Run65-67; P1 #2 single-weight control)

Only the settings cell, header markdown, and `sudo_experiment` metadata change. No GPU work.
"""
from __future__ import annotations

import hashlib
import json

from build_wave6_2_runs import BEST, ROOT, literal_settings, source
from build_wave9_6_ablation_runs import captured_sources
from build_wave10_6_runs import replace_settings
from build_wave19_20_ablations import FAMILIES, GOLD, SEEDS, TEACHER, TEACHER_PATH, make_run

WAVE = 21
LLAMA_MODEL = "unsloth/Llama-3.2-1B-Instruct"
LLAMA_REV = "5a8abab4a5d6f164389b1079fb721cfab8d7126c"
QWEN17_MODEL = "Qwen/Qwen3-1.7B"
QWEN17_REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


def make_pw10_run(out, wave, run, main, seed, model, revision, short):
    parent, = BEST.glob(f"wave*/Run{main}_*_Loc08_NoFormatNoSwap_*_s{seed}.ipynb")
    raw = parent.read_bytes()
    nb = json.loads(raw)
    cells = nb["cells"]
    settings = source(cells[2])
    ref = literal_settings(settings)
    expected = {
        "STUDENT_MODEL": model, "MODEL_REVISION": revision, "SEED": seed,
        "LABEL_ENCODING": "1token_semantic", "ENABLE_TRAIN_SWAP": False, "ENABLE_SYM_TTA": True,
        "LABEL_DECISION_WEIGHT": 3.0, "FORMAT_TOKEN_WEIGHT": 0.0, "EVIDENCE_LOSS_WEIGHT": 0.0,
        "ENABLE_K5_GATING": False, "ENABLE_SOUP": False, "LABEL_SMOOTHING": 0.0,
        "DATASET_PATH": f"/kaggle/input/datasets/{GOLD}", "TEACHER_FULL_PATH": TEACHER_PATH,
        "EVIDENCE_SELECTION_MODE": "dynamic", "EVIDENCE_PAIRS": 1660, "SELECTION_SEED": 42,
        "NUM_GPUS": 2, "QUANT_4BIT": True, "RUN_TEST": True, "PREPARE_ONLY": False,
        "DECISION_LOSS_MODE": "4logit",
    }
    for key, value in expected.items():
        if ref.get(key) != value:
            raise ValueError(f"Run{main} unexpected {key}: {ref.get(key)!r}")
    loss, loc, train = ref["DECISION_LOSS"], ref["LOCALIZATION"], ref["TRAIN"]
    if (loss["presence_pos_weight"], loss["presence_weight"], loc["lambda_loc"],
            loc["drop_trailing_text"], train["epochs"]["rationale"], train["learning_rate"],
            train["batch_size"], train["gradient_accumulation"]) != (0.9, 0.5, 0.8, True, 3, 2e-4, 1, 4):
        raise ValueError(f"Run{main} unexpected loss or training setup")

    new_loss = {**loss, "presence_pos_weight": 1.0}
    title = f"Run{run} — {model.split('/')[-1]} · Loc08 PW1.0 (w_pres=0.5 only) · seed {seed}"
    tag = f"w{wave}_r{run}_loc08_nofmt_noswap_pw10_p05_{short.lower()}_s{seed}"
    changes = {
        "OUTPUT_DIR": f"/kaggle/working/best_student_{tag}",
        "DECISION_LOSS": new_loss,
    }
    settings = replace_settings(settings, changes, title)
    if literal_settings(settings) != {**ref, **changes}:
        raise ValueError(f"Run{run} unexpected settings drift")
    cells[2]["source"] = settings.splitlines(keepends=True)
    cells[0]["source"] = (
        f"# {title}\n\n"
        f"Đối chiếu với **Run{main}** cùng seed. Bỏ trọng số dương `0.9` (`presence_pos_weight=1.0`, "
        "chỉ giữ đúng 1 trọng số `w_pres=0.5`), giữ nguyên Loc08 (`K=1660`, `λ_loc=0.8`).\n\n"
        "3.320 cặp train, 3 epoch, LR LoRA 2e-4, batch hiệu dụng 8. "
        "Chỉ sinh nhãn `First / Second / Same / Missing`. LDW=3, EW=FTW=0, TrainSwap OFF, Sym-TTA ON. "
        "Chọn checkpoint trên Val, báo cáo Test ở checkpoint đã chọn.\n\n"
        f"Bật **GPU T4×2 + Internet**, gắn `{GOLD}` và `{TEACHER}` (raw), rồi **Run All**.\n"
    ).splitlines(keepends=True)

    hashes = captured_sources(nb, run)
    parent_hashes = nb["metadata"]["sudo_experiment"]["shared_source_hashes"]
    if hashes != {**parent_hashes, "settings": hashes["settings"]}:
        raise ValueError(f"Run{run} worker differs from Run{main} outside settings")

    nb["metadata"]["sudo_experiment"] = {
        "version": "3.9", "report_family": f"{model} Loc08 PW1.0", "batch": f"wave{wave}",
        "variant": "v39-" + tag.replace("_", "-"), "platform": "kaggle_2xT4",
        "parent": str(parent.relative_to(ROOT)), "parent_sha256": hashlib.sha256(raw).hexdigest(),
        "runtime_reference_run": main, "model": model, "model_revision": revision, "seed": seed,
        "ablation": "Loc08PW10", "train_swap": False, "decision_loss_mode": "4logit",
        "presence_pos_weight": 1.0, "presence_weight": 0.5,
        "localization": loc, "evidence_pairs": 1660,
        "output_dir": changes["OUTPUT_DIR"], "shared_source_hashes": hashes,
    }
    filename = f"Run{run}_V39_Sem1Tok_Loc08_NoFormatNoSwap_PW10_PWeight05_{short}_s{seed}.ipynb"
    (out / filename).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Run{run} ← Run{main}  pw1.0/p0.5    {changes['OUTPUT_DIR']}")
    return f"| [Run{run}]({filename}) | Qwen3-1.7B · Loc08 PW1.0 (`w_pres=0.5`) | {seed} | Run{main} | Gold + teacher |\n"


def build_wave21():
    out = BEST / "wave21_3_llama_flat4ce_runs"
    out.mkdir(exist_ok=True)
    rows = []
    # Part 1 (P0.1): 3 Llama-3.2-1B-Instruct Flat 4-Logit CE runs (Run98-100)
    for offset, seed in enumerate(SEEDS):
        rows.append(
            make_run(
                out=out, wave=WAVE, run=98 + offset, main=83 + offset, seed=seed,
                model=LLAMA_MODEL, revision=LLAMA_REV, short="Llama32_1B", mode="4logit_flat",
            )
        )
    # Part 2 (P1 #2): 3 Qwen3-1.7B Loc08 PW1.0 runs (Run101-103)
    for offset, seed in enumerate(SEEDS):
        rows.append(
            make_pw10_run(
                out=out, wave=WAVE, run=101 + offset, main=65 + offset, seed=seed,
                model=QWEN17_MODEL, revision=QWEN17_REV, short="17B",
            )
        )

    (out / "README.md").write_text(
        f"# Wave {WAVE} — 6 Notebooks (Llama Flat 4-Logit CE + Qwen3-1.7B Loc08 PW1.0)\n\n"
        f"- **Run98–100 (P0.1):** `{LLAMA_MODEL}` (rev `{LLAMA_REV}`) — `{FAMILIES['4logit_flat'][1]}` "
        "(khép kín bảng Ablation trên Llama, đối chiếu trực tiếp Main `Run83–85` và Vocab CE `Run92–94`).\n"
        f"- **Run101–103 (P1 #2):** `{QWEN17_MODEL}` (rev `{QWEN17_REV}`) — `Loc08 PW1.0` "
        "(`presence_pos_weight=1.0`, chỉ còn đúng 1 trọng số `w_pres=0.5`, đối chiếu trực tiếp Main `Run65–67`).\n\n"
        "Cả 6 notebook đều giữ nguyên prompt, nhãn đơn token, `K=1660`, `λ_loc=0.8`, TrainSwap OFF, Sym-TTA ON, EW=FTW=0.\n\n"
        "| Notebook | Thí nghiệm | Seed | Main | Dữ liệu Kaggle |\n|---|---|---:|---|---|\n"
        + "".join(rows)
        + f"\nGắn cả 2 dataset `{GOLD}` và `{TEACHER}` (bản raw) cho cả 6 notebook. "
        "Bật **GPU T4×2 + Internet**, chọn **Run All**. Mỗi notebook tự chạy DDP với thư mục đầu ra riêng.\n",
        encoding="utf-8",
    )
    print(f"Wrote 6 notebooks + README to {out}")


if __name__ == "__main__":
    build_wave21()
