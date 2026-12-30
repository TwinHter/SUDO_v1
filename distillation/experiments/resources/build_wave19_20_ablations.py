"""Build matched V3.9 ablations from each seed's original Main notebook.

Only the settings cell, introduction and experiment metadata change. No GPU work.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from build_wave6_2_runs import BEST, ROOT, literal_settings, source
from build_wave9_6_ablation_runs import captured_sources
from build_wave10_6_runs import replace_settings

SEEDS = (42, 123, 2026)
GOLD = "nhphuoc/data-training"
TEACHER = "nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126"
TEACHER_PATH = f"/kaggle/input/datasets/{TEACHER}/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl"
FAMILIES = {
    "4logit_flat": ("Loc08Flat4CE", "Flat 4-Logit CE", "CE trên bốn logits nhãn, giữ nguyên Loc08."),
    "vocab_ce": ("Loc08VocabCE", "Vocab CE", "CE trên toàn bộ từ vựng tại bốn vị trí nhãn, giữ nguyên Loc08."),
    "4logit": ("GoldOnlyClean", "Gold-Only Clean", "Giữ loss phân cấp, bỏ head định vị span và toàn bộ dữ liệu teacher."),
}


def make_run(out, wave, run, main, seed, model, revision, short, mode):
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

    family, name, description = FAMILIES[mode]
    gold_only = mode == "4logit"
    title = f"Run{run} — {model.split('/')[-1]} · {name} · seed {seed}"
    tag = f"w{wave}_r{run}_{family.lower()}_nofmt_noswap_pw09_p05_{short.lower()}_s{seed}"
    changes = {"OUTPUT_DIR": f"/kaggle/working/best_student_{tag}", "DECISION_LOSS_MODE": mode}
    inputs = f"`{GOLD}`"
    if gold_only:
        changes.update(EVIDENCE_PAIRS=0, LOCALIZATION={"lambda_loc": 0.0}, TEACHER_FULL_PATH="")
        # Drop inherited Main comments about using GPT0611 and selecting spans.
        settings = "\n".join(
            line.partition("#")[0].rstrip() if line.startswith((
                "ENABLE_K5_GATING =", "EVIDENCE_SELECTION_MODE =", "SELECTION_SEED =", "EVIDENCE_LOSS_MODE =",
            )) else line
            for line in settings.split("\n")
        )
        settings = settings.replace('TEACHER_CONDITION = "gold"',
                                    '# Gold-Only giữ cấu hình chung của Main. K=0 nên không đọc teacher hay chọn span.\n'
                                    'TEACHER_CONDITION = "gold"')
        settings = settings.replace("if not _Path(TEACHER_FULL_PATH).is_file():",
                                    "if TEACHER_FULL_PATH and not _Path(TEACHER_FULL_PATH).is_file():")
        if "if TEACHER_FULL_PATH and not _Path(TEACHER_FULL_PATH).is_file():" not in settings:
            raise ValueError("Missing guard for disabled teacher lookup")
        detail = "K=0, λ_loc=0. Loss phân cấp dùng pw=0.9 và p_w=0.5."
    else:
        inputs += f" và `{TEACHER}` (raw)"
        detail = "K=1660, λ_loc=0.8. CE không dùng pw và p_w dù settings giữ giá trị của Main."
    settings = replace_settings(settings, changes, title)
    if literal_settings(settings) != {**ref, **changes}:
        raise ValueError(f"Run{run} unexpected settings drift")
    cells[2]["source"] = settings.splitlines(keepends=True)
    cells[0]["source"] = (
        f"# {title}\n\nĐối chiếu với **Run{main}** cùng seed. {description} {detail}\n\n"
        "3.320 cặp train, 3 epoch, LR LoRA 2e-4, batch hiệu dụng 8. "
        "Chỉ sinh nhãn `First / Second / Same / Missing`. LDW=3, EW=FTW=0, TrainSwap OFF, Sym-TTA ON. "
        "Chọn checkpoint trên Val, báo cáo Test ở checkpoint đã chọn.\n\n"
        f"Bật **GPU T4×2 + Internet**, gắn {inputs}, rồi **Run All**.\n"
    ).splitlines(keepends=True)
    hashes = captured_sources(nb, run)
    parent_hashes = nb["metadata"]["sudo_experiment"]["shared_source_hashes"]
    if hashes != {**parent_hashes, "settings": hashes["settings"]}:
        raise ValueError(f"Run{run} worker differs from Run{main} outside settings")
    nb["metadata"]["sudo_experiment"] = {
        "version": "3.9", "report_family": f"{model} {name}", "batch": f"wave{wave}",
        "variant": "v39-" + tag.replace("_", "-"), "platform": "kaggle_2xT4",
        "parent": str(parent.relative_to(ROOT)), "parent_sha256": hashlib.sha256(raw).hexdigest(),
        "runtime_reference_run": main, "model": model, "model_revision": revision, "seed": seed,
        "ablation": family, "train_swap": False, "decision_loss_mode": mode,
        "localization": changes.get("LOCALIZATION", loc), "evidence_pairs": 0 if gold_only else 1660,
        "output_dir": changes["OUTPUT_DIR"], "shared_source_hashes": hashes,
    }
    filename = f"Run{run}_V39_Sem1Tok_{family}_NoFormatNoSwap_PW09_PWeight05_{short}_s{seed}.ipynb"
    (out / filename).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Run{run} ← Run{main}  {mode:12}  {changes['OUTPUT_DIR']}")
    return f"| [Run{run}]({filename}) | {name} | {seed} | Run{main} | {'Gold' if gold_only else 'Gold + teacher'} |\n"


def build_wave(wave, first, main, model, revision, short, ce):
    out = BEST / f"wave{wave}_6_{short.lower()}_abl_runs"
    out.mkdir(exist_ok=True)
    rows = []
    for mode in (ce, "4logit"):
        for offset, seed in enumerate(SEEDS):
            rows.append(make_run(out, wave, first + len(rows), main + offset, seed, model, revision, short, mode))
    (out / "README.md").write_text(
        f"# Wave {wave} — {model}\n\n"
        f"Revision `{revision}`. So sánh từng run với Main cùng seed trên Test Macro F1. "
        "Chọn checkpoint bằng Val. Giữ prompt, nhãn một token, TrainSwap OFF, Sym-TTA ON, EW=FTW=0.\n\n"
        "| Notebook | Thí nghiệm | Seed | Main | Dữ liệu Kaggle |\n|---|---|---:|---|---|\n"
        + "".join(rows) +
        f"\n- **{FAMILIES[ce][1]}** — {FAMILIES[ce][2]} K=1660, λ_loc=0.8. CE bỏ trọng số pw và p_w.\n"
        f"- **Gold-Only Clean** — {FAMILIES['4logit'][2]} K=0, λ_loc=0, pw=0.9, p_w=0.5.\n\n"
        f"Gắn `{GOLD}` cho cả sáu notebook. Chỉ ba notebook CE cần thêm `{TEACHER}` bản raw. "
        "Bật **GPU T4×2 + Internet**, chọn **Run All**. Mỗi notebook tự chạy DDP với thư mục đầu ra riêng.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    build_wave(19, 86, 65, "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", "17B", "4logit_flat")
    build_wave(20, 92, 83, "unsloth/Llama-3.2-1B-Instruct", "5a8abab4a5d6f164389b1079fb721cfab8d7126c", "Llama32_1B", "vocab_ce")
