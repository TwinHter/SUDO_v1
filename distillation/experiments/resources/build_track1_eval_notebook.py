"""Build standalone Kaggle notebook for SUDO Track 1 (Eval-Only) Suite."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNTIME_PATH = HERE / "track1_eval_suite.py"
OUT_NB_PATH = HERE.parent / "evaluation" / "SUDO_Track1_Eval_Suite.ipynb"


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def code_cell(code: str) -> dict:
    lines = code.strip("\n").splitlines()
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + ("\n" if i < len(lines) - 1 else "") for i, line in enumerate(lines)],
    }


def build_notebook() -> Path:
    runtime_src = RUNTIME_PATH.read_text(encoding="utf-8")

    cells = [
        md_cell(
            """# SUDO Track 1 — Eval-Only & Inference-Time Suite (Zero Retraining, Val-Only Default)

Chạy trọn bộ **4 thí nghiệm Nhóm 1 (thuần reviews-only)** trực tiếp trên 10 checkpoint đã huấn luyện (`Qwen/Qwen3-1.7B` NF4 QLoRA) trong dataset Kaggle `nguyentwinhter/track_1_data` trên **2×T4 FP16** (tự động cache từng model nên có thể dừng/chạy tiếp an toàn).

> **Chế độ mặc định (`EVAL_TEST = False`):** Chỉ trích xuất và đánh giá trên **Validation (`420` cặp / `42` reviewers)** kèm kiểm định **5-Fold Reviewer-Grouped Out-of-Fold CV** và **5,000× Paired Reviewer-Clustered Bootstrap** để chống rò rỉ dữ liệu Test. Chỉ bật `EVAL_TEST = True` đúng 1 lần khi chốt báo cáo cuối cùng.

1. **Stage 0 — Trích xuất xác suất 2 chiều `(R1, R2)` & `(R2, R1)`**:
   - Track A (`v31_lf`, `v31_rat`, `v33_4ch`, `v33_ord`, `v31_ord`, `v34_rag2`): KV-cached BPE-exact conditional log-probs `[4, 4]`.
   - Track B (`v9_b2`, `v81_a1`, `v91_ord`, `v8_a1`): single-forward logits `[4, 4]`, branch logits (`cls`/`verb`), `coral_score`, và Null-Sink `null_mass`.
2. **Exp #1 — Order-Equivariant Inference (`Symmetric R1 ↔ R2 TTA`)**: đo tỷ lệ mâu thuẫn khi đảo thứ tự review + hiệu quả trung bình xác suất tuyến tính (`TTA-Lin`) vs trung bình logit/hình học (`TTA-Geo`) + Reviewer-Clustered Paired Bootstrap 95% CI trên Val (`42` reviewers).
3. **Exp #2 — 1-DOF Temperature Scaling + Bayes Plug-in & Sửa ngưỡng 1D Rao–Kupper OOF (Strict 5-Fold Reviewer-Grouped OOF-CV trên Val)**:
   - **1-DOF Temperature Scaling + Bayes Plug-in (`Unsupervised` & `Fold-Gold-Prior`)** song song với **2-Param L2-Regularized Bayes Thresholding**.
   - **1D Rao–Kupper OOF Threshold Repair ($\delta \approx 1.08\text{–}1.15$)** cho `V9.1_Ordinal` (mở khóa `half_gap` bị kẹt ở `0.72`, kéo `cls_only` từ `0.5106 → ~0.6868+` OOF).
   - **Track B Branch Scale OOF Normalization** cho `V8.1` / `V9` / `V9.1`.
4. **Exp #3 — Cross-Family Probability & Logit Ensembles (`Track A + Track B`)**: so sánh Hard Vote vs Soft Avg vs `TTA-Geo` Logit Avg vs `TTA-Geo + OOF Bayes Plug-in` vs `5-Fold OOF Track A/B Weighting` (gồm cả bản `Ens_All_Core_RK_Repaired`).
5. **Exp #4 — On-Demand RA-IT (`Xie et al., COLING 2025`) trên `V3.4_RAG2`**: so sánh `0-shot`, `1-shot`, `2-shot` và Similarity-Gated RA-IT qua 5-Fold Reviewer OOF-CV.

> **Yêu cầu Kaggle**: Accelerator **GPU T4 x2**, **Internet = ON** (tải base `Qwen/Qwen3-1.7B` & `BAAI/bge-base-en-v1.5`), attach dataset **`nguyentwinhter/track_1_data`** (hoặc slug tương ứng bạn đặt)."""
        ),
        code_cell(
            """# Cell 1: Settings & Experiment Switches
INSTALL_DEPS = True

# Đường dẫn Kaggle (để None sẽ tự động rà soát trong /kaggle/input/ và thư mục local)
TRACK1_DATA_DIR = None   # Ví dụ: "/kaggle/input/track-1-data" hoặc "/kaggle/input/datasets/nguyentwinhter/track-1-data"
SUDO_DATA_DIR = None     # Tự dùng CSV trong track_1_data nếu đã gộp, hoặc fallback nhphuoc/data-training
OUTPUT_DIR = "/kaggle/working/sudo_track1_eval_suite"

BASE_MODEL = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
NUM_GPUS = 2

# Chế độ chống data leak: Mặc định False (chỉ chạy & chấm trên 420 cặp Validation; tiết kiệm 50% thời gian GPU).
# Chỉ đổi thành True ở lần chạy chốt báo cáo cuối cùng.
EVAL_TEST = False

# Danh sách 10 model cần trích xuất & đánh giá (~15-18 phút trên 2xT4 ở chế độ Val-only):
MODELS_TO_EVAL = [
    "v31_lf",    # Track A Label-First k900
    "v31_rat",   # Track A Rationale k1660
    "v33_4ch",   # Track A 4-ch localization
    "v34_rag2",  # Track A RAG-2 + Exp #4 RA-IT
    "v33_ord",   # Track A 4-ch + CORAL
    "v31_ord",   # Track A CORAL
    "v9_b2",     # Track B Privileged-Reader KD
    "v81_a1",    # Track B Null-Sink + Exp #2 branch repair
    "v91_ord",   # Track B CORAL KD + Exp #2 1D Rao-Kupper OOF repair
    "v8_a1",     # Track B Evidence Pool (so sánh vs V8.1)
]

# Bật / tắt từng thí nghiệm trong Nhóm 1
RUN_EXTRACT_PROBS = True      # Stage 0: trích xuất Val (+Test nếu EVAL_TEST=True) (Fwd+Swp) có cache trên đĩa
RUN_EXP1_SYMMETRY_TTA = True  # #1: Order-Equivariant Inference (Symmetric R1 <-> R2 TTA)
RUN_EXP2_BAYES_F1 = True      # #2: 5-Fold OOF 1-DOF Temp+Bayes Plug-in + 1D Rao-Kupper OOF + Branch repair
RUN_EXP3_ENSEMBLE = True      # #3: Track A + Track B Probability & Logit Ensembles
RUN_EXP4_RAIT_V34 = True      # #4: On-Demand RA-IT (0/1/2-shot & 5-Fold OOF similarity gate trên V3.4)

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["PYTHONHASHSEED"] = "42"
"""
        ),
        code_cell(
            """# Cell 2: Install pinned dependencies (compatible with Kaggle T4 FP16 & Qwen3 NF4)
if INSTALL_DEPS:
    import subprocess, sys
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q", "--upgrade",
        "transformers==4.56.2", "peft==0.21.2", "bitsandbytes==0.50.2",
        "accelerate==1.10.1", "datasets>=3.0,<5.0"
    ])
import torch, transformers, peft, bitsandbytes
print("PyTorch:", torch.__version__, "| GPUs:", torch.cuda.device_count(),
      "| transformers:", transformers.__version__, "| peft:", peft.__version__,
      "| bnb:", bitsandbytes.__version__, flush=True)
"""
        ),
        code_cell(
            f"""# Cell 3: Write standalone Track 1 runtime module into OUTPUT_DIR and import it
from pathlib import Path
import importlib.util, sys

OUT_ROOT = Path(OUTPUT_DIR)
OUT_ROOT.mkdir(parents=True, exist_ok=True)
RUNTIME_FILE = OUT_ROOT / "track1_eval_suite.py"
RUNTIME_SOURCE = {runtime_src!r}
RUNTIME_FILE.write_text(RUNTIME_SOURCE, encoding="utf-8")

spec = importlib.util.spec_from_file_location("track1_eval_suite", str(RUNTIME_FILE))
suite = importlib.util.module_from_spec(spec)
sys.modules["track1_eval_suite"] = suite
spec.loader.exec_module(suite)
print("Loaded runtime:", RUNTIME_FILE, f"({{len(RUNTIME_SOURCE):,}} bytes)", flush=True)
"""
        ),
        code_cell(
            """# Cell 4: Discover track_1_data inputs & verify dataset integrity
import json

INPUTS = suite.discover_inputs(track1_data_dir=TRACK1_DATA_DIR, sudo_data_dir=SUDO_DATA_DIR)
print("=== DISCOVERED INPUTS ===")
print("track1_root       :", INPUTS["track1_root"])
print("checkpoints found :", sorted(INPUTS["checkpoints"].keys()))
print("reviews_csv       :", list(INPUTS["reviews_csv"].keys()), "| hf_dir:", INPUTS["hf_dataset_dir"])
print("rag_v34_index     :", INPUTS["rag_v34_index"])

ACTIVE_MODELS = [m for m in MODELS_TO_EVAL if m in INPUTS["checkpoints"]]
MISSING_MODELS = [m for m in MODELS_TO_EVAL if m not in INPUTS["checkpoints"]]
print("\\nActive models :", ACTIVE_MODELS)
if MISSING_MODELS:
    print("Missing models (skipped):", MISSING_MODELS)
assert ACTIVE_MODELS, "Không tìm thấy checkpoint nào trong track_1_data! Kiểm tra dataset đã attach."

SPLITS = suite.load_sudo_splits(INPUTS)
print("Split counts:", {k: len(v) for k, v in SPLITS.items()}, flush=True)
"""
        ),
        code_cell(
            """# Cell 5: Stage 0 — Parallel 2-GPU Probability & Diagnostic Extraction (with disk cache)
CACHE_MAP = {}
RAIT_PATHS = {}
SPLITS_TO_EXTRACT = ("val", "test") if EVAL_TEST else ("val",)

if RUN_EXTRACT_PROBS:
    print(f"Extraction mode: EVAL_TEST={EVAL_TEST} | splits={SPLITS_TO_EXTRACT}", flush=True)
    for mkey in ACTIVE_MODELS:
        meta = suite.MODEL_REGISTRY[mkey]
        if meta.get("rag_v34") and not INPUTS.get("rag_v34_index"):
            print(f"[SKIP] {mkey}: thiếu sudo-rag-v34-index.json", flush=True)
            continue
        print(f"\\n>>> Extracting {mkey} ({meta['display']}) <<<", flush=True)
        paths = {}
        for split in SPLITS_TO_EXTRACT:
            for swapped in (False, True):
                tag = f"{split}_{'swp' if swapped else 'fwd'}"
                p_out = suite.extract_model_predictions(
                    mkey,
                    split,
                    swapped,
                    INPUTS,
                    OUTPUT_DIR,
                    RUNTIME_FILE,
                    num_gpus=NUM_GPUS,
                    n_fewshot=2,
                    base_model=BASE_MODEL,
                    model_revision=MODEL_REVISION,
                )
                paths[tag] = p_out
        CACHE_MAP[mkey] = paths

        # Sanity-check Forward Val F1 against recorded baseline
        vf_p, vg, _, _ = suite.load_cached_probs(paths["val_fwd"])
        vf1 = suite.evaluate_predictions(vf_p.argmax(-1), vg)["f1_macro_class"]
        rec_vf1 = meta["recorded_val_f1"]
        print(f"  [SANITY-VAL ] {mkey:10s} Forward Val  F1 = {vf1:.4f} (recorded={rec_vf1:.4f}, delta={vf1-rec_vf1:+.4f})", flush=True)
        if EVAL_TEST and "test_fwd" in paths:
            tf_p, tg, _, _ = suite.load_cached_probs(paths["test_fwd"])
            tf1 = suite.evaluate_predictions(tf_p.argmax(-1), tg)["f1_macro_class"]
            rec_tf1 = meta["recorded_test_f1"]
            print(f"  [SANITY-TEST] {mkey:10s} Forward Test F1 = {tf1:.4f} (recorded={rec_tf1:.4f}, delta={tf1-rec_tf1:+.4f})", flush=True)

    # Extra extraction for Exp #4: V3.4 RA-IT (0-shot and 1-shot; 2-shot reuses CACHE_MAP['v34_rag2'])
    if RUN_EXP4_RAIT_V34 and "v34_rag2" in CACHE_MAP:
        print("\\n>>> Extracting V3.4 RA-IT (0-shot & 1-shot) <<<", flush=True)
        for split in SPLITS_TO_EXTRACT:
            for orient in ("fwd", "swp"):
                tag_k = f"{split}_{orient}"
                RAIT_PATHS[f"k2_{tag_k}"] = CACHE_MAP["v34_rag2"][tag_k]
        for k_shot in (0, 1):
            for split in SPLITS_TO_EXTRACT:
                for swapped in (False, True):
                    p_out = suite.extract_model_predictions(
                        "v34_rag2",
                        split,
                        swapped,
                        INPUTS,
                        OUTPUT_DIR,
                        RUNTIME_FILE,
                        num_gpus=NUM_GPUS,
                        n_fewshot=k_shot,
                        tag_suffix=f"_k{k_shot}",
                        base_model=BASE_MODEL,
                        model_revision=MODEL_REVISION,
                    )
                    RAIT_PATHS[f"k{k_shot}_{split}_{'swp' if swapped else 'fwd'}"] = p_out
"""
        ),
        code_cell(
            """# Cell 6: Exp #1 — Order-Equivariant Inference (Symmetric R1 <-> R2 TTA on Validation)
EXP1_RESULTS = {}
if RUN_EXP1_SYMMETRY_TTA and CACHE_MAP:
    EXP1_RESULTS = suite.run_exp1_symmetry_tta(CACHE_MAP)
    (OUT_ROOT / "exp1_symmetry_tta.json").write_text(json.dumps(EXP1_RESULTS, indent=2) + "\\n")

    print("=== EXP #1: SYMMETRIC R1 <-> R2 TTA ON VALIDATION (420 pairs, 42-reviewer bootstrap) ===")
    header = f"{'Model':10s} | {'Val Fwd':>7s} | {'Val Swp':>7s} | {'TTA-Lin':>7s} | {'TTA-Geo':>7s} | {'Δ(Geo)':>7s} | {'Disagree':>8s} | {'Flips F->G':>10s} | {'SAME F->G':>13s} | {'95% CI (42-rev)':>18s}"
    print(header)
    print("-" * len(header))
    for mkey, r in EXP1_RESULTS.items():
        ff = r["val_fwd"]["f1_macro_class"]
        sf = r["val_swp"]["f1_macro_class"]
        tl = r["val_tta_lin"]["f1_macro_class"]
        tg_f = r["val_tta_geo"]["f1_macro_class"]
        bs = r["val_bootstrap_tta_geo_vs_fwd"]
        fl_f = r["val_fwd"]["polarity_flips"]
        fl_g = r["val_tta_geo"]["polarity_flips"]
        sm_f = r["val_fwd"]["per_class"]["SAME"]
        sm_g = r["val_tta_geo"]["per_class"]["SAME"]
        print(
            f"{mkey:10s} | {ff:7.4f} | {sf:7.4f} | {tl:7.4f} | {tg_f:7.4f} | {bs['point_diff']:+7.4f} | "
            f"{100*r['order_disagreement_val']:7.2f}% | {fl_f:4d} -> {fl_g:<3d} | {sm_f:.3f}->{sm_g:.3f} | [{bs['ci95_low']:+.4f}, {bs['ci95_high']:+.4f}]"
        )

    if EVAL_TEST and any("test_fwd" in r for r in EXP1_RESULTS.values()):
        print("\\n=== EXP #1 (TEST HOLDOUT — 410 pairs, 41-reviewer bootstrap) ===")
        for mkey, r in EXP1_RESULTS.items():
            if "test_fwd" not in r:
                continue
            bs_t = r["bootstrap_tta_vs_fwd"]
            print(
                f"{mkey:10s} | Test Fwd={r['test_fwd']['f1_macro_class']:.4f} | "
                f"TTA-Lin={r['test_tta_lin']['f1_macro_class']:.4f} | TTA-Geo={r['test_tta_geo']['f1_macro_class']:.4f} | "
                f"CI=[{bs_t['ci95_low']:+.4f}, {bs_t['ci95_high']:+.4f}]"
            )
"""
        ),
        code_cell(
            """# Cell 7: Exp #2 — 5-Fold Reviewer OOF-CV: 1-DOF Temp+Bayes Plug-in, 2-Param Bayes, 1D Rao-Kupper & Branch Repair
EXP2_RESULTS = {}
if RUN_EXP2_BAYES_F1 and CACHE_MAP:
    EXP2_RESULTS = suite.run_exp2_bayes_and_trackb_repair(CACHE_MAP)
    (OUT_ROOT / "exp2_bayes_f1.json").write_text(json.dumps(EXP2_RESULTS, indent=2) + "\\n")

    print("=== EXP #2: 5-FOLD REVIEWER-GROUPED OOF-CV ON VALIDATION SYM-TTA-GEO PROBS ===")
    header = f"{'Model':10s} | {'TTA-Geo':>7s} | {'OOF-PlugU':>9s} | {'OOF-PlugG':>9s} | {'OOF-2Param':>10s} | {'T_oof':>5s} | {'NLL B->T':>13s} | {'SAME B->PlugG':>14s} | {'95% CI (PlugG-Base)':>20s}"
    print(header)
    print("-" * len(header))
    for mkey, rec in EXP2_RESULTS.items():
        r = rec["tta"]
        sb = r["val_base"]["per_class"]["SAME"]
        spg = r["val_oof_plugin_gold"]["per_class"]["SAME"]
        bs_pg = r["val_bootstrap_plugin_gold_vs_base"]
        print(
            f"{mkey:10s} | {r['val_base_f1']:7.4f} | {r['val_oof_plugin_unsup_f1']:9.4f} | "
            f"{r['val_oof_plugin_gold_f1']:9.4f} | {r['val_oof_2param_f1']:10.4f} | "
            f"{r['mean_temp_oof']:5.2f} | {r['val_base_nll']:.3f}->{r['val_oof_temp_nll']:.3f} | "
            f"{sb:.4f}->{spg:.4f} | [{bs_pg['ci95_low']:+.4f}, {bs_pg['ci95_high']:+.4f}]"
        )
        if "rao_kupper_1d_oof_fwd" in rec:
            rkf = rec["rao_kupper_1d_oof_fwd"]
            rkt = rec["rao_kupper_1d_oof_tta"]
            print(
                f"    -> [1D Rao-Kupper OOF (Fwd)] cls_only: {rkf['cls_orig_val_f1']:.4f} (SAME={rkf['cls_orig_same_f1']:.4f}) "
                f"=> OOF {rkf['cls_rk_oof_val_f1']:.4f} (SAME={rkf['cls_rk_oof_same_f1']:.4f}, mean_δ={rkf['mean_delta_oof']:.3f}, folds={rkf['fold_deltas_oof']}) "
                f"| comb_oof={rkf['comb_rk_oof_val_f1']:.4f}"
            )
            print(
                f"    -> [1D Rao-Kupper OOF (TTA)] cls_only: {rkt['cls_orig_val_f1']:.4f} (SAME={rkt['cls_orig_same_f1']:.4f}) "
                f"=> OOF {rkt['cls_rk_oof_val_f1']:.4f} (SAME={rkt['cls_rk_oof_same_f1']:.4f}, mean_δ={rkt['mean_delta_oof']:.3f}, folds={rkt['fold_deltas_oof']}) "
                f"| comb_oof={rkt['comb_rk_oof_val_f1']:.4f}"
            )
        if "branch_norm_repair_tta" in rec:
            br = rec["branch_norm_repair_tta"]
            bs_br = br["val_bootstrap_oof_vs_tta_base"]
            print(
                f"    -> [Branch Scale OOF (TTA)] Val OOF={br['val_oof_f1']:.4f} (in-sample={br['val_insample_f1']:.4f}, "
                f"tau_c={br['tau_cls']}, tau_v={br['tau_verb']}, w_v={br['w_verb']}) | CI vs TTA=[{bs_br['ci95_low']:+.4f}, {bs_br['ci95_high']:+.4f}]"
            )
"""
        ),
        code_cell(
            """# Cell 8: Exp #3 — Cross-Family Ensembles on Validation (Fwd, Sym TTA-Geo, 5-Fold OOF Bayes Plug-in)
EXP3_RESULTS = {}
if RUN_EXP3_ENSEMBLE and len(CACHE_MAP) >= 2:
    EXP3_RESULTS = suite.run_exp3_ensembles(CACHE_MAP)
    (OUT_ROOT / "exp3_ensembles.json").write_text(json.dumps(EXP3_RESULTS, indent=2) + "\\n")

    ref_k = EXP3_RESULTS["best_single_ref"]
    ref_f = EXP3_RESULTS["best_single_val_fwd_f1"]
    ref_t = EXP3_RESULTS["best_single_val_tta_geo_f1"]
    print(f"=== EXP #3: CROSS-FAMILY ENSEMBLES ON VALIDATION (Best Single on Val: {ref_k} Fwd={ref_f:.4f} / TTA-Geo={ref_t:.4f}) ===")
    header = f"{'Ensemble':24s} | {'HardFwd':>7s} | {'SoftFwd':>7s} | {'SoftTTA':>7s} | {'GeoTTA':>7s} | {'OOF-PlugG':>9s} | {'OOF-2p':>7s} | {'Exact':>6s} | {'Flips':>5s} | {'95% CI vs BestSingle(Fwd)':>26s}"
    print(header)
    print("-" * len(header))
    for ename, r in EXP3_RESULTS.items():
        if not isinstance(r, dict) or "members" not in r:
            continue
        bs = r["val_bootstrap_geo_tta_vs_best_single_fwd"]
        v_geo = r["val_geo_tta"]
        b_tta = r["bayes_on_soft_tta"]
        print(
            f"{ename:24s} | {r['val_hard_vote_fwd_f1']:7.4f} | "
            f"{r['val_soft_fwd_f1']:7.4f} | {r['val_soft_tta_f1']:7.4f} | "
            f"{r['val_geo_tta_f1']:7.4f} | {b_tta['val_oof_plugin_gold_f1']:9.4f} | "
            f"{b_tta['val_oof_2param_f1']:7.4f} | {v_geo['pair_exact']:6.4f} | "
            f"{v_geo['polarity_flips']:5d} | [{bs['ci95_low']:+.4f}, {bs['ci95_high']:+.4f}] (P={bs['prob_gt_zero']:.2f})"
        )
        print(f"    members={r['members']} | Asp(GeoTTA)={v_geo['per_aspect']} | Cls(GeoTTA)={v_geo['per_class']}")
        if r.get("trackA_vs_trackB_weighted_tta"):
            ab = r["trackA_vs_trackB_weighted_tta"]
            bs_ab = ab["val_bootstrap_oof_vs_best_single"]
            print(
                f"    -> TrackA/B 5-Fold OOF alpha={ab['mean_alpha_trackA_oof']:.2f} (folds={ab['fold_alphas_oof']}): "
                f"Val OOF={ab['val_oof_f1']:.4f} | CI vs BestSingle=[{bs_ab['ci95_low']:+.4f}, {bs_ab['ci95_high']:+.4f}] (P={bs_ab['prob_gt_zero']:.2f})"
            )
"""
        ),
        code_cell(
            """# Cell 9: Exp #4 — On-Demand RA-IT Inference on V3.4_RAG2 (0/1/2-shot & 5-Fold OOF BGE Similarity Gate)
EXP4_RESULTS = {}
if RUN_EXP4_RAIT_V34 and len(RAIT_PATHS) >= 6:
    # Safe to load BGE on GPU 0 now because all extraction subprocesses have exited!
    DEMO_SIMS = suite.compute_v34_demo_similarities(SPLITS, INPUTS["rag_v34_index"], eval_test=EVAL_TEST)
    EXP4_RESULTS = suite.run_exp4_rait_v34(RAIT_PATHS, DEMO_SIMS)
    (OUT_ROOT / "exp4_rait_v34.json").write_text(json.dumps(EXP4_RESULTS, indent=2) + "\\n")

    print("=== EXP #4: ON-DEMAND RA-IT ON V3.4_RAG2 (VALIDATION) ===")
    for k in (0, 1, 2):
        r = EXP4_RESULTS[f"{k}_shot"]
        print(
            f"  {k}-shot: Val(Fwd/TTA-Geo)={r['val_fwd_f1']:.4f}/{r['val_tta_f1']:.4f} | "
            f"Flips(Fwd/TTA-Geo)={r['val_fwd']['polarity_flips']}/{r['val_tta']['polarity_flips']} | "
            f"SAME(Fwd/TTA-Geo)={r['val_fwd']['per_class']['SAME']:.4f}/{r['val_tta']['per_class']['SAME']:.4f}"
        )
    for mode in ("fwd", "tta"):
        g = EXP4_RESULTS.get(f"sim_gated_{mode}")
        if g:
            bs = g["val_bootstrap_oof_vs_2shot"]
            print(
                f"  Sim-Gated 5-Fold OOF ({mode}, avg_shots={g['val_avg_shots']}): "
                f"Val OOF={g['val_oof_f1']:.4f} (in-sample={g['val_insample_f1']:.4f}) "
                f"dist={g['val_shot_distribution']} CI vs 2-shot=[{bs['ci95_low']:+.4f}, {bs['ci95_high']:+.4f}]"
            )
else:
    print("Exp #4 skipped (v34_rag2 or sudo-rag-v34-index.json unavailable).")
"""
        ),
        code_cell(
            """# Cell 10: Save consolidated summary report
SUMMARY = {
    "eval_test_unlocked": EVAL_TEST,
    "inputs": {k: v for k, v in INPUTS.items() if k != "checkpoints"},
    "evaluated_models": list(CACHE_MAP.keys()),
    "exp1_symmetry_tta": EXP1_RESULTS,
    "exp2_bayes_f1": EXP2_RESULTS,
    "exp3_ensembles": EXP3_RESULTS,
    "exp4_rait_v34": EXP4_RESULTS,
}
summary_path = OUT_ROOT / "track1_eval_summary.json"
summary_path.write_text(json.dumps(SUMMARY, indent=2) + "\\n", encoding="utf-8")
print("Saved consolidated summary:", summary_path, f"({summary_path.stat().st_size:,} bytes)")
"""
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT_NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB_PATH.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Built {OUT_NB_PATH} ({len(cells)} cells, {OUT_NB_PATH.stat().st_size:,} bytes)")
    return OUT_NB_PATH


if __name__ == "__main__":
    build_notebook()
