"""Build 5 standalone 1-GPU Google Colab notebooks from the canonical Kaggle notebooks:
1. V3.1 Rationale Baseline      -> student_v3/SUDO_Student_Rationale_V3_1_Colab.ipynb
2. V3.1 Label-First Baseline    -> student_v3/SUDO_Student_LabelFirst_V3_1_Colab.ipynb
3. V6.2 Bridge                  -> student_v6/SUDO_Student_Rationale_V6_2_Bridge_Colab.ipynb
4. V3.7/V3.3 Token Localization -> student_v3/SUDO_Student_Rationale_V3_7_Localization_Colab.ipynb
5. V3.9 Anti-Dilution + Sym-TTA -> student_v3/SUDO_Student_LabelFirst_V3_9_AntiDilution_Colab.ipynb

Default model: Qwen/Qwen3-1.7B (3 epochs, 1 GPU, effective batch 8 via bs=1 x grad_accum=8).
Model whitelist expanded to Qwen3-0.6B / 1.7B / 4B / 8B.
Only builds and syntax-compiles notebooks; does not run tests or GPU training.
"""
import copy
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent / "training"

COLAB_BOOTSTRAP = '''
# === Google Colab: Mount Drive & auto-download public Kaggle datasets (idempotent in workers) ===
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from pathlib import Path as _ColabPath
if not _ColabPath("/content/drive/MyDrive").is_dir():
    try:
        from google.colab import drive as _colab_drive
        _colab_drive.mount("/content/drive", force_remount=False)
    except ImportError as _exc:
        raise RuntimeError("Run on Google Colab with Google Drive mounted at /content/drive.") from _exc
_ColabPath(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
if DATASET_PATH is None or TEACHER_FULL_PATH is None:
    try:
        import kagglehub as _kagglehub
    except ImportError:
        import subprocess as _sp, sys as _sys
        _sp.check_call([_sys.executable, "-m", "pip", "install", "-q", "kagglehub>=0.3,<1"])
        import kagglehub as _kagglehub
    if DATASET_PATH is None:
        _groot = _ColabPath(_kagglehub.dataset_download(GOLD_DATASET))
        _train_csvs = sorted(_groot.rglob("beer-com-reviews_train.csv"))
        DATASET_PATH = str(_train_csvs[0].parent) if len(_train_csvs) == 1 else str(_groot)
    if TEACHER_FULL_PATH is None:
        _troot = _ColabPath(_kagglehub.dataset_download(TEACHER_DATASET))
        _matches = sorted(_troot.rglob(TEACHER_FILENAME))
        assert len(_matches) == 1, f"Expected 1 {TEACHER_FILENAME} in {TEACHER_DATASET}, got {_matches}"
        TEACHER_FULL_PATH = str(_matches[0])
'''.strip()


def replace_exact(text, old, new, ctx):
    assert old in text, f"[{ctx}] Target not found:\n{old!r}"
    return text.replace(old, new, 1)


def sync_v39_runtime():
    """Ensure V3.9 Clean and V3.9 AntiDilution embed the latest 1-GPU + dynamic-epoch runtime."""
    subprocess.check_call([sys.executable, str(HERE / "build_label_first_clean.py")])
    clean_p = TRAINING / "student_v3/SUDO_Student_LabelFirst_V3_9_Clean.ipynb"
    anti_p = TRAINING / "student_v3/SUDO_Student_LabelFirst_V3_9_Clean_AntiDilution.ipynb"
    clean_nb = json.loads(clean_p.read_text(encoding="utf-8"))
    anti_nb = json.loads(anti_p.read_text(encoding="utf-8"))

    def rt_idx(nb):
        hits = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and "def clean_train(" in "".join(c["source"])]
        assert len(hits) == 1
        return hits[0]

    anti_nb["cells"][rt_idx(anti_nb)]["source"] = clean_nb["cells"][rt_idx(clean_nb)]["source"]
    anti_p.write_text(json.dumps(anti_nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def convert_notebook(src_rel, dst_rel, title_note, cell2_replacements, gold_ds, teacher_ds, teacher_file, cell12_replacements=()):
    nb = copy.deepcopy(json.loads((TRAINING / src_rel).read_text(encoding="utf-8")))

    # 1. Update Cell 0 title
    c0 = "".join(nb["cells"][0]["source"]).rstrip()
    nb["cells"][0]["source"] = [line + "\n" for line in (c0 + "\n\n" + title_note).splitlines()]

    # 2. Patch Cell 2 (Settings)
    c2 = "".join(nb["cells"][2]["source"])
    for old, new in cell2_replacements:
        c2 = replace_exact(c2, old, new, dst_rel + ":cell2")

    # Remove Kaggle-specific auto-resolver block if present before remember_worker_cell('settings')
    kaggle_marker = "# Auto-resolve chuẩn mount Kaggle"
    if kaggle_marker in c2:
        c2 = c2[:c2.index(kaggle_marker)].rstrip() + "\nremember_worker_cell('settings')\n"
    kaggle_marker_v39 = "# Resolve alternate Kaggle mount forms"
    if kaggle_marker_v39 in c2:
        c2 = c2[:c2.index(kaggle_marker_v39)].rstrip() + "\nremember_worker_cell('settings')\n"

    # Inject dataset constants + Colab Drive/kagglehub bootstrap right before remember_worker_cell('settings')
    ds_block = (
        f'GOLD_DATASET = "{gold_ds}"\n'
        f'TEACHER_DATASET = "{teacher_ds}"\n'
        f'TEACHER_FILENAME = "{teacher_file}"\n'
    )
    marker = "remember_worker_cell('settings')"
    assert c2.rstrip().endswith(marker), f"[{dst_rel}] Cell 2 missing trailing {marker}"
    body = c2[:c2.rfind(marker)].rstrip()
    c2 = body + "\n\n" + ds_block + "\n" + COLAB_BOOTSTRAP + "\n" + marker + "\n"
    nb["cells"][2]["source"] = [line + "\n" for line in c2.splitlines()]

    # 3. Patch Cell 6 (Setup): expand model whitelist to 0.6B/1.7B/4B/8B and include kagglehub
    c6 = "".join(nb["cells"][6]["source"])
    c6 = replace_exact(
        c6,
        "assert STUDENT_MODEL in {'Qwen/Qwen3-1.7B','Qwen/Qwen3-0.6B'}",
        "assert STUDENT_MODEL in {'Qwen/Qwen3-0.6B','Qwen/Qwen3-1.7B','Qwen/Qwen3-4B','Qwen/Qwen3-8B'}",
        dst_rel + ":cell6_model_whitelist",
    )
    if "('kagglehub'" not in c6:
        c6 = replace_exact(
            c6,
            "('scipy', '>=1.15,<2')]",
            "('scipy', '>=1.15,<2'), ('kagglehub', '>=0.3,<1')]",
            dst_rel + ":cell6_kagglehub",
        )
    nb["cells"][6]["source"] = [line + "\n" for line in c6.splitlines()]

    # 3b. Optional Cell 12 patches (e.g., relax V3.1 fixed_training_budget for arbitrary batch_size / grad_accum)
    if cell12_replacements:
        c12 = "".join(nb["cells"][12]["source"])
        for old, new in cell12_replacements:
            c12 = replace_exact(c12, old, new, dst_rel + ":cell12")
        nb["cells"][12]["source"] = [line + "\n" for line in c12.splitlines()]

    # 4. Syntax-compile all code cells
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"{dst_rel}:cell{idx}", "exec")

    dst = TRAINING / dst_rel
    dst.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("Built & compiled:", dst)


def build():
    sync_v39_runtime()

    raw_ds = "nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126"
    raw_file = "teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl"
    k5_ds = "nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated"
    k5_file = "teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl"

    colab_note = (
        "> **Google Colab (1 GPU — T4 / L4 / A100):** Tự mount Google Drive vào `/content/drive/MyDrive/SUDO/colab_runs/`, "
        "tự tải 2 Kaggle datasets public bằng `kagglehub`, mặc định `Qwen/Qwen3-1.7B` (3 epochs, `NUM_GPUS=1`, "
        "`batch_size=1 × gradient_accumulation=8 = eff. batch 8`). Hỗ trợ đổi sang `0.6B / 1.7B / 4B / 8B` trong Settings."
    )

    def _v31_budget_patch(epoch_key):
        old = (
            "def fixed_training_budget(pair_count):\n"
            "    block=TRAIN_BATCH_SIZE*GRAD_ACCUM_STEPS*NUM_GPUS\n"
            "    if pair_count<=0 or pair_count%block:\n"
            "        raise ValueError(f'V3.1 không duplicate/drop pair để padding: {pair_count} pairs phải chia hết '\n"
            "                         f'effective batch {block}. Giữ batch=1, accumulation=4, 2 GPUs với 3320 pairs; '\n"
            "                         'smoke test dùng DATA_LIMITS train=8 hoặc 16.')\n"
            "    steps=pair_count//block\n"
            "    return {'unique_pairs_per_epoch':pair_count,'gold_examples_per_epoch':pair_count,\n"
            "            'total_training_examples':pair_count,'ddp_padding_examples':0,\n"
            "            'batches_per_rank_per_epoch':pair_count//(NUM_GPUS*TRAIN_BATCH_SIZE),\n"
            "            'optimizer_steps_per_epoch':steps,\n"
            f"            'effective_total_optimizer_steps':steps*TRAIN['epochs'][{epoch_key!r}],\n"
            "            'effective_batch_size':block}"
        )
        new = (
            "def fixed_training_budget(pair_count):\n"
            "    if pair_count<=0 or TRAIN_BATCH_SIZE<1 or GRAD_ACCUM_STEPS<1 or NUM_GPUS<1:\n"
            "        raise ValueError('pair_count, batch_size, gradient_accumulation, NUM_GPUS phải >= 1.')\n"
            "    if NUM_GPUS>1 and pair_count%NUM_GPUS:\n"
            "        raise ValueError(f'{pair_count} pairs phải chia hết NUM_GPUS={NUM_GPUS} để tránh DDP padding.')\n"
            "    block=TRAIN_BATCH_SIZE*GRAD_ACCUM_STEPS*NUM_GPUS\n"
            "    batches=math.ceil((pair_count//NUM_GPUS)/TRAIN_BATCH_SIZE)\n"
            "    steps=math.ceil(batches/GRAD_ACCUM_STEPS)\n"
            "    return {'unique_pairs_per_epoch':pair_count,'gold_examples_per_epoch':pair_count,\n"
            "            'total_training_examples':pair_count,'ddp_padding_examples':0,\n"
            "            'batches_per_rank_per_epoch':batches,\n"
            "            'optimizer_steps_per_epoch':steps,\n"
            f"            'effective_total_optimizer_steps':steps*TRAIN['epochs'][{epoch_key!r}],\n"
            "            'effective_batch_size':block}"
        )
        return [(old, new)]

    # 1. Baseline 1 — V3.1 Rationale (K=1660, w=1.0)
    convert_notebook(
        "student_v3/SUDO_Student_Rationale_V3_1.ipynb",
        "student_v3/SUDO_Student_Rationale_V3_1_Colab.ipynb",
        colab_note,
        [
            ("# Rationale V3.1 — Qwen3-0.6B + Teacher GPT 06/11; preset K1660/weight1, 5 epochs.",
             "# Baseline 1 (Colab 1-GPU): Rationale V3.1 — Qwen3-1.7B + Teacher GPT0611 raw, K1660, w=1.0, 3 epochs."),
            ('STUDENT_MODEL = "Qwen/Qwen3-0.6B"',
             'STUDENT_MODEL = "Qwen/Qwen3-1.7B"  # @param ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B"]'),
            ("NUM_GPUS = 2                         # DDP train và inference song song trên hai T4",
             "NUM_GPUS = 1                         # Google Colab 1 GPU (T4 / L4 / A100)"),
            ('DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"',
             "DATASET_PATH = None                  # None: tự tải từ Kaggle via kagglehub"),
            ("TEACHER_FULL_PATH = '/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl'",
             "TEACHER_FULL_PATH = None             # None: tự tải từ Kaggle via kagglehub"),
            ("OUTPUT_DIR = '/kaggle/working/rat_v31_gpt0611_s06_5ep_k1660_w1'",
             'OUTPUT_DIR = "/content/drive/MyDrive/SUDO/colab_runs/v3_1_rationale_" + STUDENT_MODEL.rsplit("/", 1)[-1].lower() + "_k1660_w1_3ep"'),
            ('"epochs": {"rationale": 5},', '"epochs": {"rationale": 3},'),
            ('"gradient_accumulation": 4,      # Effective batch = 1 × 4 × 2 GPU = 8 pairs',
             '"gradient_accumulation": 8,      # Effective batch = 1 × 8 × 1 GPU = 8 pairs'),
        ],
        "nhphuoc/data-training", raw_ds, raw_file,
        cell12_replacements=_v31_budget_patch("rationale"),
    )

    # 2. Baseline 2 — V3.1 Label-First (K=900, w=1.0)
    convert_notebook(
        "student_v3/SUDO_Student_LabelFirst_V3_1.ipynb",
        "student_v3/SUDO_Student_LabelFirst_V3_1_Colab.ipynb",
        colab_note,
        [
            ("# V3.1 Label-First — Qwen3-0.6B + Teacher GPT 06/11; K900/weight1, 5 epochs.",
             "# Baseline 2 (Colab 1-GPU): Label-First V3.1 — Qwen3-1.7B + Teacher GPT0611 raw, K900, w=1.0, 3 epochs."),
            ("STUDENT_MODEL = 'Qwen/Qwen3-0.6B'",
             'STUDENT_MODEL = "Qwen/Qwen3-1.7B"  # @param ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B"]'),
            ("NUM_GPUS = 2",
             "NUM_GPUS = 1                         # Google Colab 1 GPU (T4 / L4 / A100)"),
            ('DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"',
             "DATASET_PATH = None                  # None: tự tải từ Kaggle via kagglehub"),
            ("TEACHER_FULL_PATH = '/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl'",
             "TEACHER_FULL_PATH = None             # None: tự tải từ Kaggle via kagglehub"),
            ("OUTPUT_DIR = '/kaggle/working/lf_v31_gpt0611_s06_5ep_k900_w1'",
             'OUTPUT_DIR = "/content/drive/MyDrive/SUDO/colab_runs/v3_1_labelfirst_" + STUDENT_MODEL.rsplit("/", 1)[-1].lower() + "_k900_w1_3ep"'),
            ("TRAIN = {'epochs': {'label_first': 5},", "TRAIN = {'epochs': {'label_first': 3},"),
            ("'gradient_accumulation': 4,", "'gradient_accumulation': 8,"),
        ],
        "nhphuoc/data-training", raw_ds, raw_file,
        cell12_replacements=_v31_budget_patch("label_first"),
    )

    # 3. Bridge — V6.2 (Bridge 512x0.1, EW=1.0, r=16, lr=2e-4, Swap/Soup ON)
    convert_notebook(
        "student_v6/SUDO_Student_Rationale_V6_2_Bridge_SwapSoup.ipynb",
        "student_v6/SUDO_Student_Rationale_V6_2_Bridge_Colab.ipynb",
        colab_note,
        [
            ("# V6.2 Rationale + Bridge 1024x0.20 + EW=0.35 + Loc=0.0 (-k5gated, Swap 50/50, LS 0.0, LoRA r=32 Soup, 3ep lr=1.0e-4)",
             "# Bridge V6.2 (Colab 1-GPU): Qwen3-1.7B + GPT0611 K5-gated, Bridge 512x0.10, EW=1.0, LoRA r=16, lr=2e-4, Swap/Soup ON, 3 epochs."),
            ('STUDENT_MODEL = "Qwen/Qwen3-1.7B"',
             'STUDENT_MODEL = "Qwen/Qwen3-1.7B"  # @param ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B"]'),
            ("NUM_GPUS = 2                         # DDP train và inference song song trên hai T4",
             "NUM_GPUS = 1                         # Google Colab 1 GPU (T4 / L4 / A100)"),
            ('DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"',
             "DATASET_PATH = None                  # None: tự tải từ Kaggle via kagglehub"),
            ("TEACHER_FULL_PATH = '/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated/teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl'",
             "TEACHER_FULL_PATH = None             # None: tự tải từ Kaggle via kagglehub"),
            ("OUTPUT_DIR = '/kaggle/working/student_v6_2_bridge1024_s0p20_ew0p35_lora32_3ep'",
             'OUTPUT_DIR = "/content/drive/MyDrive/SUDO/colab_runs/v6_2_bridge512_" + STUDENT_MODEL.rsplit("/", 1)[-1].lower() + "_3ep"'),
            ("EVIDENCE_LOSS_WEIGHT = 0.35", "EVIDENCE_LOSS_WEIGHT = 1.0"),
            ("'learning_rate': 0.0001,", "'learning_rate': 0.0002,"),
            ("'gradient_accumulation': 4,", "'gradient_accumulation': 8,"),
            ("'lora_r': 32,", "'lora_r': 16,"),
            ("'lora_alpha': 64,", "'lora_alpha': 32,"),
            ("'lora_dropout': 0.10,", "'lora_dropout': 0.05,"),
            ("'weight_decay': 0.02,", "'weight_decay': 0.01,"),
            ("'warmup_ratio': 0.06}", "'warmup_ratio': 0.05}"),
            ('BRIDGE = {"pairs": 1024, "task_scale": 0.20, "seed": 42}',
             'BRIDGE = {"pairs": 512, "task_scale": 0.10, "seed": 42}'),
        ],
        "nhphuoc/data-training", k5_ds, k5_file,
    )

    # 4. Token Localization 4-ch — V3.7 / V3.3 (lambda_loc=0.1, EW=1.0, r=16, lr=2e-4, Swap/Soup OFF mặc định)
    convert_notebook(
        "student_v3/SUDO_Student_Rationale_V3_7_SwapSoup.ipynb",
        "student_v3/SUDO_Student_Rationale_V3_7_Localization_Colab.ipynb",
        colab_note,
        [
            ("# Run E — Rationale V3.7: Step 2.2 Flagship (3ep, lr=2e-4, seed=42): Gold-K5 gated data + Swap Aug 50/50 + Intra-run LoRA Soup (e2.0/e2.5/e3.0) + Label Smoothing 0.05 + 4-ch localization.",
             "# Token Localization 4-ch V3.7/V3.3 (Colab 1-GPU): Qwen3-1.7B + GPT0611 K5-gated, lambda_loc=0.1, EW=1.0, LoRA r=16, lr=2e-4, Swap/Soup OFF, 3 epochs."),
            ('STUDENT_MODEL = "Qwen/Qwen3-1.7B"',
             'STUDENT_MODEL = "Qwen/Qwen3-1.7B"  # @param ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B"]'),
            ("NUM_GPUS = 2                         # DDP train và inference song song trên hai T4",
             "NUM_GPUS = 1                         # Google Colab 1 GPU (T4 / L4 / A100)"),
            ('DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"',
             "DATASET_PATH = None                  # None: tự tải từ Kaggle via kagglehub"),
            ("TEACHER_FULL_PATH = '/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated/teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl'",
             "TEACHER_FULL_PATH = None             # None: tự tải từ Kaggle via kagglehub"),
            ("OUTPUT_DIR = '/kaggle/working/student_v3_7_rationale_gpt0611_k5gated_runE_loc01'",
             'OUTPUT_DIR = "/content/drive/MyDrive/SUDO/colab_runs/v3_7_loc4ch_" + STUDENT_MODEL.rsplit("/", 1)[-1].lower() + "_3ep"'),
            ("'gradient_accumulation': 4,", "'gradient_accumulation': 8,"),
            ("SWAP_AUGMENTATION = True  # Step 2.2: đảo đồng bộ Review 1 <-> Review 2 (50/50 mỗi epoch).",
             "SWAP_AUGMENTATION = False  # Tắt mặc định để giữ ablation 4-ch thuần (đổi True nếu muốn bật Swap)."),
            ("LABEL_SMOOTHING = 0.05  # Step 2.2: làm mượt xác suất token nhãn để giảm overconfidence ở Epoch 3.",
             "LABEL_SMOOTHING = 0.0"),
            ("LORA_SOUP = True  # Step 2.2: trung bình trọng số LoRA+Head tại e2.0, e2.5, e3.0.",
             "LORA_SOUP = False  # Tắt mặc định để giữ ablation 4-ch thuần (đổi True nếu muốn bật Soup)."),
        ],
        "nhphuoc/data-training", k5_ds, k5_file,
    )

    # 5. Sym-TTA + Anti-Dilution — V3.9 (EW=0.5, LDW=3.0, r=16, lr=2e-4, raw GPT0611)
    convert_notebook(
        "student_v3/SUDO_Student_LabelFirst_V3_9_Clean_AntiDilution.ipynb",
        "student_v3/SUDO_Student_LabelFirst_V3_9_AntiDilution_Colab.ipynb",
        colab_note,
        [
            ("# V3.9 Clean Label-First: Qwen1.7B + raw GPT0611, fixed K1660.",
             "# Sym-TTA + Anti-Dilution V3.9 (Colab 1-GPU): Qwen3-1.7B + GPT0611 raw, EW=0.5, LDW=3.0, LoRA r=16, lr=2e-4, 3 epochs."),
            ('STUDENT_MODEL = "Qwen/Qwen3-1.7B"',
             'STUDENT_MODEL = "Qwen/Qwen3-1.7B"  # @param ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B"]'),
            ('MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"  # Pinned official Hub commit.',
             'MODEL_REVISION = "main"  # Auto-resolve sang exact 40-char Hub SHA cho mọi model (0.6B/1.7B/4B/8B).'),
            ("NUM_GPUS = 2",
             "NUM_GPUS = 1                         # Google Colab 1 GPU (T4 / L4 / A100)"),
            ('DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"',
             "DATASET_PATH = None                  # None: tự tải từ Kaggle via kagglehub"),
            ('TEACHER_FULL_PATH = "/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl"',
             "TEACHER_FULL_PATH = None             # None: tự tải từ Kaggle via kagglehub"),
            ('OUTPUT_DIR = "/kaggle/working/student_v3_9_lf_clean_pure_decision_ew0_lr15e5"',
             'OUTPUT_DIR = "/content/drive/MyDrive/SUDO/colab_runs/v3_9_antidilution_" + STUDENT_MODEL.rsplit("/", 1)[-1].lower() + "_3ep"'),
            ("EVIDENCE_LOSS_WEIGHT = 0.0", "EVIDENCE_LOSS_WEIGHT = 0.5"),
            ('"learning_rate": 1.5e-4,', '"learning_rate": 2e-4,'),
            ('"batch_size": 1, "gradient_accumulation": 4,  # 8 original pairs/update.',
             '"batch_size": 1, "gradient_accumulation": 8,  # 8 original pairs/update on 1 GPU.'),
        ],
        "nhphuoc/data-training", raw_ds, raw_file,
    )


if __name__ == "__main__":
    build()
