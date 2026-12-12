"""Build optimized Kaggle notebook: SUDO_V3_1_New_Kaggle.ipynb (V3.1 Rationale New).

Preserves 100% of V3.1 Rationale (08/11, K=1660, w=1.0) training math so new seeds
(123, 2026) pair directly with existing 08/11 seed=42 (Val 0.6975 / Test 0.6931), while
fixing 6 engineering & inference bottlenecks:
  1. Disable gradient_checkpointing and force use_cache=True during validation generate()
     (fixes hidden bug where KV-cache was silently disabled during validation).
  2. Length-sorted batched inference (EVAL['batch_size'] = 2, max_new_tokens = 32, autocast)
     with exact index restoration and clean greedy generation_config (no Qwen3 sampling warnings).
  3. Unquantized FP16 merged LoRA weights for final Test inference (MERGE_FP16_FOR_TEST = True),
     matching V3.9 precision and eliminating per-token 4-bit NF4 dequantization overhead.
  4. Skip unused gold_label_ce pass by default (EVAL['loss_samples'] = 0) and save lightweight
     per-epoch LoRA adapters (~66 MB) instead of ~1.5 GB HF Trainer optimizer.pt checkpoints.
  5. Relax fixed_training_budget / batch-size hard asserts into non-fatal warnings so arbitrary
     batch_size / gradient_accumulation / EVIDENCE_PAIRS never crash.
  6. Optional post-hoc Test swap-consistency diagnostic (MEASURE_SWAP_CONSISTENCY = True) that
     measures V3.1's R1<->R2 order-inconsistency rate without altering V3.1's standard predictions.
"""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PARENT_NB = ROOT / "experiments/training/student_v3/SUDO_Student_Rationale_V3_1.ipynb"
OUT_NB = ROOT / "experiments/training/best_student/SUDO_V3_1_New_Kaggle.ipynb"


INTRO_MD = """# SUDO — Student Rationale V3.1 New (Tối ưu tốc độ & Sửa lỗi triển khai — Kaggle 2×T4)

**Mục đích:** Giữ nguyên **100% toán học huấn luyện** của `V3.1 Rationale (08/11, K=1660, w=1.0)` (cùng prompt, cùng `fixed_pair_loss`, cùng MILP chọn động `K=1,660` High-priority Evidence `SELECTION_SEED=42`) để chạy đa seed (`123`, `2026`) so sánh công bằng 3-seed với `V3.9 Best Student`, nhưng **sửa sạch 6 lỗi kỹ thuật gây chậm / phình ổ đĩa ở bản V3.1 cũ**:

1. **Sửa lỗi ẩn tắt KV-Cache lúc Validation:** Bản cũ giữ `gradient_checkpointing=True` khi gọi `model.generate()` trong `ValidationCallback` khiến KV-cache bị tắt lặng lẽ (~550s/epoch). Bản mới tắt tạm `gradient_checkpointing` & bật `use_cache=True` khi eval rồi khôi phục lại trong `finally:`.
2. **Suy luận theo batch sắp xếp độ dài (`EVAL["batch_size"] = 2`, `max_new_tokens = 32`):** Gom prompt cùng độ dài để giảm padding thừa, tự xếp lại đúng thứ tự gốc, dùng `generation_config` greedy sạch không cảnh báo Qwen3.
3. **Merge LoRA về FP16 chuẩn lúc Test (`MERGE_FP16_FOR_TEST = True`):** Không còn dequantize 4-bit NF4 từng token như bản cũ, ngang chuẩn FP16 của `V3.9` (tốc độ test ~25–40s thay vì ~545s).
4. **Bỏ lượt tính `gold_label_ce` thừa (`loss_samples = 0`) & chỉ lưu LoRA adapter nhẹ (~66 MB/epoch):** Bỏ ghi `optimizer.pt` (~1.5 GB/epoch) từ `save_strategy='epoch'`.
5. **Không assert cứng hyperparams:** Đổi `batch_size`, `gradient_accumulation`, `EVIDENCE_PAIRS` tùy ý không bị crash `ValueError`/`AssertionError`.
6. **Chẩn đoán hậu kiểm tính đối xứng trên Test (`MEASURE_SWAP_CONSISTENCY = True`):** Chạy thêm 1 lượt đảo `Review 1 ↔ Review 2` trên chính model FP16 đã nạp để đo tỷ lệ tự mâu thuẫn của V3.1 (chỉ ghi thêm vào `metrics.json["swap_consistency"]`, **không làm thay đổi** kết quả Test chuẩn của V3.1).

---

### Yêu cầu trước khi bấm **Run All** trên Kaggle
- **Accelerator:** `GPU T4 ×2` (`NUM_GPUS = 2`) · **Internet:** `ON`
- **Attach 2 Kaggle Datasets:**
  1. `nhphuoc/data-training` *(dữ liệu Train/Val/Test BeerAdvocate)*
  2. `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126` *(Teacher raw GPT0611)*
- **Thư viện:** Tự kiểm tra và cài ở Cell 6 (`INSTALL_DEPS = True`).
- **Đổi seed:** Chỉ cần đổi `SEED` (`123` hoặc `2026`) và `OUTPUT_DIR` ở Cell 2; luôn giữ `SELECTION_SEED = 42` để dùng chung tập `1,660` High-priority Evidence.
"""


SETTINGS_CODE = '''# V3.1 Rationale New — Qwen3-1.7B + Teacher GPT0611 raw; K=1660, w=1.0, 3 epochs (Kaggle 2×T4).
STUDENT_VERSION = "3.1-new"
LABEL_FORMAT = ["semantic"]
STUDENT_MODEL = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "main"              # Auto-resolve sang exact 40-char Hub SHA nếu dùng HuggingFace Hub.
RESOLVED_MODEL_REVISION = MODEL_REVISION
NUM_GPUS = 2                         # DDP train và inference song song trên 2×T4
QUANT_4BIT = True                    # 4-bit NF4 lúc train; Test tự merge FP16 khi MERGE_FP16_FOR_TEST=True

DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"
TEACHER_FULL_PATH = "/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl"
OUTPUT_DIR = "/kaggle/working/v31_new_rat_17b_s123"

TEACHER_CONDITION = "gold"
TEACHER_SUPERVISION = "evidence"
TEACHER_DATA_VERSION = 4             # Schema của file GPT; độc lập với Student version
HIGH_PRIORITY_MAX_EVIDENCE_WORDS = 12
MAX_EVIDENCE_WORDS = 14
TEACHER_PRIORITY_POLICY = "balanced_high_preference_v1"
LOW_PRIORITY_VALIDATION_POLICY = "token_grounded_noncontiguous_balanced_v1"

# Giữ đủ 3,320 Gold pairs; 1,660 pairs (50%) có thêm evidence task (chọn động bằng MILP).
EVIDENCE_PAIRS = 1660
EVIDENCE_BALANCE = {"max_gap": 0.05, "allow_smaller_quota": False}
EVIDENCE_LOSS_WEIGHT = 1.0

TRAIN = {
    "epochs": {"rationale": 3},      # 1.7B: 3 epochs (đổi 5 nếu chạy Qwen3-0.6B).
    "learning_rate": 2e-4,
    "batch_size": 1,
    "gradient_accumulation": 4,      # Effective batch = 1 × 4 × 2 GPU = 8 pairs
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "weight_decay": 0.01,
    "max_input_tokens": 2048,
    "max_train_tokens": 2560,        # Input + target + EOS; không tự truncate
    "max_review_chars": None,
    "gradient_checkpointing": True,
    "logging_steps": 20,
}
# Suy luận nhanh theo batch sắp xếp độ dài; loss_samples=0 bỏ lượt gold_label_ce thừa (~60-80s/lượt).
EVAL = {"batch_size": 2, "max_new_tokens": 32, "loss_samples": 0, "print_samples": 2}
MERGE_FP16_FOR_TEST = True           # Merge LoRA về FP16 chuẩn lúc Test (nhanh hơn ~10x so với 4-bit NF4).
MEASURE_SWAP_CONSISTENCY = True      # Đo tỷ lệ tự mâu thuẫn R1<->R2 của V3.1 trên Test (không đổi dự đoán gốc).
DATA_LIMITS = {"train": None, "val": None, "test": None}
SEED = 123                           # Đổi 123 hoặc 2026 cho đa seed (giữ SELECTION_SEED = 42).
SELECTION_SEED = 42
INSTALL_DEPS = True

import os
from pathlib import Path as _Path

# Tự động dò đường dẫn Dataset/Teacher trong /kaggle/input nếu slug mount hơi khác.
_kaggle_root = _Path("/kaggle/input")
if _kaggle_root.is_dir():
    if not _Path(DATASET_PATH).exists():
        _matches = sorted(p for p in _kaggle_root.rglob(_Path(DATASET_PATH).name) if p.is_dir())
        if len(_matches) != 1:
            _matches = sorted({p.parent for p in _kaggle_root.rglob("beer-com-reviews_train.csv")})
        if len(_matches) != 1:
            _matches = sorted({p.parent for p in _kaggle_root.rglob("dataset_dict.json")})
        if len(_matches) == 1:
            DATASET_PATH = str(_matches[0])
    if not _Path(TEACHER_FULL_PATH).is_file():
        _matches = sorted(_kaggle_root.rglob(_Path(TEACHER_FULL_PATH).name))
        if len(_matches) == 1:
            TEACHER_FULL_PATH = str(_matches[0])

# Trước CUDA/model load; worker mới kế thừa seed hash từ lúc khởi động.
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
ACTIVE_LABEL_FORMAT = os.environ.get("SUDO_LABEL_FORMAT", LABEL_FORMAT[0])

# Lưu source các cell để notebook tạo worker DDP độc lập.
WORKER_CELLS = {}
def remember_worker_cell(name):
    source = get_ipython().history_manager.input_hist_raw[-1]
    markers = (f"remember_worker_cell('{name}')", f'remember_worker_cell("{name}")')
    marker = next((item for item in markers if source.rstrip().endswith(item)), None)
    assert marker is not None, f"Không đọc được cell {name}; chạy lại notebook từ đầu."
    WORKER_CELLS[name] = source[:source.rfind(marker)]
remember_worker_cell('settings')
'''


NEW_HELPERS_IN_CELL12 = '''
def _eval_dtype():
    return (torch.bfloat16
            if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported())
            else torch.float16)

def _load_tokenizer(model_source=None):
    src = model_source or STUDENT_MODEL
    kwargs = {'use_fast': True}
    rev = globals().get('RESOLVED_MODEL_REVISION')
    if src == STUDENT_MODEL and rev and not Path(str(src)).exists():
        kwargs['revision'] = rev
    tok = AutoTokenizer.from_pretrained(src, **kwargs)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok

def _strip_peft_prefix(name):
    for prefix in ('base_model.model.', 'base_model.'):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name

def _lookup_lora_pattern(pattern_dict, module_name, default_val):
    if not pattern_dict:
        return default_val
    if module_name in pattern_dict:
        return pattern_dict[module_name]
    for pat, val in pattern_dict.items():
        if module_name.endswith('.' + pat) or module_name == pat or re.search(pat, module_name):
            return val
    return default_val

def _merge_lora_adapter_inplace(model, adapter_dir):
    """Pure-PyTorch FP16/BF16 LoRA merge (no PeftModel.from_pretrained / no torchao import)."""
    ckpt = Path(adapter_dir)
    cfg = json.loads((ckpt / 'adapter_config.json').read_text(encoding='utf-8'))
    if cfg.get('use_dora'):
        raise NotImplementedError('Pure-PyTorch LoRA merger does not support DoRA adapters.')
    r_default = int(cfg['r'])
    alpha_default = float(cfg['lora_alpha'])
    use_rslora = bool(cfg.get('use_rslora', False))
    fan_in_fan_out = bool(cfg.get('fan_in_fan_out', False))
    rank_pattern = cfg.get('rank_pattern') or {}
    alpha_pattern = cfg.get('alpha_pattern') or {}

    st_path = ckpt / 'adapter_model.safetensors'
    bin_path = ckpt / 'adapter_model.bin'
    if st_path.exists():
        from safetensors.torch import load_file as _st_load_file
        state = _st_load_file(str(st_path), device='cpu')
    elif bin_path.exists():
        try:
            state = torch.load(str(bin_path), map_location='cpu', weights_only=True)
        except TypeError:
            state = torch.load(str(bin_path), map_location='cpu')
    else:
        raise FileNotFoundError(f'Không tìm thấy adapter_model.safetensors hoặc adapter_model.bin trong {ckpt}')

    lora_a_re = re.compile(r'^(?P<mod>.+)\.lora_A(?:\.(?P<ad>[^.]+))?\.weight$')
    lora_b_re = re.compile(r'^(?P<mod>.+)\.lora_B(?:\.(?P<ad>[^.]+))?\.weight$')
    lora_b_bias_re = re.compile(r'^(?P<mod>.+)\.lora_B(?:\.(?P<ad>[^.]+))?\.bias$')
    mts_re = re.compile(r'^(?P<mod>.+)\.modules_to_save(?:\.[^.]+)?\.(?P<param>weight|bias)$')

    all_keys = set(state.keys())
    lora_a_map = {}
    lora_b_map = {}
    lora_b_bias_map = {}
    mts_keys = []
    other_keys = []

    for k in sorted(all_keys):
        m = lora_a_re.match(k)
        if m:
            lora_a_map[(m.group('mod'), m.group('ad') or '')] = k
            continue
        m = lora_b_re.match(k)
        if m:
            lora_b_map[(m.group('mod'), m.group('ad') or '')] = k
            continue
        m = lora_b_bias_re.match(k)
        if m:
            lora_b_bias_map[(m.group('mod'), m.group('ad') or '')] = k
            continue
        m = mts_re.match(k)
        if m:
            mts_keys.append((k, m.group('mod'), m.group('param')))
            continue
        other_keys.append(k)

    if set(lora_a_map.keys()) != set(lora_b_map.keys()):
        only_a = sorted(set(lora_a_map.keys()) - set(lora_b_map.keys()))
        only_b = sorted(set(lora_b_map.keys()) - set(lora_a_map.keys()))
        raise ValueError(f'LoRA A/B mismatch: only_A={only_a[:5]}, only_B={only_b[:5]}')
    if not lora_a_map and not mts_keys:
        raise ValueError(f'Adapter không có tensor LoRA hoặc modules_to_save nào: {ckpt}')

    consumed = set()
    applied_pairs = 0
    applied_biases = 0
    applied_saved = 0

    with torch.no_grad():
        for pair_id in sorted(lora_a_map.keys()):
            raw_mod, _ad = pair_id
            ka = lora_a_map[pair_id]
            kb = lora_b_map[pair_id]
            module_name = _strip_peft_prefix(raw_mod)
            layer = model.get_submodule(module_name)
            r_mod = int(_lookup_lora_pattern(rank_pattern, module_name, r_default))
            alpha_mod = float(_lookup_lora_pattern(alpha_pattern, module_name, alpha_default))
            scale = alpha_mod / (math.sqrt(r_mod) if use_rslora else float(r_mod))

            a_t = state[ka].float()
            b_t = state[kb].float()
            delta = (b_t @ a_t) * scale
            if fan_in_fan_out:
                delta = delta.T
            if delta.shape != layer.weight.shape:
                raise ValueError(
                    f'LoRA shape mismatch at {module_name}: delta={tuple(delta.shape)} vs weight={tuple(layer.weight.shape)}'
                )
            merged = layer.weight.detach().float().cpu()
            merged.add_(delta)
            layer.weight.data.copy_(merged.to(device=layer.weight.device, dtype=layer.weight.dtype))
            consumed.add(ka)
            consumed.add(kb)
            applied_pairs += 1

            if pair_id in lora_b_bias_map:
                k_bias = lora_b_bias_map[pair_id]
                b_delta = state[k_bias].float() * scale
                if getattr(layer, 'bias', None) is None:
                    layer.bias = torch.nn.Parameter(
                        b_delta.to(device=layer.weight.device, dtype=layer.weight.dtype),
                        requires_grad=False,
                    )
                else:
                    if b_delta.shape != layer.bias.shape:
                        raise ValueError(f'LoRA bias shape mismatch at {module_name}')
                    merged_b = layer.bias.detach().float().cpu()
                    merged_b.add_(b_delta)
                    layer.bias.data.copy_(merged_b.to(device=layer.bias.device, dtype=layer.bias.dtype))
                consumed.add(k_bias)
                applied_biases += 1

        for pair_id, k_bias in sorted(lora_b_bias_map.items()):
            if k_bias not in consumed:
                raise ValueError(f'Unmatched LoRA bias key: {k_bias}')

        for k, raw_mod, param_name in mts_keys:
            module_name = _strip_peft_prefix(raw_mod)
            layer = model.get_submodule(module_name)
            param = getattr(layer, param_name, None)
            if param is None:
                raise ValueError(f'modules_to_save target missing: {module_name}.{param_name}')
            src_t = state[k]
            if src_t.shape != param.shape:
                raise ValueError(f'modules_to_save shape mismatch at {module_name}.{param_name}')
            param.data.copy_(src_t.to(device=param.device, dtype=param.dtype))
            consumed.add(k)
            applied_saved += 1

        for k in other_keys:
            if cfg.get('bias', 'none') != 'none' and k.endswith('.bias'):
                module_name = _strip_peft_prefix(k[:-len('.bias')])
                layer = model.get_submodule(module_name)
                if getattr(layer, 'bias', None) is None or state[k].shape != layer.bias.shape:
                    raise ValueError(f'Base bias mismatch at {k}')
                layer.bias.data.copy_(state[k].to(device=layer.bias.device, dtype=layer.bias.dtype))
                consumed.add(k)
                applied_biases += 1

    unmatched = sorted(all_keys - consumed)
    assert applied_pairs == len(lora_a_map) == len(lora_b_map), (
        f'LoRA pair count mismatch: applied={applied_pairs}, A={len(lora_a_map)}, B={len(lora_b_map)}'
    )
    assert not unmatched, f'Unmatched adapter keys (refusing silent drop): {unmatched[:10]}'
    del state
    print(f'Pure-PyTorch FP16 LoRA merge OK: {applied_pairs}/{len(lora_a_map)} pairs'
          f' (+{applied_biases} bias, +{applied_saved} modules_to_save) from {ckpt}', flush=True)
    return {'applied_pairs': applied_pairs, 'applied_biases': applied_biases, 'applied_saved': applied_saved}

def load_student_merged_fp16(adapter):
    """Load unquantized FP16/BF16 base weights and pure-PyTorch merge LoRA adapter (no PeftModel/torchao)."""
    dtype = _eval_dtype()
    ckpt = Path(adapter) if adapter else None
    is_adapter = bool(ckpt and (ckpt / 'adapter_config.json').exists())
    if is_adapter:
        declared = json.loads((ckpt / 'adapter_config.json').read_text(encoding='utf-8')).get('base_model_name_or_path')
        if not declared or declared == STUDENT_MODEL:
            model_source = STUDENT_MODEL
        elif Path(declared).exists():
            model_source = declared
        else:
            raise ValueError(f'Không tìm thấy base model của adapter: {declared}')
    else:
        model_source = str(ckpt) if ckpt else STUDENT_MODEL
    tok = _load_tokenizer(model_source)
    load_kwargs = {
        'torch_dtype': dtype,
        'low_cpu_mem_usage': True,
        'device_map': {'': LOCAL_RANK},
        'attn_implementation': 'sdpa',
    }
    rev = globals().get('RESOLVED_MODEL_REVISION')
    if model_source == STUDENT_MODEL and rev and not Path(str(model_source)).exists():
        load_kwargs['revision'] = rev
    model = AutoModelForCausalLM.from_pretrained(model_source, **load_kwargs)
    if is_adapter:
        _merge_lora_adapter_inplace(model, ckpt)
    model.eval()
    model.config.use_cache = True
    return model, tok

def swap_test_row(row):
    """Swap Review 1 <-> Review 2 for post-hoc order-consistency diagnostics (never alters standard Test eval)."""
    swapped = dict(row)
    swapped['reviewText_1'], swapped['reviewText_2'] = row['reviewText_2'], row['reviewText_1']
    swapped['input'] = (f'Review 1:\\n{shorten_review(swapped["reviewText_1"])}\\n\\n'
                        f'Review 2:\\n{shorten_review(swapped["reviewText_2"])}')
    return swapped

def _flip_parsed_val(val):
    if val == 1:
        return -1
    if val == -1:
        return 1
    return val

def compute_swap_consistency(rows, orig_preds, swapped_preds):
    """Measure R1<->R2 order-inconsistency rate of V3.1 predictions on Test."""
    assert len(rows) == len(orig_preds) == len(swapped_preds)
    total_pairs = len(rows)
    total_slots = total_pairs * len(ASPECTS)
    inconsistent_slots = 0
    inconsistent_pairs = 0
    per_aspect = {a: {'inconsistent': 0, 'total': total_pairs} for a in ASPECTS}
    swapped_mapped_preds = []
    for pred1, pred2 in zip(orig_preds, swapped_preds):
        p1 = parse_labels(pred1)
        p2 = parse_labels(pred2)
        pair_bad = False
        mapped_parts = []
        for a in ASPECTS:
            v1 = p1[a]
            v2_flipped = _flip_parsed_val(p2[a])
            if v1 == 'INVALID' or v2_flipped == 'INVALID' or v1 != v2_flipped:
                inconsistent_slots += 1
                per_aspect[a]['inconsistent'] += 1
                pair_bad = True
            mapped_parts.append(f'{a}={render_label(v2_flipped)}' if v2_flipped != 'INVALID' else f'{a}=INVALID')
        if pair_bad:
            inconsistent_pairs += 1
        swapped_mapped_preds.append(' '.join(mapped_parts))
    swapped_metric = score_predictions(rows, swapped_mapped_preds)
    return {
        'total_pairs': total_pairs,
        'total_slots': total_slots,
        'inconsistent_pairs': inconsistent_pairs,
        'inconsistent_slots': inconsistent_slots,
        'pair_inconsistency_rate': round(inconsistent_pairs / max(1, total_pairs), 4),
        'slot_inconsistency_rate': round(inconsistent_slots / max(1, total_slots), 4),
        'swapped_macro_class_f1': round(float(swapped_metric['f1_macro_class']), 4),
        'swapped_pair_exact_match': round(float(swapped_metric['pair_exact_match_accuracy']), 4),
        'per_aspect': {
            a: {
                'inconsistent': per_aspect[a]['inconsistent'],
                'total': per_aspect[a]['total'],
                'inconsistency_rate': round(per_aspect[a]['inconsistent'] / max(1, per_aspect[a]['total']), 4),
            }
            for a in ASPECTS
        },
    }
'''


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Expected 1 occurrence of [{label}], found {count}")
    return text.replace(old, new, 1)


def _patch_cell6(src: str) -> str:
    src = _replace_once(
        src,
        "import re,gc,json,math,hashlib,random,time,unicodedata",
        "import copy,re,gc,json,math,hashlib,random,time,unicodedata",
        "cell6_imports",
    )
    # Pin MODEL_REVISION once on main process and pass through SUDO_RESOLVED_MODEL_REVISION to workers.
    pin_snippet = (
        "_env_rev = os.environ.get('SUDO_RESOLVED_MODEL_REVISION', '').strip()\n"
        "if _env_rev and re.fullmatch(r'[a-f0-9]{40}', _env_rev):\n"
        "    RESOLVED_MODEL_REVISION = _env_rev\n"
        "    MODEL_REVISION = _env_rev\n"
        "elif 'RESOLVED_MODEL_REVISION' not in globals() or RESOLVED_MODEL_REVISION in (None, '', 'main'):\n"
        "    if not Path(str(STUDENT_MODEL)).exists():\n"
        "        try:\n"
        "            from huggingface_hub import HfApi as _HfApi\n"
        "            _sha = _HfApi().model_info(STUDENT_MODEL, revision=globals().get('MODEL_REVISION') or 'main').sha\n"
        "            if _sha and re.fullmatch(r'[a-f0-9]{40}', str(_sha)):\n"
        "                RESOLVED_MODEL_REVISION = str(_sha)\n"
        "                MODEL_REVISION = RESOLVED_MODEL_REVISION\n"
        "        except Exception as _exc:\n"
        "            print('WARNING: Hub revision auto-resolve skipped:', _exc, flush=True)\n"
        "print('Student model:',STUDENT_MODEL,'| revision:',globals().get('RESOLVED_MODEL_REVISION'),'| QUANT_4BIT:',QUANT_4BIT)"
    )
    src = _replace_once(
        src,
        "print('Student model:',STUDENT_MODEL,'| QUANT_4BIT:',QUANT_4BIT)",
        pin_snippet,
        "cell6_revision_pin",
    )
    return src


def _patch_cell10(src: str) -> str:
    src = _replace_once(
        src,
        "    def number(value):return f'{value:.4f}' if isinstance(value,(float,int)) else '—'",
        "    def number(value):return f'{value:.4f}' if isinstance(value,(float,int)) and not math.isnan(value) else '—'",
        "cell10_result_html_number",
    )
    src = _replace_once(
        src,
        "        print(f'Gold-label CE={loss:.4f} | pair exact match={metric.get(\"pair_exact_match_accuracy\",float(\"nan\")):.4f} | invalid pairs={metric.get(\"invalid_count\",0)}')",
        "        loss_str=f'{loss:.4f}' if (isinstance(loss,(float,int)) and not math.isnan(loss)) else 'skipped'\n"
        "        print(f'Gold-label CE={loss_str} | pair exact match={metric.get(\"pair_exact_match_accuracy\",float(\"nan\")):.4f} | invalid pairs={metric.get(\"invalid_count\",0)}')",
        "cell10_show_result_loss",
    )
    return src


def _patch_cell12(src: str) -> str:
    # 1. Inject FP16 merged loader + swap consistency helpers right after STUDENT_REVIEW_REVISION.
    src = _replace_once(
        src,
        "STUDENT_REVIEW_REVISION='student-review-20261106'",
        "STUDENT_REVIEW_REVISION='student-v3.1-new-20261209'\n" + NEW_HELPERS_IN_CELL12,
        "cell12_helpers",
    )

    # 2. Pass RESOLVED_MODEL_REVISION into load_student as well.
    old_load = """def load_student(adapter=None, train=False):
    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL, use_fast=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if (torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype) if QUANT_4BIT else None
    ckpt=Path(adapter) if adapter else None
    is_adapter=bool(ckpt and (ckpt/'adapter_config.json').exists())
    if is_adapter:
        declared=json.loads((ckpt/'adapter_config.json').read_text()).get('base_model_name_or_path')
        if not declared or declared==STUDENT_MODEL:model_source=STUDENT_MODEL
        elif Path(declared).exists():model_source=declared
        else:raise ValueError(f'Không tìm thấy base model của adapter: {declared}')
    else:model_source=str(ckpt) if ckpt else STUDENT_MODEL
    model = AutoModelForCausalLM.from_pretrained(model_source, quantization_config=quant,
              dtype=dtype, device_map={'':LOCAL_RANK})"""
    new_load = """def load_student(adapter=None, train=False):
    dtype = _eval_dtype()
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype) if QUANT_4BIT else None
    ckpt=Path(adapter) if adapter else None
    is_adapter=bool(ckpt and (ckpt/'adapter_config.json').exists())
    if is_adapter:
        declared=json.loads((ckpt/'adapter_config.json').read_text()).get('base_model_name_or_path')
        if not declared or declared==STUDENT_MODEL:model_source=STUDENT_MODEL
        elif Path(declared).exists():model_source=declared
        else:raise ValueError(f'Không tìm thấy base model của adapter: {declared}')
    else:model_source=str(ckpt) if ckpt else STUDENT_MODEL
    tok = _load_tokenizer(model_source)
    load_kwargs = {'quantization_config': quant, 'dtype': dtype, 'device_map': {'': LOCAL_RANK}}
    rev = globals().get('RESOLVED_MODEL_REVISION')
    if model_source == STUDENT_MODEL and rev and not Path(str(model_source)).exists():
        load_kwargs['revision'] = rev
    model = AutoModelForCausalLM.from_pretrained(model_source, **load_kwargs)"""
    src = _replace_once(src, old_load, new_load, "cell12_load_student")

    # 3. Relax fixed_training_budget so arbitrary batch_size / gradient_accumulation never crash.
    old_budget = """def fixed_training_budget(pair_count):
    block=TRAIN_BATCH_SIZE*GRAD_ACCUM_STEPS*NUM_GPUS
    if pair_count<=0 or pair_count%block:
        raise ValueError(f'V3.1 không duplicate/drop pair để padding: {pair_count} pairs phải chia hết '
                         f'effective batch {block}. Giữ batch=1, accumulation=4, 2 GPUs với 3320 pairs; '
                         'smoke test dùng DATA_LIMITS train=8 hoặc 16.')
    steps=pair_count//block
    return {'unique_pairs_per_epoch':pair_count,'gold_examples_per_epoch':pair_count,
            'total_training_examples':pair_count,'ddp_padding_examples':0,
            'batches_per_rank_per_epoch':pair_count//(NUM_GPUS*TRAIN_BATCH_SIZE),
            'optimizer_steps_per_epoch':steps,
            'effective_total_optimizer_steps':steps*TRAIN['epochs']['rationale'],
            'effective_batch_size':block}"""
    new_budget = """def fixed_training_budget(pair_count):
    block=max(1, int(TRAIN_BATCH_SIZE)*int(GRAD_ACCUM_STEPS)*int(NUM_GPUS))
    if pair_count<=0:
        raise ValueError(f'pair_count phải > 0, nhận {pair_count}')
    exact_div=(pair_count%block==0)
    if not exact_div:
        print(f'WARNING: {pair_count} pairs không chia hết cho effective batch {block}; '
              f'dùng ceil steps (không assert lỗi).', flush=True)
    batches_per_rank=math.ceil(math.ceil(pair_count/NUM_GPUS)/TRAIN_BATCH_SIZE)
    steps=math.ceil(batches_per_rank/GRAD_ACCUM_STEPS)
    return {'unique_pairs_per_epoch':pair_count,'gold_examples_per_epoch':pair_count,
            'total_training_examples':pair_count,'ddp_padding_examples':0,
            'batches_per_rank_per_epoch':batches_per_rank,
            'optimizer_steps_per_epoch':steps,
            'effective_total_optimizer_steps':steps*TRAIN['epochs']['rationale'],
            'effective_batch_size':block,'exact_divisible':exact_div}"""
    src = _replace_once(src, old_budget, new_budget, "cell12_fixed_training_budget")

    # 4. Relax TrainingAuditCallback hard crash when user picks non-divisible batch_size.
    src = _replace_once(
        src,
        "        if not record['budget_pass']:raise RuntimeError('V3.1 training exposure/update audit failed; see training_audit.json.')",
        "        if not record['budget_pass']:\n"
        "            if self.report['preflight']['expected_budget'].get('exact_divisible', True):\n"
        "                raise RuntimeError('V3.1 training exposure/update audit failed; see training_audit.json.')\n"
        "            print('WARNING: non-divisible batch size; budget_pass=False logged in training_audit.json.', flush=True)",
        "cell12_audit_relax",
    )

    # 5. Short-circuit gold_label_loss when EVAL['loss_samples'] == 0.
    old_gll = """@torch.inference_mode()
def gold_label_loss(model,tok,rows,task='label',return_counts=False):
    subset=rows[:EVAL['loss_samples']] if EVAL['loss_samples'] is not None else rows
    if not subset: return (0.0,0) if return_counts else float('nan')"""
    new_gll = """@torch.inference_mode()
def gold_label_loss(model,tok,rows,task='label',return_counts=False):
    limit=EVAL.get('loss_samples', 0)
    if limit == 0:
        return (0.0,0) if return_counts else float('nan')
    subset=rows[:limit] if limit is not None else rows
    if not subset: return (0.0,0) if return_counts else float('nan')"""
    src = _replace_once(src, old_gll, new_gll, "cell12_gold_label_loss")

    # 6. Upgrade predict_labels: fix silent KV-cache disable during GC + length-sorted batched generate + clean greedy config.
    old_pred = """@torch.inference_mode()
def predict_labels(model,tok,rows,task='label',progress_path=None):
    was_training=model.training; model.eval(); outputs=[]
    old_side=tok.padding_side; tok.padding_side='left'
    try:
        for start in range(0,len(rows),EVAL_BATCH_SIZE):
            batch=rows[start:start+EVAL_BATCH_SIZE]
            system=LABEL_FIRST_SYSTEM if task=='label_first' else LABEL_SYSTEM
            users=[label_first_user(r) if task=='label_first' else label_user(r) for r in batch]
            prompts=[chat_prompt(tok,system,u) for u in users]
            raw_ids=tok(prompts,add_special_tokens=False,truncation=False)['input_ids']
            oversized=[(row['id'],len(tokens)) for row,tokens in zip(batch,raw_ids)
                       if len(tokens)>MAX_INPUT_TOKENS]
            if oversized:
                raise ValueError(f'Inference prompt vượt max_input_tokens={MAX_INPUT_TOKENS}: '
                                 f'{oversized[:5]}. Tăng giới hạn hoặc giảm max_review_chars.')
            ids=tok(prompts,padding=True,truncation=False,add_special_tokens=False,
                    return_tensors='pt').to(model.device)
            generated=model.generate(**ids,max_new_tokens=MAX_LABEL_NEW_TOKENS,do_sample=False,
                       pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id,use_cache=True)
            outputs.extend(tok.batch_decode(generated[:,ids['input_ids'].shape[1]:],skip_special_tokens=True))
            if progress_path is not None:Path(progress_path).write_text(str(len(outputs)))
    finally:
        tok.padding_side=old_side
        if was_training: model.train()
    return outputs"""
    new_pred = """@torch.inference_mode()
def predict_labels(model,tok,rows,task='label',progress_path=None):
    if not rows:
        return []
    raw_model=getattr(model,'module',model)
    inner=raw_model.get_base_model() if hasattr(raw_model,'get_base_model') else raw_model
    was_training=raw_model.training
    prev_use_cache=getattr(raw_model.config,'use_cache',None)
    inner_prev_cache=getattr(inner.config,'use_cache',None) if hasattr(inner,'config') else None
    was_gc=bool(getattr(raw_model,'is_gradient_checkpointing',False) or getattr(inner,'is_gradient_checkpointing',False))
    old_side=tok.padding_side
    system=LABEL_FIRST_SYSTEM if task=='label_first' else LABEL_SYSTEM
    prompts=[chat_prompt(tok,system,(label_first_user(r) if task=='label_first' else label_user(r))) for r in rows]
    raw_ids=tok(prompts,add_special_tokens=False,truncation=False)['input_ids']
    oversized=[(row['id'],len(tokens)) for row,tokens in zip(rows,raw_ids) if len(tokens)>MAX_INPUT_TOKENS]
    if oversized:
        raise ValueError(f'Inference prompt vượt max_input_tokens={MAX_INPUT_TOKENS}: '
                         f'{oversized[:5]}. Tăng giới hạn hoặc giảm max_review_chars.')
    # Sắp xếp giảm dần theo độ dài prompt: giảm left-padding thừa & lộ OOM ngay batch đầu nếu có.
    order=sorted(range(len(rows)),key=lambda i:len(raw_ids[i]),reverse=True)
    outputs=[None]*len(rows)
    done=0
    dtype=_eval_dtype()
    gen_cfg=copy.deepcopy(raw_model.generation_config)
    gen_cfg.do_sample=False
    gen_cfg.num_beams=1
    gen_cfg.temperature=1.0
    gen_cfg.top_p=1.0
    gen_cfg.top_k=50
    if hasattr(gen_cfg,'typical_p'):
        gen_cfg.typical_p=1.0
    if hasattr(gen_cfg,'min_p'):
        gen_cfg.min_p=None
    gen_cfg.max_new_tokens=MAX_LABEL_NEW_TOKENS
    gen_cfg.pad_token_id=tok.pad_token_id
    gen_cfg.eos_token_id=tok.eos_token_id
    gen_cfg.use_cache=True
    try:
        raw_model.eval()
        if was_gc:
            if hasattr(raw_model,'gradient_checkpointing_disable'):
                raw_model.gradient_checkpointing_disable()
            elif hasattr(inner,'gradient_checkpointing_disable'):
                inner.gradient_checkpointing_disable()
        raw_model.config.use_cache=True
        if hasattr(inner,'config'):
            inner.config.use_cache=True
        tok.padding_side='left'
        batch_sz=max(1,int(EVAL_BATCH_SIZE))
        for start in range(0,len(order),batch_sz):
            idx_batch=order[start:start+batch_sz]
            batch_prompts=[prompts[i] for i in idx_batch]
            ids=tok(batch_prompts,padding=True,truncation=False,add_special_tokens=False,
                    return_tensors='pt').to(raw_model.device)
            with torch.autocast('cuda',dtype=dtype):
                generated=raw_model.generate(**ids,generation_config=gen_cfg)
            decoded=tok.batch_decode(generated[:,ids['input_ids'].shape[1]:],skip_special_tokens=True)
            for orig_idx,text in zip(idx_batch,decoded):
                outputs[orig_idx]=text
            done+=len(idx_batch)
            if progress_path is not None:
                Path(progress_path).write_text(str(done))
    finally:
        tok.padding_side=old_side
        if prev_use_cache is not None:
            raw_model.config.use_cache=prev_use_cache
        if inner_prev_cache is not None and hasattr(inner,'config'):
            inner.config.use_cache=inner_prev_cache
        if was_gc:
            if hasattr(raw_model,'gradient_checkpointing_enable'):
                raw_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            elif hasattr(inner,'gradient_checkpointing_enable'):
                inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            old_hook=getattr(inner,'_require_grads_hook',None)
            if old_hook is not None:
                old_hook.remove()
            if hasattr(raw_model,'enable_input_require_grads'):
                raw_model.enable_input_require_grads()
        if was_training:
            raw_model.train()
    assert all(x is not None for x in outputs), 'Thiếu prediction sau khi sắp xếp lại thứ tự.'
    return outputs"""
    src = _replace_once(src, old_pred, new_pred, "cell12_predict_labels")

    # 6b. Make inference_report & ValidationCallback JSON writes safe for None/NaN gold_label_ce.
    src = _replace_once(
        src,
        "        assert predictions is not None and precomputed_loss is not None\n"
        "        pred=predictions;loss=precomputed_loss;runtime=precomputed_runtime",
        "        assert predictions is not None\n"
        "        pred=predictions;loss=precomputed_loss;runtime=precomputed_runtime",
        "cell12_inf_report_precomp",
    )
    src = _replace_once(
        src,
        "        print(f'{name}: gold-label CE={loss:.4f}')",
        "        loss_str=f'{loss:.4f}' if (isinstance(loss,(float,int)) and not math.isnan(loss)) else 'skipped'\n"
        "        print(f'{name}: gold-label CE={loss_str}')",
        "cell12_inf_report_print",
    )
    src = _replace_once(
        src,
        "            epoch_path=self.adapter_path.parent/f'validation_epoch_{state.epoch:.0f}'\n"
        "            write_json(epoch_path.with_suffix('.json'),{\n"
        "                'run_id':os.environ.get('SUDO_RUN_ID'),'strategy':self.adapter_path.parent.name,\n"
        "                'epoch':float(state.epoch),'global_step':int(state.global_step),'gold_label_ce':loss,'metrics':metric,'samples':samples})\n"
        "            save_result_tables(epoch_path,f'{self.adapter_path.parent.name} | validation epoch {state.epoch:.0f}',metric,loss,samples)\n"
        "            self.history.append({'epoch':float(state.epoch),'global_step':int(state.global_step),'accuracy':metric['accuracy'],\n"
        "                                 'pair_exact_match_accuracy':metric['pair_exact_match_accuracy'],\n"
        "                                 'metrics':metric,'macro_class_f1':score,\n"
        "                                 'micro_f1':float(metric['f1_micro']),'gold_label_ce':loss,\n"
        "                                 'inference':metric['inference']})",
        "            loss_json=None if (loss is None or (isinstance(loss,float) and math.isnan(loss))) else float(loss)\n"
        "            epoch_path=self.adapter_path.parent/f'validation_epoch_{state.epoch:.0f}'\n"
        "            write_json(epoch_path.with_suffix('.json'),{\n"
        "                'run_id':os.environ.get('SUDO_RUN_ID'),'strategy':self.adapter_path.parent.name,\n"
        "                'epoch':float(state.epoch),'global_step':int(state.global_step),'gold_label_ce':loss_json,'metrics':metric,'samples':samples})\n"
        "            save_result_tables(epoch_path,f'{self.adapter_path.parent.name} | validation epoch {state.epoch:.0f}',metric,loss_json,samples)\n"
        "            self.history.append({'epoch':float(state.epoch),'global_step':int(state.global_step),'accuracy':metric['accuracy'],\n"
        "                                 'pair_exact_match_accuracy':metric['pair_exact_match_accuracy'],\n"
        "                                 'metrics':metric,'macro_class_f1':score,\n"
        "                                 'micro_f1':float(metric['f1_micro']),'gold_label_ce':loss_json,\n"
        "                                 'inference':metric['inference']})",
        "cell12_val_json_nan_safe",
    )

    # 7. Lightweight per-epoch LoRA checkpoint save inside ValidationCallback (replaces heavy 1.5 GB HF save).
    old_val_save = """            if score>self.best:
                self.best=score;model.save_pretrained(self.adapter_path)
                self.tok.save_pretrained(self.adapter_path)
                write_json(self.adapter_path/'checkpoint_metadata.json',{
                    **fixed_budget_metadata(),'student_model':STUDENT_MODEL,
                    'label_format':ACTIVE_LABEL_FORMAT,'seed':SEED,'data_hash':DATA_HASH,
                    'epoch':float(state.epoch),'global_step':int(state.global_step),
                    'selection_split':'val','selection_metric':'macro_class_f1',
                    'validation_macro_class_f1':score,'quant_4bit':QUANT_4BIT,
                    'num_gpus':NUM_GPUS,'train_settings':TRAIN,
                    'run_id':os.environ.get('SUDO_RUN_ID'),'checkpoint_type':'best_lora_adapter'})"""
    new_val_save = """            from datetime import datetime,timezone
            raw_save_model=getattr(model,'module',model)
            ep_label=f'{float(state.epoch):g}'
            ep_dir=Path(OUTPUT_DIR)/'checkpoints'/f'epoch_{ep_label}'
            ep_dir.mkdir(parents=True,exist_ok=True)
            raw_save_model.save_pretrained(ep_dir)
            self.tok.save_pretrained(ep_dir)
            ep_meta={**fixed_budget_metadata(),'path':str(ep_dir),'student_model':STUDENT_MODEL,
                     'model_revision':globals().get('RESOLVED_MODEL_REVISION'),
                     'label_format':ACTIVE_LABEL_FORMAT,'strategy':self.adapter_path.parent.name,
                     'epoch':float(state.epoch),'global_step':int(state.global_step),
                     'saved_at':datetime.now(timezone.utc).isoformat(),'timezone':'UTC',
                     'run_id':os.environ.get('SUDO_RUN_ID'),
                     'checkpoint_policy':'lightweight_lora_per_epoch_v31_new',
                     'checkpoint_type':'lora_adapter_only',
                     'quant_4bit':QUANT_4BIT,'num_gpus':NUM_GPUS,
                     'train_settings':TRAIN,'seed':SEED,'selection_seed':globals().get('SELECTION_SEED',SEED),
                     'data_hash':DATA_HASH,'validation_macro_class_f1':score,
                     'validation_gold_label_ce':None if (loss is None or math.isnan(loss)) else float(loss)}
            write_json(ep_dir/'checkpoint_metadata.json',ep_meta)
            self.epoch_checkpoints.append(ep_meta)
            print(f'EPOCH LORA CHECKPOINT (lightweight): {ep_dir} | Val F1={score:.4f}',flush=True)
            if score>self.best:
                self.best=score;raw_save_model.save_pretrained(self.adapter_path)
                self.tok.save_pretrained(self.adapter_path)
                write_json(self.adapter_path/'checkpoint_metadata.json',{
                    **fixed_budget_metadata(),'student_model':STUDENT_MODEL,
                    'model_revision':globals().get('RESOLVED_MODEL_REVISION'),
                    'label_format':ACTIVE_LABEL_FORMAT,'seed':SEED,
                    'selection_seed':globals().get('SELECTION_SEED',SEED),'data_hash':DATA_HASH,
                    'epoch':float(state.epoch),'global_step':int(state.global_step),
                    'selection_split':'val','selection_metric':'macro_class_f1',
                    'validation_macro_class_f1':score,'quant_4bit':QUANT_4BIT,
                    'num_gpus':NUM_GPUS,'train_settings':TRAIN,
                    'run_id':os.environ.get('SUDO_RUN_ID'),'checkpoint_type':'best_lora_adapter'})"""
    src = _replace_once(src, old_val_save, new_val_save, "cell12_val_save")

    # Initialize self.epoch_checkpoints in ValidationCallback.__init__
    src = _replace_once(
        src,
        "        self.best=-1.0; self.history=[]",
        "        self.best=-1.0; self.history=[]; self.epoch_checkpoints=[]",
        "cell12_val_init",
    )

    # 8. In train_run: save_strategy='no' (no 1.5 GB optimizer.pt), use callback.epoch_checkpoints, relax batch asserts.
    src = _replace_once(
        src,
        "         save_strategy='epoch',save_total_limit=None,save_only_model=False,report_to='none',remove_unused_columns=False,",
        "         save_strategy='no',save_total_limit=None,save_only_model=True,report_to='none',remove_unused_columns=False,",
        "cell12_save_strategy",
    )
    src = _replace_once(
        src,
        """    callback=ValidationCallback(tok,adapter_path,validation_task)
    checkpoint_callback=EpochCheckpointCallback(tok,name,callback)
    audit_callback=TrainingAuditCallback()
    trainer_class=RationaleFixedPairTrainer
    trainer=trainer_class(model=model,args=args,train_dataset=Dataset.from_list(encoded),
                    data_collator=ResponseCollator(tok),audit_pair_count=len(encoded),
                    callbacks=[NotebookProgressCallback(),audit_callback,callback,checkpoint_callback])
    audit_callback.trainer=trainer;audit_callback.report=audit_report
    batches=len(trainer.get_train_dataloader())
    assert batches==budget['batches_per_rank_per_epoch'],(batches,budget)
    print('TRAIN batches/rank/epoch:',batches,'| updates/epoch:',budget['optimizer_steps_per_epoch'],
          '| total updates:',budget['effective_total_optimizer_steps'],flush=True)
    train_output=trainer.train()
    assert trainer.state.global_step==budget['effective_total_optimizer_steps'],(trainer.state.global_step,budget)
    assert all(item['global_step']==round(item['epoch'])*budget['optimizer_steps_per_epoch']
               for item in callback.history)""",
        """    callback=ValidationCallback(tok,adapter_path,validation_task)
    audit_callback=TrainingAuditCallback()
    trainer_class=RationaleFixedPairTrainer
    trainer=trainer_class(model=model,args=args,train_dataset=Dataset.from_list(encoded),
                    data_collator=ResponseCollator(tok),audit_pair_count=len(encoded),
                    callbacks=[NotebookProgressCallback(),audit_callback,callback])
    audit_callback.trainer=trainer;audit_callback.report=audit_report
    batches=len(trainer.get_train_dataloader())
    if batches!=budget['batches_per_rank_per_epoch']:
        print(f'WARNING: dataloader batches={batches} != expected {budget["batches_per_rank_per_epoch"]}',flush=True)
    print('TRAIN batches/rank/epoch:',batches,'| updates/epoch:',budget['optimizer_steps_per_epoch'],
          '| total updates:',budget['effective_total_optimizer_steps'],flush=True)
    train_output=trainer.train()
    if trainer.state.global_step!=budget['effective_total_optimizer_steps']:
        print(f'WARNING: global_step={trainer.state.global_step} != expected {budget["effective_total_optimizer_steps"]}',flush=True)""",
        "cell12_trainer_callbacks",
    )
    src = _replace_once(
        src,
        "**fixed_budget_metadata(),'checkpoint_policy':'every_epoch_output_root_v2',",
        "**fixed_budget_metadata(),'checkpoint_policy':'lightweight_lora_per_epoch_v31_new',",
        "cell12_train_key_ckpt_policy",
    )
    src = _replace_once(
        src,
        "                             'checkpoint_policy':'every_epoch_output_root_v2',\n"
        "                             'epoch_checkpoints':checkpoint_callback.checkpoints,",
        "                             'checkpoint_policy':'lightweight_lora_per_epoch_v31_new',\n"
        "                             'model_revision':globals().get('RESOLVED_MODEL_REVISION'),\n"
        "                             'epoch_checkpoints':callback.epoch_checkpoints,",
        "cell12_manifest_ckpts",
    )
    src = _replace_once(
        src,
        "    del trainer,model,tok,encoded,callback,checkpoint_callback,audit_callback; gc.collect(); torch.cuda.empty_cache()",
        "    del trainer,model,tok,encoded,callback,audit_callback; gc.collect(); torch.cuda.empty_cache()",
        "cell12_cleanup_del",
    )

    # 9. Use _load_tokenizer instead of raw AutoTokenizer.from_pretrained in train_run & evaluate_run.
    src = _replace_once(
        src,
        "    tok=AutoTokenizer.from_pretrained(STUDENT_MODEL,use_fast=True)",
        "    tok=_load_tokenizer()",
        "cell12_train_tok",
    )

    # 10. Upgrade evaluate_run to support MERGE_FP16_FOR_TEST + MEASURE_SWAP_CONSISTENCY cleanly.
    old_eval = """def evaluate_run(name,adapter,task='label'):
    if NUM_GPUS>1:
        pred,metric,loss=parallel_inference_report(name+' test',adapter,prepared['test'],task,'test')
    else:
        model,tok=load_student(adapter,train=False)
        pred,metric,loss=inference_report(name+' test',model,tok,prepared['test'],task)
    write_json(ROOT/name/'metrics.json',{'student_version':STUDENT_VERSION,
        'student_model':STUDENT_MODEL,'evidence_loss_weight':EVIDENCE_LOSS_WEIGHT,
        'fixed_pair_budget_hash':signature(FIXED_BUDGET_CONTEXT),'run':name,'label_format':ACTIVE_LABEL_FORMAT,
        'quant_4bit':QUANT_4BIT,
        **{key:value for key,value in metric.items() if key not in ('per_aspect','inference')},
        'micro_precision':float(metric['precision_micro']),'micro_recall':float(metric['recall_micro']),
        'micro_f1':float(metric['f1_micro']),
        'macro_class_precision':float(metric['precision_macro_class']),
        'macro_class_recall':float(metric['recall_macro_class']),
        'macro_class_f1':float(metric['f1_macro_class']),
        'macro_aspect_precision':float(metric['precision_macro_aspect']),
        'macro_aspect_recall':float(metric['recall_macro_aspect']),
        'macro_aspect_f1':float(metric['f1_macro_aspect']),
        'invalid_count':int(metric['invalid_count']),'gold_label_ce':loss,
        'inference':metric['inference'],
        'per_aspect':{a:{**metric['per_aspect'][a],'micro_precision':float(metric['per_aspect'][a]['precision_micro']),
                         'micro_recall':float(metric['per_aspect'][a]['recall_micro']),
                         'micro_f1':float(metric['per_aspect'][a]['f1_micro']),
                         'macro_precision':float(metric['per_aspect'][a]['precision_macro_class']),
                         'macro_recall':float(metric['per_aspect'][a]['recall_macro_class']),
                         'macro_f1':float(metric['per_aspect'][a]['f1_macro_class'])} for a in ASPECTS}})
    save_result_tables(ROOT/name/'test_report',name+' | TEST',metric,loss,
                       prediction_samples(AutoTokenizer.from_pretrained(STUDENT_MODEL),prepared['test'],pred,task))
    print('Test results:',ROOT/name/'metrics.json','| HTML:',ROOT/name/'test_report.html',flush=True)
    write_json(ROOT/name/'test_predictions.json',{'student_version':STUDENT_VERSION,
        'student_model':STUDENT_MODEL,'strategy':name,'fixed_pair_budget_hash':signature(FIXED_BUDGET_CONTEXT),
        'predictions':pred,'sample_hashes':[r['sample_hash'] for r in prepared['test']],'label_format':ACTIVE_LABEL_FORMAT,'quant_4bit':QUANT_4BIT})
    if NUM_GPUS==1:del model,tok; gc.collect(); torch.cuda.empty_cache()
    return metric"""
    new_eval = """def evaluate_run(name,adapter,task='label'):
    merge_fp16=bool(globals().get('MERGE_FP16_FOR_TEST',True))
    measure_swap=bool(globals().get('MEASURE_SWAP_CONSISTENCY',True))
    swapped_pred=None
    if NUM_GPUS>1:
        pred,metric,loss,swapped_pred=parallel_inference_report(
            name+' test',adapter,prepared['test'],task,'test',
            merge_fp16=merge_fp16,measure_swap_consistency=measure_swap)
    else:
        model,tok=(load_student_merged_fp16(adapter) if merge_fp16 else load_student(adapter,train=False))
        pred,metric,loss=inference_report(name+' test',model,tok,prepared['test'],task)
        if measure_swap:
            swapped_rows=[swap_test_row(r) for r in prepared['test']]
            swapped_pred=predict_labels(model,tok,swapped_rows,task)
        del model,tok; gc.collect(); torch.cuda.empty_cache()
    swap_consistency=(compute_swap_consistency(prepared['test'],pred,swapped_pred)
                      if swapped_pred is not None else None)
    if swap_consistency is not None:
        print(f"SWAP CONSISTENCY AUDIT (V3.1 post-hoc): "
              f"slot_inconsistency={swap_consistency['slot_inconsistency_rate']:.2%} "
              f"({swap_consistency['inconsistent_slots']}/{swap_consistency['total_slots']}), "
              f"pair_inconsistency={swap_consistency['pair_inconsistency_rate']:.2%} "
              f"({swap_consistency['inconsistent_pairs']}/{swap_consistency['total_pairs']}), "
              f"swapped_F1={swap_consistency['swapped_macro_class_f1']:.4f}", flush=True)
    eval_precision='unquantized_fp16_merged_weights' if merge_fp16 else ('quantized_4bit_unmerged' if QUANT_4BIT else 'unquantized_unmerged')
    loss_json=None if (loss is None or (isinstance(loss,float) and math.isnan(loss))) else float(loss)
    write_json(ROOT/name/'metrics.json',{'student_version':STUDENT_VERSION,
        'student_model':STUDENT_MODEL,'model_revision':globals().get('RESOLVED_MODEL_REVISION'),
        'seed':SEED,'selection_seed':globals().get('SELECTION_SEED',SEED),
        'evidence_loss_weight':EVIDENCE_LOSS_WEIGHT,
        'fixed_pair_budget_hash':signature(FIXED_BUDGET_CONTEXT),'run':name,'label_format':ACTIVE_LABEL_FORMAT,
        'quant_4bit':QUANT_4BIT,'evaluation_precision':eval_precision,
        **{key:value for key,value in metric.items() if key not in ('per_aspect','inference')},
        'micro_precision':float(metric['precision_micro']),'micro_recall':float(metric['recall_micro']),
        'micro_f1':float(metric['f1_micro']),
        'macro_class_precision':float(metric['precision_macro_class']),
        'macro_class_recall':float(metric['recall_macro_class']),
        'macro_class_f1':float(metric['f1_macro_class']),
        'macro_aspect_precision':float(metric['precision_macro_aspect']),
        'macro_aspect_recall':float(metric['recall_macro_aspect']),
        'macro_aspect_f1':float(metric['f1_macro_aspect']),
        'invalid_count':int(metric['invalid_count']),'gold_label_ce':loss_json,
        'inference':metric['inference'],'swap_consistency':swap_consistency,
        'per_aspect':{a:{**metric['per_aspect'][a],'micro_precision':float(metric['per_aspect'][a]['precision_micro']),
                         'micro_recall':float(metric['per_aspect'][a]['recall_micro']),
                         'micro_f1':float(metric['per_aspect'][a]['f1_micro']),
                         'macro_precision':float(metric['per_aspect'][a]['precision_macro_class']),
                         'macro_recall':float(metric['per_aspect'][a]['recall_macro_class']),
                         'macro_f1':float(metric['per_aspect'][a]['f1_macro_class'])} for a in ASPECTS}})
    save_result_tables(ROOT/name/'test_report',name+' | TEST',metric,loss,
                       prediction_samples(_load_tokenizer(),prepared['test'],pred,task))
    print('Test results:',ROOT/name/'metrics.json','| HTML:',ROOT/name/'test_report.html',flush=True)
    write_json(ROOT/name/'test_predictions.json',{'student_version':STUDENT_VERSION,
        'student_model':STUDENT_MODEL,'model_revision':globals().get('RESOLVED_MODEL_REVISION'),
        'seed':SEED,'selection_seed':globals().get('SELECTION_SEED',SEED),
        'strategy':name,'fixed_pair_budget_hash':signature(FIXED_BUDGET_CONTEXT),
        'evaluation_precision':eval_precision,
        'predictions':pred,'swapped_predictions':swapped_pred,
        'sample_hashes':[r['sample_hash'] for r in prepared['test']],
        'label_format':ACTIVE_LABEL_FORMAT,'quant_4bit':QUANT_4BIT})
    return metric"""
    src = _replace_once(src, old_eval, new_eval, "cell12_evaluate_run")
    return src


def _patch_cell16(src: str) -> str:
    # 1. Update predict worker inside STUDENT_WORKER_ENTRY for FP16 merge + optional swap diagnostic.
    old_worker_pred = """    elif mode=='predict':
        gpu=int(os.environ['SUDO_GPU_ID'])
        split=spec['split']; task=spec['task']
        shard_rows=prepared[split][gpu::NUM_GPUS]
        tick=time.perf_counter()
        model,tok=load_student(spec['adapter'],train=False)
        torch.cuda.synchronize()
        load_seconds=time.perf_counter()-tick
        torch.cuda.reset_peak_memory_stats()
        tick=time.perf_counter()
        predictions=predict_labels(model,tok,shard_rows,task,
                                   progress_path=spec['status_path'])
        torch.cuda.synchronize()
        prediction_seconds=time.perf_counter()-tick
        limit=EVAL['loss_samples']
        loss_rows=prepared[split][:limit] if limit is not None else prepared[split]
        loss_rows=loss_rows[gpu::NUM_GPUS]
        tick=time.perf_counter()
        ce_total,ce_tokens=gold_label_loss(model,tok,loss_rows,task,return_counts=True)
        torch.cuda.synchronize()
        ce_seconds=time.perf_counter()-tick
        usage=gpu_metrics()
        write_json(spec['output_path'],{
            'gpu_id':gpu,'split':split,'data_hash':DATA_HASH,
            'indices':list(range(gpu,len(prepared[split]),NUM_GPUS)),
            'predictions':predictions,'ce_total':ce_total,'ce_tokens':ce_tokens,
            'model_load_seconds':round(load_seconds,3),
            'prediction_seconds':round(prediction_seconds,3),
            'gold_ce_seconds':round(ce_seconds,3),**usage})
        print('GPU',gpu,'predicted',len(predictions),'pairs; gold CE:',
              round(ce_total/ce_tokens,4) if ce_tokens else 'N/A',flush=True)
        del model,tok;gc.collect();torch.cuda.empty_cache()"""
    new_worker_pred = """    elif mode=='predict':
        gpu=int(os.environ['SUDO_GPU_ID'])
        split=spec['split']; task=spec['task']
        merge_fp16=bool(spec.get('merge_fp16',True))
        measure_swap=bool(spec.get('measure_swap_consistency',False))
        shard_rows=prepared[split][gpu::NUM_GPUS]
        tick=time.perf_counter()
        model,tok=(load_student_merged_fp16(spec['adapter']) if merge_fp16 else load_student(spec['adapter'],train=False))
        torch.cuda.synchronize()
        load_seconds=time.perf_counter()-tick
        torch.cuda.reset_peak_memory_stats()
        tick=time.perf_counter()
        predictions=predict_labels(model,tok,shard_rows,task,
                                   progress_path=spec['status_path'])
        torch.cuda.synchronize()
        prediction_seconds=time.perf_counter()-tick
        swapped_predictions=None
        swap_seconds=0.0
        if measure_swap:
            s_tick=time.perf_counter()
            swapped_rows=[swap_test_row(r) for r in shard_rows]
            swapped_predictions=predict_labels(model,tok,swapped_rows,task)
            torch.cuda.synchronize()
            swap_seconds=time.perf_counter()-s_tick
        limit=EVAL.get('loss_samples',0)
        if limit == 0:
            ce_total,ce_tokens,ce_seconds=0.0,0,0.0
        else:
            loss_rows=prepared[split][:limit] if limit is not None else prepared[split]
            loss_rows=loss_rows[gpu::NUM_GPUS]
            tick=time.perf_counter()
            ce_total,ce_tokens=gold_label_loss(model,tok,loss_rows,task,return_counts=True)
            torch.cuda.synchronize()
            ce_seconds=time.perf_counter()-tick
        usage=gpu_metrics()
        write_json(spec['output_path'],{
            'gpu_id':gpu,'split':split,'data_hash':DATA_HASH,
            'indices':list(range(gpu,len(prepared[split]),NUM_GPUS)),
            'predictions':predictions,'swapped_predictions':swapped_predictions,
            'ce_total':ce_total,'ce_tokens':ce_tokens,
            'model_load_seconds':round(load_seconds,3),
            'prediction_seconds':round(prediction_seconds,3),
            'swap_prediction_seconds':round(swap_seconds,3),
            'gold_ce_seconds':round(ce_seconds,3),**usage})
        print('GPU',gpu,'predicted',len(predictions),'pairs in',round(prediction_seconds,1),'s',
              ('(FP16 merged)' if merge_fp16 else '(4-bit)'),
              '| swap_sec:',round(swap_seconds,1),'| gold CE:',
              round(ce_total/ce_tokens,4) if ce_tokens else 'skipped',flush=True)
        del model,tok;gc.collect();torch.cuda.empty_cache()"""
    src = _replace_once(src, old_worker_pred, new_worker_pred, "cell16_worker_predict")

    # 2. Update parallel_inference_report to pass merge_fp16 & measure_swap_consistency and return 4-tuple.
    old_par_sig = """def parallel_inference_report(name,adapter,rows,task,split):
    assert rows is prepared[split], 'Parallel inference cần toàn bộ split theo đúng thứ tự.'
    script=make_student_worker_script()
    folder=ROOT/'inference_workers';folder.mkdir(parents=True,exist_ok=True)
    tag=signature({'name':name,'split':split,'adapter':str(adapter),'task':task})"""
    new_par_sig = """def parallel_inference_report(name,adapter,rows,task,split,merge_fp16=True,measure_swap_consistency=False):
    assert rows is prepared[split], 'Parallel inference cần toàn bộ split theo đúng thứ tự.'
    script=make_student_worker_script()
    folder=ROOT/'inference_workers';folder.mkdir(parents=True,exist_ok=True)
    tag=signature({'name':name,'split':split,'adapter':str(adapter),'task':task,
                   'merge_fp16':merge_fp16,'measure_swap':measure_swap_consistency})"""
    src = _replace_once(src, old_par_sig, new_par_sig, "cell16_par_sig")

    src = _replace_once(
        src,
        "        write_json(spec_path,{'split':split,'adapter':str(adapter),'task':task,\n"
        "                              'output_path':str(output_path),'status_path':str(status_path)})",
        "        write_json(spec_path,{'split':split,'adapter':str(adapter),'task':task,\n"
        "                              'merge_fp16':merge_fp16,'measure_swap_consistency':measure_swap_consistency,\n"
        "                              'output_path':str(output_path),'status_path':str(status_path)})",
        "cell16_par_spec",
    )

    old_par_gather = """    predictions=[None]*len(rows)
    for result in results:
        assert result['data_hash']==DATA_HASH and result['split']==split
        assert len(result['indices'])==len(result['predictions'])
        for index,prediction in zip(result['indices'],result['predictions']):
            assert predictions[index] is None, f'Trùng prediction index {index}'
            predictions[index]=prediction
    assert all(prediction is not None for prediction in predictions), 'Thiếu prediction từ một GPU.'
    ce_total=sum(result['ce_total'] for result in results)
    ce_tokens=sum(result['ce_tokens'] for result in results)
    loss=ce_total/ce_tokens if ce_tokens else float('nan')
    prediction_seconds=max(result['prediction_seconds'] for result in results)
    usage={str(result['gpu_id']):{key:result[key] for key in ('gpu_peak_allocated_gb',
             'gpu_peak_reserved_gb','cpu_rss_gb','model_load_seconds')} for result in results}
    runtime={'prediction_seconds':round(prediction_seconds,3),
             'pairs_per_second':round(len(rows)/prediction_seconds,2) if prediction_seconds else None,
             'gold_ce_seconds':max(result['gold_ce_seconds'] for result in results),
             'prediction_count':len(rows),'total_wall_seconds':round(time.perf_counter()-started,3),
             'model_load_seconds':max(result['model_load_seconds'] for result in results),
             'gpu_peak_allocated_gb':max(result['gpu_peak_allocated_gb'] for result in results),
             'gpu_peak_reserved_gb':max(result['gpu_peak_reserved_gb'] for result in results),
             'cpu_rss_gb':sum(result['cpu_rss_gb'] or 0 for result in results),
             'gpu_per_device':usage}
    preview_tokenizer=AutoTokenizer.from_pretrained(STUDENT_MODEL)
    try:
        return inference_report(name,None,preview_tokenizer,rows,task,predictions=predictions,
                                precomputed_loss=loss,precomputed_runtime=runtime)
    finally:
        del preview_tokenizer;gc.collect()"""
    new_par_gather = """    predictions=[None]*len(rows)
    swapped_predictions=[None]*len(rows) if measure_swap_consistency else None
    for result in results:
        assert result['data_hash']==DATA_HASH and result['split']==split
        assert len(result['indices'])==len(result['predictions'])
        for index,prediction in zip(result['indices'],result['predictions']):
            assert predictions[index] is None, f'Trùng prediction index {index}'
            predictions[index]=prediction
        if measure_swap_consistency:
            sw_list=result.get('swapped_predictions')
            assert sw_list is not None and len(sw_list)==len(result['indices'])
            for index,sp in zip(result['indices'],sw_list):
                assert swapped_predictions[index] is None, f'Trùng swapped prediction index {index}'
                swapped_predictions[index]=sp
    assert all(prediction is not None for prediction in predictions), 'Thiếu prediction từ một GPU.'
    if measure_swap_consistency:
        assert all(sp is not None for sp in swapped_predictions), 'Thiếu swapped prediction từ một GPU.'
    ce_total=sum(result['ce_total'] for result in results)
    ce_tokens=sum(result['ce_tokens'] for result in results)
    loss=ce_total/ce_tokens if ce_tokens else float('nan')
    prediction_seconds=max(result['prediction_seconds'] for result in results)
    usage={str(result['gpu_id']):{key:result[key] for key in ('gpu_peak_allocated_gb',
             'gpu_peak_reserved_gb','cpu_rss_gb','model_load_seconds')} for result in results}
    runtime={'prediction_seconds':round(prediction_seconds,3),
             'swap_prediction_seconds':round(max(result.get('swap_prediction_seconds',0.0) for result in results),3),
             'pairs_per_second':round(len(rows)/prediction_seconds,2) if prediction_seconds else None,
             'gold_ce_seconds':max(result['gold_ce_seconds'] for result in results),
             'prediction_count':len(rows),'total_wall_seconds':round(time.perf_counter()-started,3),
             'model_load_seconds':max(result['model_load_seconds'] for result in results),
             'gpu_peak_allocated_gb':max(result['gpu_peak_allocated_gb'] for result in results),
             'gpu_peak_reserved_gb':max(result['gpu_peak_reserved_gb'] for result in results),
             'cpu_rss_gb':sum(result['cpu_rss_gb'] or 0 for result in results),
             'gpu_per_device':usage}
    preview_tokenizer=_load_tokenizer()
    try:
        pred_out,metric_out,loss_out=inference_report(name,None,preview_tokenizer,rows,task,predictions=predictions,
                                precomputed_loss=loss,precomputed_runtime=runtime)
        return pred_out,metric_out,loss_out,swapped_predictions
    finally:
        del preview_tokenizer;gc.collect()"""
    src = _replace_once(src, old_par_gather, new_par_gather, "cell16_par_gather")

    # 3. Propagate resolved Hub SHA to worker subprocesses so workers never re-query Hub.
    src = _replace_once(
        src,
        "    env.update({'CUDA_VISIBLE_DEVICES':','.join(str(gpu) for gpu in range(NUM_GPUS)),\n"
        "                'SUDO_LABEL_FORMAT':ACTIVE_LABEL_FORMAT,\n"
        "                'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'1','SUDO_REPORTING_WORKER':'1',\n"
        "                'SUDO_RUN_ID':run_id})",
        "    env.update({'CUDA_VISIBLE_DEVICES':','.join(str(gpu) for gpu in range(NUM_GPUS)),\n"
        "                'SUDO_LABEL_FORMAT':ACTIVE_LABEL_FORMAT,\n"
        "                'SUDO_RESOLVED_MODEL_REVISION':str(globals().get('RESOLVED_MODEL_REVISION') or ''),\n"
        "                'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'1','SUDO_REPORTING_WORKER':'1',\n"
        "                'SUDO_RUN_ID':run_id})",
        "cell16_train_env_rev",
    )
    src = _replace_once(
        src,
        "        env.update({'CUDA_VISIBLE_DEVICES':str(gpu),'SUDO_GPU_ID':str(gpu),\n"
        "                    'SUDO_LABEL_FORMAT':ACTIVE_LABEL_FORMAT,'PYTHONUNBUFFERED':'1','SUDO_REPORTING_WORKER':'1'})",
        "        env.update({'CUDA_VISIBLE_DEVICES':str(gpu),'SUDO_GPU_ID':str(gpu),\n"
        "                    'SUDO_LABEL_FORMAT':ACTIVE_LABEL_FORMAT,\n"
        "                    'SUDO_RESOLVED_MODEL_REVISION':str(globals().get('RESOLVED_MODEL_REVISION') or ''),\n"
        "                    'PYTHONUNBUFFERED':'1','SUDO_REPORTING_WORKER':'1'})",
        "cell16_pred_env_rev",
    )

    # 4. Use _load_tokenizer() in run_training / run_student_format / main driver.
    src = src.replace("AutoTokenizer.from_pretrained(STUDENT_MODEL, use_fast=True)", "_load_tokenizer()")
    src = src.replace("AutoTokenizer.from_pretrained(STUDENT_MODEL)", "_load_tokenizer()")
    return src


def _to_lines(text: str) -> list[str]:
    if not text:
        return []
    return [line + "\n" for line in text.splitlines()[:-1]] + [text.splitlines()[-1]]


def build() -> Path:
    nb = copy.deepcopy(json.loads(PARENT_NB.read_text(encoding="utf-8")))
    nb["cells"][0]["source"] = _to_lines(INTRO_MD.strip() + "\n")
    nb["cells"][2]["source"] = _to_lines(SETTINGS_CODE.strip() + "\n")
    nb["cells"][6]["source"] = _to_lines(_patch_cell6("".join(nb["cells"][6]["source"])))
    nb["cells"][10]["source"] = _to_lines(_patch_cell10("".join(nb["cells"][10]["source"])))
    nb["cells"][12]["source"] = _to_lines(_patch_cell12("".join(nb["cells"][12]["source"])))
    nb["cells"][16]["source"] = _to_lines(_patch_cell16("".join(nb["cells"][16]["source"])))

    # Clear outputs & execution counts for a clean repo artifact.
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    # Static syntax verification on EVERY code cell AND the assembled worker script.
    worker_parts = []
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        code = "".join(cell["source"])
        ast.parse(code, filename=f"SUDO_V3_1_New_Kaggle.ipynb#cell_{idx}")
        compile(code, f"SUDO_V3_1_New_Kaggle.ipynb#cell_{idx}", "exec")
        if idx in (2, 4, 6, 8, 10, 12):
            marker_pos = code.rfind("remember_worker_cell(")
            assert marker_pos != -1, f"Cell {idx} missing remember_worker_cell"
            worker_parts.append(code[:marker_pos])

    # Also compile the concatenated worker script + STUDENT_WORKER_ENTRY string.
    cell16_code = "".join(nb["cells"][16]["source"])
    tree16 = ast.parse(cell16_code)
    worker_entry = None
    for node in tree16.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "STUDENT_WORKER_ENTRY":
                    worker_entry = ast.literal_eval(node.value)
    assert worker_entry is not None, "STUDENT_WORKER_ENTRY not found in Cell 16"
    full_worker = "\n\n".join(worker_parts) + worker_entry
    compile(full_worker, "sudo_student_worker_v31_new.py", "exec")

    nb.setdefault("metadata", {})["sudo_notebook_version"] = "3.1-new"
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Built {OUT_NB} ({OUT_NB.stat().st_size:,} bytes) — all {sum(c['cell_type']=='code' for c in nb['cells'])} code cells + worker script compiled cleanly.")
    return OUT_NB


if __name__ == "__main__":
    build()
