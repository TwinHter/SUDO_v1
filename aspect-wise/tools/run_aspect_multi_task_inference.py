#!/usr/bin/env python3

import argparse
import json
from pathlib import Path


SKIP_CELL_IDS = {
    "install",
    "train-k3",
    "train-k2",
    "train-k1",
    "train-k0",
    "inference-header",
    "run-inference",
}


def load_notebook_namespace(notebook_path: Path):
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__"}

    for idx, cell in enumerate(notebook.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        if cell.get("id") in SKIP_CELL_IDS:
            continue

        source = "".join(cell.get("source", [])) if isinstance(cell.get("source", []), list) else str(cell.get("source", ""))
        stripped = source.lstrip()

        if not stripped:
            continue
        if stripped.startswith("!"):
            continue
        if stripped.startswith("# ===================== RUN MULTI-TASK EXPERIMENT"):
            continue

        code = compile(source, f"{notebook_path}#cell{idx}", "exec")
        exec(code, namespace)

    return namespace


def parse_args():
    parser = argparse.ArgumentParser(description="Run val/test inference for the aspect-wise multi-task notebook.")
    parser.add_argument(
        "--notebook-path",
        default="aspect-wise/notebooks/llm-sudo-aspect-wise-multi-task.ipynb",
        help="Path to the notebook that defines the inference functions.",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Optional directory that contains beer-com-aspect-reviews_{train,validation,test}.csv.",
    )
    parser.add_argument(
        "--retrieval-dir",
        default=None,
        help="Optional directory that contains train_rait_multi.json, val_rait_multi.json, test_rait_multi.json.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        required=True,
        help="Checkpoint directory to load for inference.",
    )
    parser.add_argument(
        "--checkpoint-folder-name",
        default=None,
        help="Output subfolder name for diagnostics. Defaults to the basename of checkpoint-dir.",
    )
    parser.add_argument(
        "--aspects",
        nargs="+",
        default=["appearance", "aroma", "palate", "taste"],
        help="Aspect list to evaluate. Default: all four aspects.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["val", "test"],
        help="Splits to evaluate. Default: val test",
    )
    parser.add_argument(
        "--mode",
        choices=["4bit", "16bit"],
        default="4bit",
        help="Inference mode for base-model loading.",
    )
    parser.add_argument(
        "--display-diagnostic-plots",
        action="store_true",
        help="Display diagnostic plots during inference.",
    )
    parser.add_argument("--num-examples", type=int, default=None, help="Retrieved-example count override.")
    parser.add_argument("--max-length", type=int, default=None, help="Tokenizer max sequence length override.")
    parser.add_argument("--max-review-len", type=int, default=None, help="Prompt review truncation length override.")
    parser.add_argument("--max-output-tokens", type=int, default=None, help="Generation max_new_tokens override.")
    parser.add_argument(
        "--disable-default-examples",
        action="store_true",
        help="Disable handwritten default few-shot examples during inference.",
    )
    return parser.parse_args()


def apply_optional_path_overrides(config, args):
    if args.data_dir:
        data_dir = Path(args.data_dir)
        config.train_file = str(data_dir / "beer-com-aspect-reviews_train.csv")
        config.val_file = str(data_dir / "beer-com-aspect-reviews_validation.csv")
        config.test_file = str(data_dir / "beer-com-aspect-reviews_test.csv")

    if args.retrieval_dir:
        retrieval_dir = Path(args.retrieval_dir)
        config.retrieval_train_file = str(retrieval_dir / "train_rait_multi.json")
        config.retrieval_val_file = str(retrieval_dir / "val_rait_multi.json")
        config.retrieval_test_file = str(retrieval_dir / "test_rait_multi.json")


def main():
    args = parse_args()

    notebook_path = Path(args.notebook_path)
    namespace = load_notebook_namespace(notebook_path)

    TrainingConfig = namespace["TrainingConfig"]
    inference_aspect_multi_task_from_checkpoint = namespace["inference_aspect_multi_task_from_checkpoint"]
    finalize_torch_runtime = namespace["finalize_torch_runtime"]

    checkpoint_dir = Path(args.checkpoint_dir)
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {checkpoint_dir}")

    checkpoint_folder_name = args.checkpoint_folder_name or checkpoint_dir.name

    config = TrainingConfig()
    apply_optional_path_overrides(config, args)
    config.aspect = list(args.aspects)
    config.load_in_4bit = args.mode == "4bit"
    config.display_diagnostic_plots = args.display_diagnostic_plots
    config.checkpoint_dir = str(checkpoint_dir)
    config.checkpoint_folder_name = checkpoint_folder_name
    if args.num_examples is not None:
        config.num_examples = args.num_examples
    if args.max_length is not None:
        config.max_length = args.max_length
    if args.max_review_len is not None:
        config.max_review_len = args.max_review_len
    if args.max_output_tokens is not None:
        config.max_output_tokens = args.max_output_tokens
    config.use_default_examples = not args.disable_default_examples

    try:
        for split in args.splits:
            print(f"\n===== RUNNING INFERENCE FOR SPLIT: {split} =====")
            inference_aspect_multi_task_from_checkpoint(config, split=split)
    finally:
        finalize_torch_runtime()


if __name__ == "__main__":
    main()
