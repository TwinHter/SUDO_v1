"""Reconstruct a historical Kaggle notebook without executing its cells."""
import argparse
import hashlib
import json
from pathlib import Path


BASE = Path(__file__).resolve().parent
RECIPES = json.loads((BASE / "run_recipes.json").read_text(encoding="utf-8"))


def verify(raw, recipe):
    if hashlib.sha256(raw).hexdigest() != recipe["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {recipe['path']}")
    return raw


def template(run):
    recipe = RECIPES[str(run)]
    return json.loads(verify((BASE / recipe["path"]).read_bytes(), recipe))


def reconstruct(run):
    recipe = RECIPES[str(run)]
    nb = template(recipe["template"])
    if run != recipe["template"]:
        nb["cells"][0]["source"] = recipe["header"]
        lines = nb["cells"][2]["source"]
        # Offsets refer to the original template, so apply edits from the end.
        for start, end, replacement in reversed(recipe["settings_edits"]):
            lines[start:end] = replacement
        nb["metadata"]["sudo_experiment"] = recipe["experiment"]
        if "runtime_cell_16_from" in recipe:
            nb["cells"][16] = template(recipe["runtime_cell_16_from"])["cells"][16]
    raw = (json.dumps(nb, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
    return verify(raw, recipe)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=[*RECIPES, "all"], metavar="RUN|all")
    parser.add_argument("--output", type=Path, help="New file outside the original wave folder")
    args = parser.parse_args()
    if args.run == "all" and args.output:
        parser.error("--output requires a single run")
    for run in RECIPES if args.run == "all" else [args.run]:
        recipe = RECIPES[run]
        target = args.output or BASE / recipe["path"]
        restore(target, reconstruct(int(run)), recipe)


def restore(target, raw, recipe):
    if target.exists():
        verify(target.read_bytes(), recipe)
        print(f"Already verified: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(raw)
    print(f"Restored: {target}")


if __name__ == "__main__":
    main()
