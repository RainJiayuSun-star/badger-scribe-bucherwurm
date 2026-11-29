"""Zero-shot screen of another base model on the Churro reference pages (plan step 6).

    python -m finetune.screen_base --model allenai/olmOCR-2-7B-1025 --run-id screen-olmocr2-zs --cache-dir /models --revision <commit>

Decodes the held-out pages of runs/folds/dominy_group1..6 and survey_011, all training pages,
with the prompt and image size the model card recommends: greedy, enable_thinking=False, the
loop guard on, and the model's own generation_config otherwise, as screen-churro-zs did. Markup
the model emits is stripped to plain text, then pages are scored exactly as finetune.train
--eval-only scores them, so runs/analysis/paired_compare.py can pair the preds CSVs with Churro's.

Writes runs/finetune/<run-id>/zero_shot/. Every page is saved as it finishes, so rerunning the
same command continues after a kill; with nothing left to decode it only rescores.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import time
from pathlib import Path
from typing import Any

from benchmark.common import load_metric
from pipeline.outputs import append_log, read_completed, write_predictions

from .config import ROOT, default_data_root, resolved_config_json
from .data import fold_partition, image_path, read_rows
from .loopguard import cut_loops
from .predict import git_version, read_page_log
from .preflight import run_checks
from .runstate import Heartbeat, RunState, gib
from .train import score_predictions

FOLDS = [ROOT / "runs" / "folds" / f"{name}.json" for name in [f"dominy_group{n}" for n in range(1, 7)] + ["survey_011"]]
MAX_NEW_TOKENS = 4096    # Churro's eval_max_new_tokens in screen-churro-zs

# olmocr.prompts.build_no_anchoring_v4_yaml_prompt (github.com/allenai/olmocr, main at f7cfe4c), as the card says.
OLMOCR_PROMPT = (
    "Attached is one page of a document that you must process. "
    "Just return the plain text representation of this document as if you were reading it naturally. Convert equations to LateX and tables to HTML.\n"
    "If there are any figures or charts, label them with the following markdown syntax ![Alt text describing the contents of the figure](page_startx_starty_width_height.png)\n"
    "Return your output as markdown, with a front matter section on top specifying values for the primary_language, is_rotation_valid, rotation_correction, is_table, and is_diagram parameters."
)

# Each model card's recommended prompt and image size. longest_edge None keeps the processor's own budget.
PRESETS: dict[str, dict[str, Any]] = {
    # Card: a page rendered so its longest side is 1288 px, prompt text before the image.
    "allenai/olmOCR-2-7B-1025": {"prompt": OLMOCR_PROMPT, "text_first": True, "longest_edge": 1288, "upscale": True},
    # Card: the repo's prompt.txt, and the processor's 2,048-visual-token budget (about 2.1 MP).
    "yale-cultural-heritage/LightOnOCR-3-4B-cultural-heritage-eng": {"prompt_file": "prompt.txt", "text_first": False, "longest_edge": None, "upscale": False},
    # Card: empty prompt (transcription mode), image shrunk to a longest edge of 2048 px.
    "lightonai/LightOnOCR-3-4B": {"prompt": "", "text_first": False, "longest_edge": 2048, "upscale": False},
}


def strip_markup(text: str) -> str:
    """Model markup to plain text: olmOCR front matter, HTML, markdown, Yale's [[tags]] and y[ou]r expansions.

    The labels on these pages contain no brackets, pipes or HTML, so all of it is markup the
    model added. Everything else stays verbatim; the metric collapses whitespace itself.
    """
    text = re.sub(r"\A\s*---\n.*?\n---[ \t]*(\n|\Z)", "", text, flags=re.S)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\[\]]*)\]\([^)]*\)", r"\1", text)
    # An uncertain reading keeps its guess, [[word?]] -> word; every other [[tag]] goes.
    text = re.sub(r"\[\[([^\[\]]*)\]\]", lambda m: m.group(1)[:-1] if m.group(1).endswith("?") and m.group(1)[:-1].strip()
                  and not m.group(1).lower().startswith("ditto") else " ", text)
    text = re.sub(r"\[[^\[\]\n]*\]", "", text)
    text = re.sub(r"</?[A-Za-z][^<>]*>", " ", text)
    text = re.sub(r"&#?\w+;", lambda m: html.unescape(m.group()), text)
    text = re.sub(r"(?m)^[ \t|:-]*-{3,}[ \t|:-]*$", "", text)
    text = re.sub(r"(?m)^[ \t]*#{1,6}[ \t]+", "", text)
    return text.replace("**", "").replace("~~", "").replace("|", " ")


def prompt_for(model_id: str, snapshot: Path) -> str:
    preset = PRESETS[model_id]
    return (snapshot / preset["prompt_file"]).read_text(encoding="utf-8") if "prompt_file" in preset else preset["prompt"]


def prepare_image(path: str, longest_edge: int | None, upscale: bool):
    from PIL import Image

    with Image.open(path) as source:
        image = source.convert("RGB")
    if longest_edge and (upscale or max(image.size) > longest_edge):
        scale = longest_edge / max(image.size)
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.LANCZOS)
    return image


def chat(prompt: str, text_first: bool) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "image"}] + ([{"type": "text", "text": prompt}] if prompt else [])
    return [{"role": "user", "content": content[::-1] if text_first else content}]


def decode_page(model, processor, image_file: str, prompt: str, preset: dict[str, Any], device: str, max_new_tokens: int) -> tuple[str, dict[str, Any]]:
    from .vlm import _decode_once

    image = prepare_image(image_file, preset["longest_edge"], preset["upscale"])
    text = processor.apply_chat_template(chat(prompt, preset["text_first"]), tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
    decoded, looped = cut_loops(_decode_once(model, processor, inputs, max_new_tokens, True, None))
    return decoded, {"loop_cut": int(looped), "image_size": list(image.size), "input_tokens": int(inputs["input_ids"].shape[1])}


def load_model(snapshot: Path, device: str):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(snapshot)
    model = AutoModelForImageTextToText.from_pretrained(snapshot, dtype=torch.bfloat16, device_map={"": device}).eval()
    return model, processor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=sorted(PRESETS))
    parser.add_argument("--run-id", required=True, help="Rerun with the same ID to continue after a crash")
    parser.add_argument("--cache-dir", help="HF hub cache holding the weights, e.g. /models; nothing is downloaded")
    parser.add_argument("--revision", help="Commit of the weights in that cache; default its main ref")
    parser.add_argument("--fold", type=Path, action="append", help="Fold file; repeatable. Default: the seven screen-churro-zs folds")
    parser.add_argument("--page", action="append", help="Decode only these held-out page IDs (smoke tests)")
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    holder: dict[str, RunState] = {}
    try:
        return run(args, holder)
    except BaseException as error:
        state = holder.get("state")
        stopped = state and state.status.get("phase") == "stopping"
        if state and not stopped and not (isinstance(error, SystemExit) and error.code in (0, None)):
            state.failed(error)
        raise


def run(args: argparse.Namespace, holder: dict[str, RunState]) -> int:
    import torch
    from huggingface_hub import snapshot_download
    from transformers import GenerationConfig

    data_root = default_data_root()
    run_dir = ROOT / "runs" / "finetune" / args.run_id
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    # About 16 GiB of bf16 weights for the 7B, 9 GiB for the 4Bs, plus the page.
    run_checks({"data_root": str(data_root), "min_free_disk_gib": 2.0, "min_free_gpu_gib": 18.0 if device != "cpu" else 0},
               run_dir, resume=True, eval_only=True)
    snapshot = Path(snapshot_download(args.model, revision=args.revision, cache_dir=args.cache_dir, local_files_only=True))
    preset, prompt = PRESETS[args.model], prompt_for(args.model, snapshot)
    folds = [path.resolve() for path in (args.fold or FOLDS)]
    rows = read_rows(data_root)
    by_fold = {}
    for fold in folds:
        fold_rows = [dict(row, image_path=str(image_path(data_root, row["page_id"]))) for row in fold_partition(rows, fold)["development"]
                     if not args.page or row["page_id"] in args.page]
        if fold_rows:
            by_fold[fold.stem] = fold_rows
    found = {row["page_id"] for fold_rows in by_fold.values() for row in fold_rows}
    if not found or set(args.page or []) - found:
        raise SystemExit(f"--page must name held-out pages of the folds; not found: {sorted(set(args.page or []) - found)}")

    settings = resolved_config_json({
        "run_id": args.run_id, "model_id": args.model, "snapshot": snapshot, "revision": snapshot.name, "prompt": prompt, **preset,
        "max_new_tokens": args.max_new_tokens, "do_sample": False, "loop_guard": True, "enable_thinking": False,
        "chat_template_takes_enable_thinking": any("enable_thinking" in path.read_text(encoding="utf-8") for path in snapshot.glob("chat_template*")),
        "repetition_penalty": GenerationConfig.from_pretrained(snapshot).repetition_penalty, "dtype": "bfloat16", "device": device,
        "folds": folds, "pages": args.page, "data_root": data_root,
    })
    settings_path = run_dir / "config.json"
    if settings_path.is_file() and settings_path.read_text(encoding="utf-8") != settings:
        raise SystemExit(f"{run_dir} was started with different settings (see its config.json). Use a different --run-id.")
    out = run_dir / "zero_shot"
    out.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(settings, encoding="utf-8")
    state = RunState(run_dir)
    holder["state"] = state
    state.catch_signals()
    log_path = run_dir / "pages.jsonl"
    model = processor = None
    metric = load_metric(data_root)
    summary: dict[str, Any] = {}
    for fold, fold_rows in by_fold.items():
        raw_path = out / f"{fold}-raw.csv"
        raw = read_completed(raw_path)
        order = [row["page_id"] for row in fold_rows]
        pending = [row for row in fold_rows if row["page_id"] not in raw]
        if pending and model is None:
            started = time.monotonic()
            state.phase("loading_model", run_id=args.run_id, pending_pages=len(pending))
            model, processor = load_model(snapshot, device)
            state.event("model_loaded", seconds=round(time.monotonic() - started, 1))
            heartbeat = Heartbeat(state)
        if pending:
            state.phase("evaluating", fold=fold, eval_page=len(raw), eval_pages=len(fold_rows))
        for row in pending:
            started = time.monotonic()
            decoded, info = decode_page(model, processor, row["image_path"], prompt, preset, device, args.max_new_tokens)
            # Logged before the text is saved, so a kill between the two only redoes the page.
            append_log(log_path, {"fold": fold, "page_id": row["page_id"], "seconds": round(time.monotonic() - started, 2), "raw_chars": len(decoded),
                                  **info, "peak_gpu_gib": gib(torch.cuda.max_memory_reserved()) if device != "cpu" else None})
            raw[row["page_id"]] = decoded
            write_predictions(raw_path, raw, order)
            heartbeat(eval_page=len(raw), eval_pages=len(fold_rows))
        loop_cuts = {record["page_id"]: record["loop_cut"] for record in read_page_log(log_path)}
        preds = [strip_markup(raw[page_id]) for page_id in order]
        write_predictions(out / f"{fold}-preds.csv", dict(zip(order, preds)), order)
        infos = [{"loop_cut": loop_cuts.get(page_id, 0), "retry_used": 0} for page_id in order]
        result = score_predictions(fold_rows, preds, infos, metric, out / f"{fold}-preds-scores.csv")
        summary[fold] = {**result, "pages": len(fold_rows)}
        state.event("evaluated", fold=fold, cer=result["val_macro_cer"], loop_cuts=result["val_loop_cuts"])
        print(f"{fold}: CER {result['val_macro_cer']:.4f} over {len(fold_rows)} pages", flush=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    records = read_page_log(log_path)
    # Page-weighted, which is how 0.4628 (36 account pages) and 0.2806 (survey_011) were taken for Churro.
    by_category: dict[str, list[float]] = {}
    for fold, result in summary.items():
        for key, value in result.items():
            if key.startswith("val_cer_"):
                by_category.setdefault(key[len("val_cer_"):], []).extend([value] * result["pages"])
    (run_dir / "summary.json").write_text(json.dumps({
        "run_id": args.run_id, "model_id": args.model, "revision": snapshot.name, "git_version": git_version(),
        "gpu": torch.cuda.get_device_name(0) if device != "cpu" else "cpu",
        "cer_by_category": {category: sum(values) / len(values) for category, values in by_category.items()},
        "pages": sum(result["pages"] for result in summary.values()),
        "loop_cuts": sum(int(result["val_loop_cuts"]) for result in summary.values()),
        "wall_seconds": round(sum(record["seconds"] for record in records), 1),
        "peak_gpu_gib": max((record["peak_gpu_gib"] or 0 for record in records), default=None),
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    state.phase("finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
