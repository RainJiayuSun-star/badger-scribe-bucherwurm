"""Accelerate + QLoRA trainer for Badger Scribe page transcription.

Run with: accelerate launch --num_processes 1 -m finetune.train --config ...
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.common import load_metric

from .augmentation import OCRAugmenter, load_profile
from .checkpoints import (DISK_MARGIN_BYTES, disk_free, estimate_bytes, latest_checkpoint, load_checkpoint,
                          prune_checkpoints, save_best_adapter, save_checkpoint)
from .preflight import run_checks
from .runstate import Heartbeat, RunState
from .config import load_config, resolve_curriculum, resolved_config_json
from .prep import prepare_rows
from .data import fold_partition, image_path, held_ids, make_partition, read_rows, selected_rows, train_sample, write_manifest
from .vlm import collate_train, generate_texts, load_model_and_processor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--curriculum", help="Override the curriculum in the config")
    parser.add_argument("--run-id", help="Override the generated run ID")
    parser.add_argument("--max-steps", type=int, help="Stop after this many optimizer steps; useful for smoke tests")
    parser.add_argument("--resume", action="store_true", help="Resume from the latest checkpoint in this run directory")
    parser.add_argument("--evaluate-holdout", action="store_true", help="Score the selected best adapter once on the locked Release 09 holdout")
    parser.add_argument("--fold", type=Path, action="append", help="Leave-one-document-out fold file from finetune.folds; its held-out documents become the development set. With --eval-only it may be repeated")
    parser.add_argument("--eval-only", action="store_true", help="Score the untrained model (zero-shot) on each --fold's held-out pages, then exit")
    parser.add_argument("--no-wandb", action="store_true")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def version_info() -> dict[str, str]:
    import accelerate
    import peft
    import torch
    import transformers

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "accelerate": accelerate.__version__,
        "peft": peft.__version__,
    }


def gpu_info() -> list[dict[str, Any]]:
    import torch

    return [
        {"index": index, "name": torch.cuda.get_device_name(index), "memory_bytes": torch.cuda.get_device_properties(index).total_memory}
        for index in range(torch.cuda.device_count())
    ]


def peak_gpu_bytes(torch) -> int:
    """Peak allocation on CUDA; on a Mac, what the MPS driver holds now (it keeps no peak)."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated()
    return torch.mps.driver_allocated_memory() if torch.backends.mps.is_available() else 0


def training_loss(model, batch: dict[str, Any], config: dict[str, Any]):
    """Token cross-entropy on unmasked labels, with optional label smoothing and loss truncation.

    loss_truncation drops that fraction of each batch's highest-loss tokens, the likeliest label errors.
    """
    import torch.nn.functional as F

    smoothing = float(config.get("label_smoothing") or 0)
    truncation = float(config.get("loss_truncation") or 0)
    if not smoothing and not truncation:
        return model(**batch).loss
    logits = model(**{key: value for key, value in batch.items() if key != "labels"}).logits
    targets = batch["labels"][:, 1:]
    keep = targets != -100
    # Upcast only the scored positions, not the whole vocabulary-wide logit tensor.
    losses = F.cross_entropy(logits[:, :-1][keep].float(), targets[keep], label_smoothing=smoothing, reduction="none")
    if truncation:
        losses = losses.sort().values[: max(1, math.ceil(losses.numel() * (1 - truncation)))]
    return losses.mean()


class MetricWriter:
    def __init__(self, run_dir: Path, enabled_wandb: bool, config: dict[str, Any], accelerator):
        self.run_dir = run_dir
        self.accelerator = accelerator
        self.start = time.monotonic()
        self.jsonl_path = run_dir / "metrics.jsonl"
        self.csv_path = run_dir / "metrics.csv"
        self.fields = [
            "step", "elapsed_seconds", "epoch", "stage", "train_loss", "learning_rate", "gradient_norm",
            "examples_per_second", "peak_gpu_memory_mb", "val_macro_cer", "val_wer", "val_length_ratio",
            "val_runaway_count", "val_loop_cuts", "val_cer_kade_letters", "val_cer_dominy_accounts", "val_cer_survey_notes",
            "val_human_macro_cer", "val_human_pages", "train_macro_cer",
        ]
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            with self.csv_path.open("a", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=self.fields).writeheader()
        from torch.utils.tensorboard import SummaryWriter

        self.tensorboard = SummaryWriter(run_dir / "tensorboard")
        self.wandb = None
        if enabled_wandb and os.environ.get("WANDB_API_KEY"):
            import wandb

            self.wandb = wandb.init(
                project=config["wandb_project"],
                group=config["model_name"],
                name=config["run_id"],
                # Keep W&B telemetry scalar-only: no page IDs, prompts, images,
                # text, local paths, or serialized manifests leave this machine.
                config={key: config[key] for key in ("model_id", "curriculum", "seed", "epochs", "learning_rate", "effective_batch_size", "adapter_policy", "lora_rank") if key in config},
                settings=wandb.Settings(silent=True),
            )

    def log(self, payload: dict[str, Any], step: int) -> None:
        payload = {**payload, "step": step, "elapsed_seconds": round(time.monotonic() - self.start, 3)}
        # Open, append and close each time: a handle held open for hours on the JuiceFS home can go bad
        # (OSError Errno 9), which killed ft16-all-kade-vis-lr2e4 and two earlier runs mid-training.
        with self.jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")
        with self.csv_path.open("a", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=self.fields, extrasaction="ignore").writerow({key: payload.get(key, "") for key in self.fields})
        if self.tensorboard:
            try:
                for key, value in payload.items():
                    if isinstance(value, (int, float)) and key not in {"step", "epoch"}:
                        self.tensorboard.add_scalar(key, value, step)
                self.tensorboard.flush()
            except OSError as error:
                # TensorBoard keeps its own open file; the metrics files above hold the same numbers.
                print(f"WARNING: TensorBoard logging stopped: {error}", flush=True)
                self.tensorboard = None
        if self.wandb:
            self.wandb.log(payload, step=step)

    def close(self) -> None:
        if self.tensorboard:
            try:
                self.tensorboard.close()
            except OSError:
                pass
        if self.wandb:
            self.wandb.finish()


def write_predictions(path: Path, rows: list[dict[str, str]], texts: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["page_id", "text"])
        writer.writeheader()
        writer.writerows({"page_id": row["page_id"], "text": text} for row, text in zip(rows, texts))


def save_epoch_checkpoint(state: RunState, directory: Path, step: int, model, optimizer, scheduler,
                          need: int, keep: int, payload: dict[str, Any]) -> Path | None:
    """Save a resume checkpoint if the disk has room, then drop the oldest beyond `keep`.

    A full disk or failed write skips the save with an event instead of crashing
    the run: the epoch's predictions and best_adapter are already written by then.
    """
    free = disk_free(directory)
    if free < need:
        state.event("checkpoint_skipped", reason="low_disk", step=step, free_gib=round(free / 1024**3, 2), need_gib=round(need / 1024**3, 2))
        print(f"WARNING: only {free / 1024**3:.1f} GiB free in {directory}; skipped the checkpoint at step {step}", flush=True)
        return None
    state.phase("saving_checkpoint", step=step)
    started = time.monotonic()
    try:
        path, size = save_checkpoint(directory, step, model, optimizer, scheduler, payload)
        removed = prune_checkpoints(directory, keep)
    except OSError as error:
        state.event("checkpoint_skipped", reason="write_error", step=step, error=str(error))
        print(f"WARNING: skipped the checkpoint at step {step}: {error}", flush=True)
        return None
    state.event("checkpoint_saved", path=str(path), size_gib=round(size / 1024**3, 3),
                seconds=round(time.monotonic() - started, 1), removed=[p.name for p in removed])
    return path


def human_cer(page_scores: list[dict[str, Any]]) -> tuple[float | None, int]:
    """Macro CER over human-labeled pages alone, and how many there are."""
    by_category: dict[str, list[float]] = defaultdict(list)
    for page in page_scores:
        if page["label_source"] == "human":
            by_category[page["category"]].append(page["cer"])
    count = sum(len(values) for values in by_category.values())
    return (float(np.mean([np.mean(values) for values in by_category.values()])) if count else None), count


def evaluate(model, processor, rows: list[dict[str, str]], device, config: dict[str, Any], output: Path, on_page=None) -> dict[str, float]:
    """Score rows: CER over all of them, plus human-labeled pages alone (val_human_*).

    Fold development sets are mostly machine drafts on English documents.
    """
    metric = load_metric(Path(config["data_root"]))
    model.eval()
    preds, decode_info = generate_texts(model, processor, rows, device, int(config.get("eval_max_new_tokens", 2048)), config, on_page)
    write_predictions(output, rows, preds)
    result = score_predictions(rows, preds, decode_info, metric, output.with_name(output.stem + "-scores.csv"))
    model.train()
    return result


def score_predictions(rows: list[dict[str, str]], preds: list[str], decode_info: list[dict[str, int]], metric, scores_path: Path) -> dict[str, float]:
    """Fold metrics for decoded rows; writes the per-page scores CSV. finetune.screen_base reuses it."""
    by_category: dict[str, list[float]] = defaultdict(list)
    wers: dict[str, list[float]] = defaultdict(list)
    ratios: list[float] = []
    runaways = 0
    page_scores = []
    for row, pred, info in zip(rows, preds, decode_info):
        reference = row["text"]
        page_cer = float(metric.page_cer(pred, reference))
        page_scores.append({"page_id": row["page_id"], "doc_id": row["doc_id"], "category": row["category"],
                            "label_source": row["label_source"], "cer": round(page_cer, 4),
                            "length_ratio": round(len(pred) / max(1, len(reference)), 3),
                            "loop_cut": info["loop_cut"], "retry_used": info["retry_used"]})
        by_category[row["category"]].append(page_cer)
        wers[row["category"]].append(float(metric.page_wer(pred, reference)))
        ratio = len(pred) / max(1, len(reference))
        ratios.append(ratio)
        runaways += int(ratio > 2.5)
    result: dict[str, float] = {"val_macro_cer": float(np.mean([np.mean(values) for values in by_category.values()]))}
    result["val_human_macro_cer"], result["val_human_pages"] = human_cer(page_scores)
    result["val_wer"] = float(np.mean([value for values in wers.values() for value in values]))
    result["val_length_ratio"] = float(np.mean(ratios))
    result["val_runaway_count"] = float(runaways)
    result["val_loop_cuts"] = float(sum(info["loop_cut"] for info in decode_info))
    result["val_retries_used"] = float(sum(bool(info["retry_used"]) for info in decode_info))
    for category, values in by_category.items():
        result[f"val_cer_{category}"] = float(np.mean(values))
    with scores_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(page_scores[0]))
        writer.writeheader()
        writer.writerows(page_scores)
    return result


def trainable_groups(model, language_lr: float, vision_lr: float) -> list[dict[str, Any]]:
    """Vision-tower adapters get vision_learning_rate; everything else learning_rate."""
    vision, other = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (vision if (".visual." in name or name.startswith("visual.")) and "merger" not in name else other).append(parameter)
    groups = [{"params": other, "lr": language_lr}]
    if vision:
        groups.append({"params": vision, "lr": vision_lr})
    return groups


def json_cer(value: float) -> float | None:
    """A best CER as written to status and checkpoint files: None until a held-out page is scored (JSON has no infinity)."""
    return value if math.isfinite(value) else None


def stage_rows(partition: dict[str, Any], curriculum: dict[str, Any], human_repeats: int = 1,
               exclude_sources: tuple[str, ...] = ()) -> list[list[dict[str, str]]]:
    stages = []
    for stage in curriculum["stages"]:
        rows = []
        for row in selected_rows(partition, stage, "train"):
            if row["label_source"] in exclude_sources:
                continue
            copies = human_repeats if row["label_source"] == "human" else 1
            # The repeat number gives each copy its own augmentation (see vlm.augmentation_key).
            rows += [row] if copies == 1 else [dict(row, repeat=index) for index in range(copies)]
        stages.append(rows)
    return stages


def main() -> int:
    args = parse_args()
    holder: dict[str, RunState] = {}
    try:
        return run(args, holder)
    except BaseException as error:
        state = holder.get("state")
        # A shutdown signal already logged itself; that is not a crash.
        stopped = state and state.status.get("phase") == "stopping"
        if state and not stopped and not (isinstance(error, SystemExit) and error.code in (0, None)):
            state.failed(error)
        raise


def run(args: argparse.Namespace, holder: dict[str, RunState]) -> int:
    try:
        import torch
        from accelerate import Accelerator
        from accelerate.utils import set_seed
        from torch.optim import AdamW
        from torch.utils.data import DataLoader
        from tqdm.auto import tqdm
        from transformers import get_cosine_schedule_with_warmup
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("Install CUDA fine-tuning dependencies: uv sync --extra cuda --extra finetune") from exc
    if not torch.cuda.is_available() and not torch.backends.mps.is_available():
        raise SystemExit("A GPU is required: CUDA (EFabric) or an Apple-silicon Mac (MPS).")
    config = load_config(args.config)
    curriculum = resolve_curriculum(config, args.curriculum)
    config["curriculum"] = curriculum["name"]
    config["model_name"] = config.get("model_name", Path(config["model_id"]).name.lower().replace("/", "-"))
    folds = args.fold or []
    if len(folds) > 1 and not args.eval_only:
        raise SystemExit("training takes one --fold; repeat --fold only with --eval-only")
    if args.eval_only and not folds:
        raise SystemExit("--eval-only needs at least one --fold")
    fold_suffix = "-zeroshot" if args.eval_only else (f"-fold-{folds[0].stem}" if folds else "")
    config["run_id"] = args.run_id or f"{config['model_name']}-{curriculum['name']}-seed{config['seed']}{fold_suffix}"
    run_dir = Path(config["runs_root"]) / config["run_id"]
    requested_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if int(config["effective_batch_size"]) % (requested_world_size * int(config["per_device_batch_size"])):
        raise SystemExit("effective_batch_size must divide evenly by world_size * per_device_batch_size")
    grad_accum = int(config["effective_batch_size"]) // (requested_world_size * int(config["per_device_batch_size"]))
    accelerator = Accelerator(gradient_accumulation_steps=grad_accum)
    world_size = accelerator.num_processes
    if world_size != requested_world_size:
        raise SystemExit(f"Accelerate initialized {world_size} workers, expected {requested_world_size}")
    config["world_size"] = world_size
    config["gradient_accumulation_steps"] = grad_accum
    config["gpu_topology"] = gpu_info()
    set_seed(int(config["seed"]))
    seed_everything(int(config["seed"]))

    # Before anything reads the data, so a missing folder gets the clear message.
    run_checks(config, run_dir, args.resume, args.eval_only)
    rows = read_rows(Path(config["data_root"]))
    if config.get("use_cleaned_labels", True):
        # "target" is what the model learns; "text" stays the original key for scoring.
        cleaned = {record["page_id"]: record["text"] for record in prepare_rows(rows)}
        for row in rows:
            row["target"] = cleaned[row["page_id"]]
    if folds:
        if args.evaluate_holdout:
            raise SystemExit("--evaluate-holdout and --fold are separate protocols; use one")
        partition = fold_partition(rows, folds[0])
        config["fold"] = partition["fold"]
    else:
        partition = make_partition(rows, held_ids(Path(config["holdout"])), int(config["seed"]))
    # Eval-only runs train nothing, so a fold may have no training pages.
    stages = [] if args.eval_only else stage_rows(partition, curriculum, int(config["human_repeats"]),
                                                  tuple(config["exclude_label_sources"]))
    for stage in stages:
        for row in stage:
            row["image_path"] = str(image_path(Path(config["data_root"]), row["page_id"]))
    dev_rows = [dict(row, image_path=str(image_path(Path(config["data_root"]), row["page_id"]))) for row in partition["development"]]
    # Training pages of the held-out category (all categories in an all-data run), scored without augmentation.
    train_eval_rows = train_sample([row for stage in stages for row in stage], int(config["train_eval_pages"]),
                                   int(config["seed"]), {row["category"] for row in dev_rows})
    profile_path = Path(config["augmentation_profile"])
    if curriculum["name"] == "kade-no-augmentation":
        profile_path = profile_path.with_name("none.yaml")
    profile = load_profile(profile_path)
    config["augmentation_profile"] = str(profile_path)
    config["augmentation"] = profile

    if accelerator.is_main_process:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(resolved_config_json(config), encoding="utf-8")
        (run_dir / "environment.json").write_text(json.dumps(version_info(), indent=2) + "\n", encoding="utf-8")
        write_manifest(run_dir / "manifest.json", partition, curriculum, stages)
    state = RunState(run_dir, enabled=accelerator.is_main_process)
    holder["state"] = state
    state.catch_signals()
    state.phase("loading_model", run_id=config["run_id"], fold=config.get("fold"), eval_only=args.eval_only, resume=args.resume)
    heartbeat = Heartbeat(state)
    accelerator.wait_for_everyone()
    model, processor = load_model_and_processor(config, accelerator.local_process_index)
    if args.eval_only:
        # The LoRA adapter starts at zero, so this scores the base model unchanged.
        summary = {}
        for fold_path in folds:
            fold_rows = [dict(row, image_path=str(image_path(Path(config["data_root"]), row["page_id"])))
                         for row in fold_partition(rows, fold_path)["development"]]
            state.phase("evaluating", fold=fold_path.stem, eval_pages=len(fold_rows))
            result = evaluate(model, processor, fold_rows, accelerator.device, config, run_dir / "zero_shot" / f"{fold_path.stem}-preds.csv",
                              on_page=lambda done, total: heartbeat(eval_page=done, eval_pages=total))
            state.event("evaluated", fold=fold_path.stem, cer=result["val_macro_cer"], human_cer=result["val_human_macro_cer"], loop_cuts=result["val_loop_cuts"])
            result["pages"] = len(fold_rows)
            summary[fold_path.stem] = result
            print(f"{fold_path.stem}: CER {result['val_macro_cer']:.4f} over {len(fold_rows)} pages", flush=True)
            (run_dir / "zero_shot" / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        state.phase("finished")
        return 0
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    groups = trainable_groups(model, float(config["learning_rate"]), float(config["vision_learning_rate"]))
    try:
        optimizer = AdamW(groups, fused=True)
    except (TypeError, RuntimeError):
        optimizer = AdamW(groups)
    total_batches = sum(math.ceil(len(stage) / int(config["per_device_batch_size"])) for stage in stages)
    total_steps = max(1, math.ceil(total_batches * int(config["epochs"]) / grad_accum))
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(1, int(total_steps * float(config["warmup_ratio"]))), num_training_steps=total_steps)
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)
    # from_pretrained returns the model in eval mode, where gradient checkpointing
    # and LoRA dropout are inactive. Without this the first epoch used about 2.4x
    # the GPU memory (26.5 GB vs 10.9 GB for one Churro-3B page in bf16).
    model.train()
    augmenter = OCRAugmenter(profile, int(config["seed"]))
    writer = MetricWriter(run_dir, not args.no_wandb and accelerator.is_main_process, config, accelerator) if accelerator.is_main_process else None
    global_step = 0
    resume_stage = 0
    resume_stage_epoch = 0
    best_cer = float("inf")
    if args.resume:
        checkpoint = latest_checkpoint(run_dir)
        if checkpoint:
            saved = load_checkpoint(checkpoint, accelerator.unwrap_model(model), optimizer, scheduler)
            global_step = int(saved["global_step"])
            resume_stage = int(saved.get("stage", 1)) - 1
            resume_stage_epoch = int(saved.get("stage_epoch", 0))
            # Without this a worse epoch after the resume would replace best_adapter.
            if saved.get("best_cer") is not None:  # None: nothing scored yet, e.g. an all-data run
                best_cer = float(saved["best_cer"])
            state.event("resumed", checkpoint=str(checkpoint), step=global_step, best_cer=json_cer(best_cer))
        else:
            state.event("resume_requested_but_no_checkpoint", directory=str(run_dir))
    checkpoint_need = estimate_bytes(accelerator.unwrap_model(model)) + DISK_MARGIN_BYTES
    mps_only = not torch.cuda.is_available() and torch.backends.mps.is_available()
    progress = tqdm(total=total_steps, initial=global_step, disable=not accelerator.is_local_main_process, desc=f"{config['model_name']} {curriculum['name']}")
    started = time.monotonic()
    try:
        for stage_index, rows_for_stage in enumerate(stages):
            if args.resume and stage_index < resume_stage:
                continue
            first_epoch = resume_stage_epoch if stage_index == resume_stage else 0
            for stage_epoch in range(first_epoch, int(config["epochs"])):
                epoch = stage_index * int(config["epochs"]) + stage_epoch
                state.phase("training", epoch=epoch + 1, step=global_step, total_steps=total_steps)
                loader = DataLoader(rows_for_stage, batch_size=int(config["per_device_batch_size"]), shuffle=True, collate_fn=lambda items: items)
                loader = accelerator.prepare(loader)
                for raw_batch in loader:
                    batch = collate_train(raw_batch, processor, accelerator.device, epoch, augmenter, config)
                    with accelerator.accumulate(model):
                        loss = training_loss(model, batch, config)
                        accelerator.backward(loss)
                        if accelerator.sync_gradients:
                            grad_norm = accelerator.clip_grad_norm_(trainable, float(config.get("max_grad_norm", 1.0)))
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                    if mps_only:
                        # The MPS allocator keeps freed blocks; without this its cache grew to 42 GiB of a 48 GB Mac and swapped.
                        torch.mps.empty_cache()
                    if not accelerator.sync_gradients:
                        continue
                    global_step += 1
                    elapsed = max(time.monotonic() - started, 1e-6)
                    payload = {
                        "epoch": epoch + 1,
                        "stage": stage_index + 1,
                        "train_loss": float(accelerator.gather(loss.detach()).mean().item()),
                        "learning_rate": float(scheduler.get_last_lr()[0]),
                        "gradient_norm": float(grad_norm.item() if hasattr(grad_norm, "item") else grad_norm),
                        "examples_per_second": round(global_step * int(config["effective_batch_size"]) / elapsed, 3),
                        "peak_gpu_memory_mb": round(peak_gpu_bytes(torch) / 1024**2, 2),
                    }
                    if writer and (global_step % int(config["logging_steps"]) == 0 or global_step == 1):
                        writer.log(payload, global_step)
                    progress.set_postfix(loss=f"{payload['train_loss']:.4f}", lr=f"{payload['learning_rate']:.2e}", mem=f"{payload['peak_gpu_memory_mb']:.0f}MB")
                    progress.update(1)
                    heartbeat(step=global_step, train_loss=round(payload["train_loss"], 4))
                    if global_step >= total_steps:
                        break
                accelerator.wait_for_everyone()
                if accelerator.is_main_process and not dev_rows:
                    # An all-data run holds nothing out, so the latest epoch is the adapter to keep.
                    unwrapped = accelerator.unwrap_model(model)
                    try:
                        save_best_adapter(run_dir, unwrapped, processor)
                    except OSError as error:
                        state.event("best_adapter_skipped", epoch=epoch + 1, error=str(error))
                        print(f"WARNING: kept the previous best_adapter: {error}", flush=True)
                    else:
                        state.event("best_adapter_saved", epoch=epoch + 1, cer=None)
                    save_epoch_checkpoint(state, run_dir, global_step, unwrapped, optimizer, scheduler, checkpoint_need, int(config["keep_checkpoints"]),
                                          {"global_step": global_step, "epoch": epoch + 1, "stage": stage_index + 1, "stage_epoch": stage_epoch + 1, "best_cer": json_cer(best_cer)})
                elif accelerator.is_main_process:
                    unwrapped = accelerator.unwrap_model(model)
                    state.phase("evaluating", epoch=epoch + 1, step=global_step, eval_pages=len(dev_rows))
                    result = evaluate(unwrapped, processor, dev_rows, accelerator.device, config, run_dir / "development" / f"epoch-{epoch + 1}-preds.csv",
                                      on_page=lambda done, total: heartbeat(eval_page=done, eval_pages=total))
                    result.update({"epoch": epoch + 1, "stage": stage_index + 1})
                    state.event("evaluated", epoch=epoch + 1, cer=result["val_macro_cer"], human_cer=result["val_human_macro_cer"], loop_cuts=result["val_loop_cuts"])
                    if writer:
                        writer.log(result, global_step)
                    if result["val_macro_cer"] < best_cer:
                        try:
                            save_best_adapter(run_dir, unwrapped, processor)
                        except OSError as error:
                            state.event("best_adapter_skipped", epoch=epoch + 1, cer=result["val_macro_cer"], error=str(error))
                            print(f"WARNING: kept the previous best_adapter: {error}", flush=True)
                        else:
                            best_cer = result["val_macro_cer"]
                            state.event("best_adapter_saved", epoch=epoch + 1, cer=best_cer)
                    save_epoch_checkpoint(state, run_dir, global_step, unwrapped, optimizer, scheduler, checkpoint_need, int(config["keep_checkpoints"]),
                                          {"global_step": global_step, "epoch": epoch + 1, "stage": stage_index + 1, "stage_epoch": stage_epoch + 1, "best_cer": json_cer(best_cer)})
                if accelerator.is_main_process and train_eval_rows:
                    # shortcut: after the checkpoint, so a kill here loses only this epoch's training-page score; move it before the save if that matters.
                    state.phase("evaluating", epoch=epoch + 1, step=global_step, eval_pages=len(train_eval_rows), sample="train")
                    sample = evaluate(accelerator.unwrap_model(model), processor, train_eval_rows, accelerator.device, config,
                                      run_dir / "train_sample" / f"epoch-{epoch + 1}-preds.csv",
                                      on_page=lambda done, total: heartbeat(eval_page=done, eval_pages=total))
                    sample = {"train" + key[3:]: value for key, value in sample.items() if key.startswith("val_")}
                    state.event("train_evaluated", epoch=epoch + 1, cer=sample["train_macro_cer"])
                    if writer:
                        writer.log({**sample, "epoch": epoch + 1, "stage": stage_index + 1}, global_step)
                accelerator.wait_for_everyone()
                if global_step >= total_steps:
                    break
            if global_step >= total_steps:
                break
    finally:
        progress.close()
        if writer:
            writer.close()
    if accelerator.is_main_process:
        if args.evaluate_holdout:
            best_adapter = run_dir / "best_adapter"
            if not best_adapter.exists():
                raise SystemExit("no best adapter was written; train at least one complete epoch first")
            unwrapped = accelerator.unwrap_model(model)
            unwrapped.load_adapter(str(best_adapter), adapter_name="selected_best", is_trainable=False)
            unwrapped.set_adapter("selected_best")
            holdout_rows = [dict(row, image_path=str(image_path(Path(config["data_root"]), row["page_id"]))) for row in rows if row["page_id"] in held_ids(Path(config["holdout"]))]
            holdout_result = evaluate(unwrapped, processor, holdout_rows, accelerator.device, config, run_dir / "preds.csv")
            (run_dir / "holdout_metrics.json").write_text(json.dumps(holdout_result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        scored = f"{best_cer:.4f}" if math.isfinite(best_cer) else "none (no held-out page was scored)"
        print(f"completed {config['run_id']} with best development macro CER {scored}")
    state.phase("finished", best_cer=json_cer(best_cer))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
