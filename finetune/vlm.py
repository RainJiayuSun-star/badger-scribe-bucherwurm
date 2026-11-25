"""Page-transcription model and batch helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

PROMPT = "Transcribe every visible text character exactly as written. Preserve spelling, case, punctuation, and reading order. Output only the transcription."


def cpu_embedding(embedding):
    """Frozen input embeddings kept on the CPU, which frees 2.4 GiB of GPU memory on Qwen3.8-27B."""
    import torch

    class Wrapped(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("anchor", torch.empty(0, device=embedding.weight.device), persistent=False)
            self.__dict__["cpu_module"] = embedding.cpu().requires_grad_(False)  # unregistered, so model.to() can't move it back

        @property
        def weight(self):
            return self.__dict__["cpu_module"].weight

        def forward(self, input_ids):
            return self.__dict__["cpu_module"](input_ids.cpu()).to(self.anchor.device)

    return Wrapped()


def lora_targets(model, config: dict[str, Any]) -> list[str]:
    """Names of the Linear modules that get a LoRA adapter."""
    import torch

    language_suffixes = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    if config.get("model_family") == "qwen3_5":
        # 48 of Qwen3.8-27B's 64 layers use linear attention, which has none of the suffixes above.
        language_suffixes |= {"in_proj_qkv", "in_proj_z", "out_proj"}
    targets = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        suffix = name.rsplit(".", 1)[-1]
        # Qwen-family models name the vision tower "visual"; LightOnOCR-3-1B (Pixtral) names it "vision_encoder".
        is_visual = name.startswith("visual.") or ".visual." in name or ".vision_encoder." in name
        is_projector = "merger" in name or "projector" in name or "vision_projection" in name
        if suffix in language_suffixes and not is_visual:
            targets.append(name)
        elif is_projector:
            targets.append(name)
        elif config.get("adapter_policy") == "vision_inclusive" and is_visual and suffix in {"qkv", "proj"}:
            targets.append(name)
    targets = sorted(set(targets))
    if not targets:
        raise RuntimeError("no LoRA target modules found; inspect this model's module names")
    return targets


def load_model_and_processor(config: dict[str, Any], local_rank: int):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoProcessor, BitsAndBytesConfig

    # The auto class resolves Qwen2.5-VL (Churro, olmOCR) and Qwen3-VL alike.
    from transformers import AutoModelForImageTextToText as ModelClass
    if config.get("model_class"):
        # Kurrent Transcriber 1B declares model_type mistral3, which the auto class maps to Mistral3; that
        # class names the vision weights differently, so they would load as random values.
        import transformers

        ModelClass = getattr(transformers, config["model_class"])

    cuda = torch.cuda.is_available()
    # Apple-silicon GPUs (MPS) run bf16; 4-bit loading needs bitsandbytes and so CUDA.
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if cuda else torch.bfloat16
    mode = str(config.get("quantization", "4bit")).lower()
    if mode not in {"4bit", "none"}:
        raise ValueError(f"quantization must be '4bit' or 'none', got {mode!r}")
    if mode == "4bit" and not cuda:
        raise SystemExit("quantization: 4bit needs an NVIDIA GPU; on a Mac use quantization: none")
    extra = {}
    if mode == "4bit":
        # Reading handwriting depends on the vision tower, so Qwen3.8 keeps it in bf16.
        skip = {"llm_int8_skip_modules": ["lm_head", "model.visual"]} if config.get("model_family") == "qwen3_5" else {}
        extra["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
            **skip,
        )
    # A pinned revision makes a rerun load the same weights; HF_HUB_CACHE can point at a local copy (EFabric: /models).
    revision = config.get("revision")
    processor = AutoProcessor.from_pretrained(config["model_id"], revision=revision, trust_remote_code=True)
    model = ModelClass.from_pretrained(
        config["model_id"],
        revision=revision,
        dtype=dtype,
        device_map={"": local_rank if cuda else "mps"},
        trust_remote_code=True,
        # Renames checkpoint keys on load, for weights saved under another architecture's names.
        **({"key_mapping": config["key_mapping"]} if config.get("key_mapping") else {}),
        **extra,
    )
    if config.get("model_family") == "qwen3_5":
        model.set_input_embeddings(cpu_embedding(model.get_input_embeddings()))
    model.config.use_cache = False
    # prepare_model_for_kbit_training casts unquantized weights to fp32: about 10 GiB more on Qwen3.8-27B.
    if mode == "4bit" and config.get("model_family") != "qwen3_5":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    targets = lora_targets(model, config)
    lora = LoraConfig(
        r=int(config.get("lora_rank", 16)),
        lora_alpha=int(config.get("lora_alpha", 32)),
        lora_dropout=float(config.get("lora_dropout", 0.05)),
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    return model, processor


def max_pixels_for(config: dict[str, Any], category: str | None) -> int:
    by_category = config.get("max_pixels_by_category") or {}
    return int(by_category.get(category, config.get("max_pixels", 1280 * 28 * 28)))


def page_image(config: dict[str, Any], image: str | Path | Image.Image, category: str | None) -> tuple[Any, int | None]:
    """The image and pixel cap for one page.

    With `image_longest_edge` set (olmOCR's card: longest side 1288 px, upscaled when smaller), the
    page is resized to it with LANCZOS, as finetune.screen_base did, and gets no cap; a category with
    its own max_pixels_by_category entry keeps that budget instead. Unset, the page is unchanged.
    """
    edge = config.get("image_longest_edge")
    if not edge or category in (config.get("max_pixels_by_category") or {}):
        return image, max_pixels_for(config, category)
    if not isinstance(image, Image.Image):
        with Image.open(image) as source:
            image = source.convert("RGB")
    scale = int(edge) / max(image.size)
    return image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.LANCZOS), None


def messages(image: str | Path | Image.Image, text: str | None = None, max_pixels: int | None = None,
             config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    config = config or {}
    image_value = str(image) if isinstance(image, Path) else image
    image_item: dict[str, Any] = {"type": "image", "image": image_value}
    if max_pixels:
        image_item["max_pixels"] = int(max_pixels)
    prompt = config.get("prompt", PROMPT)
    # An empty prompt sends the image alone, as Kurrent Transcriber 1B was trained.
    content: list[dict[str, Any]] = [image_item] + ([{"type": "text", "text": prompt}] if prompt else [])
    if config.get("prompt_first"):
        content.reverse()
    result = [{"role": "user", "content": content}]
    if text is not None:
        result.append({"role": "assistant", "content": [{"type": "text", "text": text}]})
    return result


def _chat_text(processor, item, add_generation_prompt: bool, config: dict[str, Any]) -> str:
    # Qwen3.8's template thinks by default: it adds a reasoning system prompt and leaves <think> open.
    extra = {"enable_thinking": False} if config.get("model_family") in {"lighton", "qwen3_5"} else {}
    return processor.apply_chat_template(item, tokenize=False, add_generation_prompt=add_generation_prompt, **extra)


def _vision_inputs(message_batch: list[list[dict[str, Any]]], patch_size: int = 14, model_family: str = "qwen"):
    if model_family == "lighton":
        # LightOn's processor owns its 2,048-token image budget; images are already materialized above.
        return [[item["image"] for item in messages[0]["content"] if item["type"] == "image"] for messages in message_batch], None
    try:
        from qwen_vl_utils import process_vision_info
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("Install qwen-vl-utils to train Qwen-family VLMs") from exc
    images, videos = process_vision_info(message_batch, image_patch_size=patch_size)
    return images, videos


def mask_illegible(labels, tokenizer) -> int:
    """Set the label of every target token containing `#` to -100. Returns how many."""
    masked = 0
    for index, token_id in enumerate(labels.view(-1).tolist()):
        if token_id != -100 and "#" in tokenizer.decode([token_id]):
            labels.view(-1)[index] = -100
            masked += 1
    return masked


def augmentation_key(row: dict[str, Any]) -> str:
    """Seed key for a page's augmentation; repeated pages get one each, others keep the page ID."""
    return f"{row['page_id']}#{row['repeat']}" if row.get("repeat") else row["page_id"]


def collate_train(rows: list[dict[str, Any]], processor, device, epoch: int, augmenter, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build labels that score assistant tokens only, not the instruction."""
    config = config or {}
    patch = int(config.get("image_patch_size", 14))
    materialized = []
    for row in rows:
        with Image.open(row["image_path"]) as source:
            image = augmenter.apply(source, augmentation_key(row), epoch) if augmenter else source.convert("RGB")
        materialized.append((row, *page_image(config, image, row.get("category"))))
    # Train on the cleaned target when finetune.prep supplied one.
    full_messages = [messages(image, row.get("target", row["text"]), pixels, config) for row, image, pixels in materialized]
    prompt_messages = [messages(image, None, pixels, config) for _, image, pixels in materialized]
    full_texts = [_chat_text(processor, item, False, config) for item in full_messages]
    prompt_texts = [_chat_text(processor, item, True, config) for item in prompt_messages]
    family = config.get("model_family", "qwen")
    images, videos = _vision_inputs(full_messages, patch, family)
    batch = processor(text=full_texts, images=images, videos=videos, padding=True, return_tensors="pt")
    prompt_images, prompt_videos = _vision_inputs(prompt_messages, patch, family)
    prompts = processor(text=prompt_texts, images=prompt_images, videos=prompt_videos, padding=True, return_tensors="pt")
    labels = batch["input_ids"].clone()
    labels[labels == processor.tokenizer.pad_token_id] = -100
    prompt_lengths = prompts["attention_mask"].sum(dim=1).tolist()
    for index, length in enumerate(prompt_lengths):
        labels[index, : int(length)] = -100
    if config.get("mask_illegible", True):
        mask_illegible(labels, processor.tokenizer)
    batch["labels"] = labels
    max_len = int(config.get("max_seq_length", 0) or 0)
    if max_len and batch["input_ids"].shape[1] > max_len:
        # Image tokens come first, so cutting the tail drops only target text.
        prompt_max = max(int(length) for length in prompt_lengths)
        if prompt_max >= max_len:
            raise ValueError(f"{rows[0]['page_id']}: image and prompt use {prompt_max} tokens, over max_seq_length={max_len}; lower max_pixels")
        print(f"warning: {rows[0]['page_id']} truncated from {batch['input_ids'].shape[1]} to {max_len} tokens")
        for key in ("input_ids", "attention_mask", "labels"):
            batch[key] = batch[key][:, :max_len]
    if config.get("target_logits_only"):
        # Same loss, less memory: lm_head runs from the last prompt token on, not over the image tokens
        # (full fp32 logits of a 3,000-token page take several GiB in the loss and its backward).
        keep = batch["labels"].shape[1] - min(int(length) for length in prompt_lengths) + 1
        batch["labels"], batch["logits_to_keep"] = batch["labels"][:, -keep:], keep
    return {key: value.to(device) if hasattr(value, "to") else value for key, value in batch.items()}


class LoopStopper:
    """Stopping criterion: end generation once the output contains a loop.

    Checks every `every` new tokens, so a looping page stops early instead of
    running to max_new_tokens. Batch size 1, as in generate_texts.
    """

    def __init__(self, tokenizer, prompt_length: int, every: int = 64):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.every = every

    def __call__(self, input_ids, scores, **kwargs):
        import torch

        from .loopguard import has_loop

        new = input_ids.shape[1] - self.prompt_length
        stop = new > 0 and new % self.every == 0 and has_loop(
            self.tokenizer.decode(input_ids[0, self.prompt_length:], skip_special_tokens=True))
        return torch.full((input_ids.shape[0],), bool(stop), dtype=torch.bool, device=input_ids.device)


def _decode_once(model, processor, inputs, max_new_tokens: int, guard: bool, temperature: float | None) -> str:
    import torch
    from transformers import StoppingCriteriaList

    extra: dict[str, Any] = {}
    if guard:
        extra["stopping_criteria"] = StoppingCriteriaList([LoopStopper(processor.tokenizer, inputs["input_ids"].shape[1])])
    if temperature:
        extra.update(do_sample=True, temperature=temperature, top_p=1.0)
    else:
        extra["do_sample"] = False
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, **extra)
    trimmed = [ids[len(source):] for source, ids in zip(inputs["input_ids"], generated)]
    return processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]


def generate_texts(model, processor, rows: list[dict[str, Any]], device, max_new_tokens: int, config: dict[str, Any] | None = None,
                   on_page=None) -> tuple[list[str], list[dict[str, int]]]:
    """Transcribe each row greedily. Returns the texts and per-page decode info.

    `on_page(done, total)`, if given, is called after each page (progress reporting).

    With the loop guard on, a looping output is cut back to its first copy. If
    `loop_retry_temperatures` is set, a page whose greedy output looped, or came
    out nearly empty, is decoded again with sampling at each temperature in turn;
    the first retry that neither loops nor comes out nearly empty is used, and
    otherwise the cut greedy output is kept. Sampling is seeded per page.
    """
    import hashlib

    import torch

    from .loopguard import cut_loops

    config = config or {}
    patch = int(config.get("image_patch_size", 14))
    guard = bool(config.get("loop_guard", True))
    temperatures = [float(t) for t in config.get("loop_retry_temperatures") or []]
    min_chars = int(config.get("retry_min_chars", 40))
    outputs: list[str] = []
    infos: list[dict[str, int]] = []
    for row in rows:
        image, pixels = page_image(config, row["image_path"], row.get("category"))
        item = messages(image, None, pixels, config)
        text = _chat_text(processor, item, True, config)
        images, videos = _vision_inputs([item], patch, config.get("model_family", "qwen"))
        inputs = processor(text=[text], images=images, videos=videos, padding=True, return_tensors="pt")
        inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
        decoded = _decode_once(model, processor, inputs, max_new_tokens, guard, None)
        looped = False
        if guard:
            decoded, looped = cut_loops(decoded)
        info = {"loop_cut": int(looped), "retry_used": 0}
        if temperatures and (looped or len(decoded.strip()) < min_chars):
            seed = int(hashlib.sha256(row["page_id"].encode()).hexdigest()[:8], 16)
            for attempt, temperature in enumerate(temperatures, start=1):
                torch.manual_seed(seed + attempt)
                candidate, candidate_looped = cut_loops(_decode_once(model, processor, inputs, max_new_tokens, guard, temperature))
                if not candidate_looped and len(candidate.strip()) >= min_chars:
                    decoded, info["retry_used"] = candidate, attempt
                    break
        outputs.append(decoded)
        infos.append(info)
        if on_page:
            on_page(len(outputs), len(rows))
    return outputs, infos
