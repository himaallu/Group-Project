"""Read the text written inside a photo (H11).

What it does
    Many forwarded posts are screenshots or images with text on them. This module
    asks Qwen2.5-VL-7B-Instruct, 4-bit quantised (NF4), to transcribe that text
    exactly, in its original language (English, Arabic or both). The text is then
    added to the post's message, so the existing claim extractor and text pipeline
    check it like any typed claim.

    Results are cached per image in features/multimodal/ocr_qwen25vl7b.jsonl, so the
    7B model runs once and can then be unloaded before the text models load (one
    16 GB T4 cannot hold every model at once).

Inputs
    Image paths (JPEG/PNG). Model: Qwen/Qwen2.5-VL-7B-Instruct (env TWINCHECK_VLM).

Outputs
    read_text(path) -> {"text": str ("" if no text), "lang": "en"|"ar"|"mixed"|None}

How to run
    python -m src.multimodal.read_image --images data/raw/vision/verite/images_extracted/images --limit 10
"""

from __future__ import annotations

import argparse
import json
import os
from functools import lru_cache
from pathlib import Path

CACHE = Path("features/multimodal/ocr_qwen25vl7b.jsonl")
PROMPT = ("Transcribe all text that is written in this image, exactly as written and in "
          "its original language. Do not describe the image and do not translate. "
          "If the image contains no text, answer only: NONE")
MAX_NEW_TOKENS = 256
MIN_PIXELS, MAX_PIXELS = 256 * 28 * 28, 1024 * 28 * 28   # keeps a T4 within memory


def model_name() -> str:
    return os.environ.get("TWINCHECK_VLM", "Qwen/Qwen2.5-VL-7B-Instruct")


@lru_cache(maxsize=1)
def _load():
    """(model, processor) loaded once in 4-bit NF4."""
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name(), quantization_config=quant, device_map="auto", torch_dtype=torch.float16).eval()
    processor = AutoProcessor.from_pretrained(model_name(), min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    return model, processor


def unload() -> None:
    """Free the GPU memory held by the vision-language model."""
    import gc

    import torch
    _load.cache_clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def clean_answer(answer: str) -> str:
    """Model answer -> transcribed text ("" when the model says there is none)."""
    text = answer.strip().strip("`").strip()
    return "" if text.upper().rstrip(".") in {"NONE", "NO TEXT", ""} else text


def transcribe(path: str) -> str:
    """Run the model on one image and return the cleaned text."""
    import torch
    from PIL import Image

    model, processor = _load()
    image = Image.open(path).convert("RGB")
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    answer = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    return clean_answer(answer)


def load_cache(path: Path = CACHE) -> dict[str, str]:
    """{image key: text} from the cache file (empty if none yet)."""
    if not path.exists():
        return {}
    return {r["key"]: r["text"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def image_key(path: str) -> str:
    """Cache key for an image: its parent folder name + file name."""
    p = Path(path)
    return f"{p.parent.name}/{p.name}"


def read_texts(paths: list[str], cache_path: Path = CACHE) -> dict[str, str]:
    """Text of every image, using and extending the cache. Missing files are skipped."""
    cache = load_cache(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as f:
        for path in paths:
            key = image_key(path)
            if key in cache or not Path(path).exists():
                continue
            cache[key] = transcribe(path)
            f.write(json.dumps({"key": key, "text": cache[key]}, ensure_ascii=False) + "\n")
            f.flush()
    return {path: cache[image_key(path)] for path in paths if image_key(path) in cache}


def read_text(path: str) -> dict:
    """Text inside one image and its language (see module docstring)."""
    from src.pipeline import detect_language

    text = read_texts([path]).get(path, "")
    return {"text": text, "lang": detect_language(text) if text else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--images", required=True, help="folder of images")
    ap.add_argument("--limit", type=int, default=10)
    args = ap.parse_args()
    paths = sorted(str(p) for p in Path(args.images).iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:args.limit]
    for path, text in read_texts(paths).items():
        print(Path(path).name, "|", text[:120].replace("\n", " ") or "(no text)")


if __name__ == "__main__":
    main()
