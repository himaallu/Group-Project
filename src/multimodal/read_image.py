"""Read the text written inside a photo (H11).

What it does
    Many forwarded posts are screenshots or images with text on them. This module
    asks Qwen2.5-VL-7B-Instruct, 4-bit quantised (NF4), to transcribe that text
    exactly, in its original language (English, Arabic or both). The text is then
    added to the post's message, so the existing claim extractor and text pipeline
    check it like any typed claim.

    Results are cached per image in features/multimodal/ocr_<model>.jsonl (e.g.
    ocr_qwen2.5-vl-7b-instruct.jsonl, one file per model), so the model runs once and can then be unloaded before the text models load (one
    16 GB T4 cannot hold every model at once).

Inputs
    Image paths (JPEG/PNG). Model: Qwen/Qwen2.5-VL-7B-Instruct, or set env TWINCHECK_VLM
    (e.g. Qwen/Qwen2.5-VL-3B-Instruct, about 2x faster).

Outputs
    read_text(path) -> {"text": str ("" if no text), "lang": "en"|"ar"|"mixed"|None}

How to run
    python -m src.multimodal.read_image --images data/raw/vision/verite/images_extracted/images --limit 10
"""

from __future__ import annotations

import argparse
import json
import os
import time
from functools import lru_cache
from pathlib import Path

PROMPT = ("Transcribe all text that is written in this image, exactly as written and in "
          "its original language. Do not describe the image and do not translate. "
          "If the image contains no text, answer only: NONE")
MAX_NEW_TOKENS = 160
MAX_PIXELS = 768 * 28 * 28      # at most ~768 image tokens per photo (speed + T4 memory)


def model_name() -> str:
    return os.environ.get("TWINCHECK_VLM", "Qwen/Qwen2.5-VL-7B-Instruct")


# One cache file per model, so 7B and 3B answers are never mixed. TWINCHECK_CACHE_DIR
# can point at a Google Drive folder so progress survives a Colab disconnect.
CACHE_DIR = Path(os.environ.get("TWINCHECK_CACHE_DIR", "features/multimodal"))
CACHE = CACHE_DIR / f"ocr_{model_name().split('/')[-1].lower()}.jsonl"


@lru_cache(maxsize=1)
def _load():
    """(model, processor) loaded once in 4-bit NF4, entirely on the GPU.

    device_map={"": 0} puts every layer on GPU 0. With device_map="auto" a layer
    that does not fit is moved to the CPU without an error, which makes generation
    hundreds of times slower; here that case fails loudly instead.
    """
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    if not torch.cuda.is_available():
        raise RuntimeError("No GPU: Runtime -> Change runtime type -> T4 GPU, then rerun.")
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name(), quantization_config=quant, device_map={"": 0}, torch_dtype=torch.float16).eval()
    print(f"{model_name()} loaded on {torch.cuda.get_device_name(0)}: "
          f"{model.get_memory_footprint() / 1e9:.1f} GB", flush=True)
    return model, AutoProcessor.from_pretrained(model_name())


def shrink(image, max_pixels: int = MAX_PIXELS):
    """Scale the photo down so width x height <= max_pixels (never up).

    Done here rather than with the processor's min/max_pixels options, whose names
    changed in transformers 5. Fewer pixels = fewer image tokens = faster.
    """
    from PIL import Image

    area = image.width * image.height
    if area <= max_pixels:
        return image
    scale = (max_pixels / area) ** 0.5
    return image.resize((max(28, int(image.width * scale)), max(28, int(image.height * scale))),
                        Image.BICUBIC)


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
    image = shrink(Image.open(path).convert("RGB"))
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
        todo = [p for p in paths if image_key(p) not in cache and Path(p).exists()]
        print(f"{len(todo)} photos to read ({len(paths) - len(todo)} done or missing)", flush=True)
        for i, path in enumerate(todo, start=1):
            start = time.time()
            cache[image_key(path)] = transcribe(path)
            f.write(json.dumps({"key": image_key(path), "text": cache[image_key(path)]},
                               ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i}/{len(todo)}] {time.time() - start:.1f}s {image_key(path)}", flush=True)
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
