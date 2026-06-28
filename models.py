"""
Model loading + inference for the 4 supported task types.

Design notes (interview-relevant):
- We use HF `transformers.pipeline()` instead of hand-wiring
  AutoModel/AutoTokenizer/AutoProcessor. pipeline() bundles
  preprocessing + model + postprocessing, which is the right call for an
  inference *server* where we just need "input in, structured output out"
  for 4 fixed task types. If we needed custom batching logic or to share a
  tokenizer across tasks, we'd drop down to the raw model classes.
- Models are loaded LAZILY and cached in a module-level dict, keyed by
  task_type. The first request for a given task type pays the model-load
  cost (can be 5-30s depending on the model); every request after that is
  fast. In Phase 1 (single process) this is fine. In Phase 2, each worker
  process will import this module and build its own cache -- this is
  exactly why a worker *pool* helps: each process only pays the load cost
  once, then reuses warm models across many jobs, instead of reloading per
  request.
- Device selection: defaults to CPU. This looks like a step down from
  using the Apple GPU (MPS), but it's deliberate for this project: MPS is
  a single physical GPU with no fair-sharing across OS processes, so when
  N worker processes each open their own Metal context against it, they
  serialize/contend instead of running in parallel -- multiprocessing
  speedup would disappear or even go negative. CPU, on the other hand, has
  N independent cores (12 on this machine), so N worker processes actually
  do get N-way parallelism. Set INFERENCE_DEVICE=mps to override for
  single-worker experimentation.
"""

import base64
import io
import os

import torch
from PIL import Image
from transformers import pipeline

DEVICE = os.environ.get("INFERENCE_DEVICE", "cpu")

MODEL_IDS = {
    "image_classification": "google/vit-base-patch16-224",
    "sentiment": "distilbert-base-uncased-finetuned-sst-2-english",
    "summarization": "facebook/bart-large-cnn",
    "object_detection": "facebook/detr-resnet-50",
}

_PIPELINE_TASK_NAME = {
    "image_classification": "image-classification",
    "sentiment": "sentiment-analysis",
    "summarization": "summarization",
    "object_detection": "object-detection",
}

_pipelines = {}


def get_pipeline(task_type: str):
    if task_type not in MODEL_IDS:
        raise ValueError(f"Unknown task_type: {task_type}")

    if task_type not in _pipelines:
        print(f"[models] loading {MODEL_IDS[task_type]} for task '{task_type}' on device={DEVICE} ...")
        _pipelines[task_type] = pipeline(
            task=_PIPELINE_TASK_NAME[task_type],
            model=MODEL_IDS[task_type],
            device=DEVICE,
        )
        print(f"[models] loaded {task_type}")

    return _pipelines[task_type]


def preload_all():
    """Eagerly load all 4 models. Call this once at server startup so the
    first real request isn't the one paying the load cost."""
    for task_type in MODEL_IDS:
        get_pipeline(task_type)


def _load_image(input_data: dict) -> Image.Image:
    if "image_base64" in input_data:
        raw = base64.b64decode(input_data["image_base64"])
        return Image.open(io.BytesIO(raw)).convert("RGB")
    if "image_url" in input_data:
        import requests
        resp = requests.get(input_data["image_url"], timeout=10)
        resp.raise_for_status()
        return Image.open(io.BytesIO(resp.content)).convert("RGB")
    raise ValueError("image task requires 'image_base64' or 'image_url' in input")


def run_inference(task_type: str, input_data: dict) -> dict:
    """Run inference for a single job. Returns a JSON-serializable dict."""
    pipe = get_pipeline(task_type)

    if task_type == "sentiment":
        text = input_data["text"]
        out = pipe(text)[0]
        return {"label": out["label"], "score": round(out["score"], 4)}

    if task_type == "summarization":
        text = input_data["text"]
        max_length = input_data.get("max_length", 130)
        min_length = input_data.get("min_length", 30)
        out = pipe(text, max_length=max_length, min_length=min_length, do_sample=False)[0]
        return {"summary": out["summary_text"]}

    if task_type == "image_classification":
        image = _load_image(input_data)
        out = pipe(image, top_k=5)
        return {"predictions": [{"label": o["label"], "score": round(o["score"], 4)} for o in out]}

    if task_type == "object_detection":
        image = _load_image(input_data)
        out = pipe(image)
        return {
            "detections": [
                {
                    "label": o["label"],
                    "score": round(o["score"], 4),
                    "box": o["box"],
                }
                for o in out
                if o["score"] > 0.5
            ]
        }

    raise ValueError(f"Unhandled task_type: {task_type}")
