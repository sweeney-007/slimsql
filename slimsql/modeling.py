"""Load a model in a chosen precision, with an optional LoRA adapter.

Precision ("quant") options:

| name          | where      | how                                                    |
|---------------|------------|--------------------------------------------------------|
| fp32          | CPU/GPU    | full precision baseline                                |
| bf16 / fp16   | GPU (bf16 also CPU) | half precision                                |
| int8-dynamic  | CPU        | PyTorch dynamic int8 of every nn.Linear, one scale per matrix (PyTorch default) |
| int8-pc       | CPU        | same, one scale per output channel                     |
| int8-pc-mixed | CPU        | per-channel, but MLP down_proj layers kept in fp32     |
| int8 / nf4    | CUDA GPU   | bitsandbytes 8-bit / 4-bit NormalFloat (QLoRA format)  |
"""
from __future__ import annotations

import io
import time
from dataclasses import dataclass

import torch

CPU_INT8 = ("int8-dynamic", "int8-pc", "int8-pc-mixed")
QUANTS = ("fp32", "bf16", "fp16", *CPU_INT8, "int8", "nf4")
DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _gpu_half() -> torch.dtype:
    """bf16 on Ampere or newer GPUs, fp16 on older ones (e.g. the free Colab T4)."""
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def bnb_config(quant: str):
    from transformers import BitsAndBytesConfig

    if quant == "nf4":
        return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_use_double_quant=True,
                                  bnb_4bit_compute_dtype=_gpu_half())
    if quant == "int8":
        return BitsAndBytesConfig(load_in_8bit=True)
    raise ValueError(quant)


@dataclass
class Loaded:
    model: torch.nn.Module
    tokenizer: object
    quant: str
    device: str
    load_seconds: float
    size_mb: float


def load_tokenizer(name: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"  # for batched generation
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(name: str = DEFAULT_MODEL, quant: str = "fp32", adapter: str | None = None,
               device: str = "auto", for_training: bool = False) -> Loaded:
    from transformers import AutoModelForCausalLM

    if quant not in QUANTS:
        raise ValueError(f"quant must be one of {QUANTS}")
    device = pick_device(device)
    if quant in ("int8", "nf4") and device != "cuda":
        raise RuntimeError(f"{quant} uses bitsandbytes and needs a CUDA GPU (try Colab)")
    if quant in CPU_INT8 and device != "cpu":
        raise RuntimeError(f"{quant} is a CPU-only scheme")
    if quant == "fp16" and device == "cpu":
        raise RuntimeError("fp16 matmuls are not supported well on CPU; use bf16 or fp32")

    t0 = time.perf_counter()
    kwargs: dict = {}
    if quant in ("int8", "nf4"):
        kwargs["quantization_config"] = bnb_config(quant)
        kwargs["device_map"] = {"": 0}
    else:
        kwargs["dtype"] = {"fp32": torch.float32, "bf16": torch.bfloat16,
                                 "fp16": torch.float16}.get(quant, torch.float32)
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    if quant not in ("int8", "nf4"):
        model.to(device)

    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, is_trainable=for_training)
        if not for_training and quant not in ("int8", "nf4"):
            model = model.merge_and_unload()  # no adapter overhead at inference

    if quant in CPU_INT8:
        model = quantize_dynamic_int8(model, per_channel=quant != "int8-dynamic",
                                      keep_fp32=("down_proj",) if quant == "int8-pc-mixed" else ())
    if not for_training:
        model.eval()
    tok = load_tokenizer(name)
    return Loaded(model, tok, quant, device, time.perf_counter() - t0, model_size_mb(model))


def quantize_dynamic_int8(model: torch.nn.Module, per_channel: bool = False,
                          keep_fp32: tuple[str, ...] = ()) -> torch.nn.Module:
    """Int8 weights for Linear layers; activations quantized on the fly (CPU).

    per_channel: one scale per output row instead of one per matrix, so a few
        large weights don't crush the precision of all the others.
    keep_fp32: layer-name suffixes to leave in full precision (e.g. down_proj,
        whose inputs carry the largest activation outliers in LLMs).
    The output head (lm_head) is always kept in fp32: it is tied to the
    embeddings in small Qwen models and is very sensitive to rounding.
    """
    from torch.ao.quantization import default_dynamic_qconfig, per_channel_dynamic_qconfig

    qconfig = per_channel_dynamic_qconfig if per_channel else default_dynamic_qconfig
    spec = {name: qconfig for name, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and not name.endswith("lm_head")
            and not any(name.endswith(k) for k in keep_fp32)}
    # inplace keeps the head tied to the (shared) embedding weights
    return torch.ao.quantization.quantize_dynamic(model, spec, dtype=torch.qint8, inplace=True)


def model_size_mb(model: torch.nn.Module) -> float:
    """Size of the weights as stored (works for float, dynamic-int8 and bnb models)."""
    if hasattr(model, "get_memory_footprint") and not _has_dynamic_quant(model):
        return model.get_memory_footprint() / 2**20
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 2**20


def _has_dynamic_quant(model: torch.nn.Module) -> bool:
    return any("quantized" in type(m).__module__ for m in model.modules())


@torch.inference_mode()
def generate(loaded: Loaded, prompts: list[str], max_new_tokens: int = 128) -> tuple[list[str], dict]:
    """Greedy, batched generation. Returns texts and timing stats."""
    tok, model = loaded.tokenizer, loaded.model
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    enc = {k: v.to(loaded.device if loaded.quant not in ("int8", "nf4") else "cuda") for k, v in enc.items()}
    t0 = time.perf_counter()
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    if loaded.device == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    new = out[:, enc["input_ids"].shape[1]:]
    texts = tok.batch_decode(new, skip_special_tokens=True)
    n_new = int((new != tok.pad_token_id).sum())
    return texts, {"seconds": dt, "new_tokens": n_new, "prompt_tokens": int(enc["attention_mask"].sum()),
                   "batch": len(prompts)}
