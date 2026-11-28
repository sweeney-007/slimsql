"""LoRA and quantization on a tiny random Qwen2 model (same code paths as the real one)."""
import copy

import torch
from peft import LoraConfig, get_peft_model

from slimsql.modeling import model_size_mb, quantize_dynamic_int8

from .conftest import tiny_qwen


def batch():
    torch.manual_seed(1)
    x = torch.randint(1, 256, (4, 16))
    return {"input_ids": x, "labels": x.clone(), "attention_mask": torch.ones_like(x)}


def test_lora_trains_only_adapters_and_reduces_loss():
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"]
    model = get_peft_model(tiny_qwen(), LoraConfig(r=8, lora_alpha=16, target_modules=targets,
                                                   task_type="CAUSAL_LM"))
    frozen_before = model.base_model.model.model.layers[0].mlp.up_proj.weight.clone()
    params = [p for p in model.parameters() if p.requires_grad]
    assert params and all("lora_" in n for n, p in model.named_parameters() if p.requires_grad)
    opt = torch.optim.AdamW(params, lr=1e-2)
    b = batch()
    model.train()
    first = model(**b).loss.item()
    for _ in range(30):
        loss = model(**b).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
    assert loss.item() < first * 0.9
    assert torch.equal(frozen_before, model.base_model.model.model.layers[0].mlp.up_proj.weight)


def test_merged_adapter_gives_same_outputs():
    model = get_peft_model(tiny_qwen(), LoraConfig(r=4, target_modules=["q_proj", "v_proj", "down_proj"],
                                                   task_type="CAUSAL_LM", init_lora_weights=False))
    model.eval()
    x = batch()["input_ids"]
    with torch.no_grad():
        before = model(x).logits
        merged = model.merge_and_unload()
        after = merged(x).logits
    assert torch.allclose(before, after, atol=1e-4)


def test_dynamic_int8_shrinks_model_and_stays_close():
    fp = tiny_qwen()
    q = quantize_dynamic_int8(copy.deepcopy(fp))
    assert type(q.model.layers[0].mlp.up_proj).__module__.startswith("torch.ao.nn.quantized")
    assert isinstance(q.lm_head, torch.nn.Linear)                       # head kept in fp32
    assert q.lm_head.weight.data_ptr() == q.model.embed_tokens.weight.data_ptr()  # still tied
    x = batch()["input_ids"]
    with torch.no_grad():
        a, b = fp(x).logits, q(x).logits
    assert torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0) > 0.99
    assert model_size_mb(q) < model_size_mb(fp)


def test_greedy_generation_runs_on_quantized_model():
    q = quantize_dynamic_int8(tiny_qwen())
    out = q.generate(batch()["input_ids"][:1], max_new_tokens=5, do_sample=False, pad_token_id=0)
    assert out.shape == (1, 21)


def test_per_channel_and_mixed_int8_options():
    q = quantize_dynamic_int8(tiny_qwen(), per_channel=True, keep_fp32=("down_proj",))
    layer = q.model.layers[0].mlp
    assert isinstance(layer.down_proj, torch.nn.Linear)                       # kept fp32
    assert layer.up_proj.weight().qscheme() in (torch.per_channel_affine, torch.per_channel_symmetric)
    pt = quantize_dynamic_int8(tiny_qwen())
    assert pt.model.layers[0].mlp.up_proj.weight().qscheme() in (torch.per_tensor_affine, torch.per_tensor_symmetric)
