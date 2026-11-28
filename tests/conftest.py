import pytest

SCHEMA = "CREATE TABLE sales (id INT, region TEXT, amount REAL);"
CONTEXT = SCHEMA + " INSERT INTO sales VALUES (1, 'EU', 10.0), (2, 'US', 20.0), (3, 'EU', 5.5);"


class FakeTokenizer:
    """Character-level tokenizer with a chat template, enough for data tests."""

    eos_token = "|"
    pad_token = "|"
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 250 + 1 for c in text]}


@pytest.fixture
def tok():
    return FakeTokenizer()


def tiny_qwen(seed: int = 0):
    """A randomly initialised 2-layer Qwen2 model: tests the real code paths in seconds."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)
    return Qwen2ForCausalLM(cfg).eval()
