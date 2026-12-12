"""Unit tests for manual PyTorch LoRA injection, zero-init, and merge/unmerge equivalence."""

from pathlib import Path

import torch
import torch.nn as nn

from llm_lab.lora.manual_lora import LoRALinear, count_trainable_parameters, inject_lora
from llm_lab.train.sft_lora import load_config


class ToyAttentionBlock(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(torch.tanh(self.q_proj(x) + self.k_proj(x) + self.v_proj(x)))


def test_lora_zero_init_preserves_output() -> None:
    torch.manual_seed(0)
    model = ToyAttentionBlock(32)
    x = torch.randn(2, 8, 32)
    with torch.no_grad():
        y_before = model(x)

    replaced = inject_lora(model, target_modules=("q_proj", "v_proj"), r=4, alpha=8.0, dropout=0.0)
    assert set(replaced) == {"q_proj", "v_proj"}

    with torch.no_grad():
        y_after = model(x)
    assert torch.allclose(y_before, y_after, atol=1e-6)


def test_lora_freezes_base_and_merges_identically() -> None:
    torch.manual_seed(1)
    model = ToyAttentionBlock(32)
    inject_lora(model, target_modules=("q_proj", "v_proj"), r=4, alpha=16.0, dropout=0.0)

    stats = count_trainable_parameters(model)
    # 2 layers * (4*32 + 32*4) = 512 trainable params out of 4*32*32 + 512 = 4608
    assert stats["trainable_params"] == 512
    assert stats["total_params"] == 4608

    x = torch.randn(2, 8, 32)
    target = torch.randn(2, 8, 32)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-2)
    for _ in range(5):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(x), target)
        loss.backward()
        opt.step()

    with torch.no_grad():
        y_unmerged = model(x)
        for mod in model.modules():
            if isinstance(mod, LoRALinear):
                mod.merge()
        y_merged = model(x)
        assert torch.allclose(y_unmerged, y_merged, atol=1e-5)

        for mod in model.modules():
            if isinstance(mod, LoRALinear):
                mod.unmerge()
        y_unmerged_again = model(x)
        assert torch.allclose(y_unmerged, y_unmerged_again, atol=1e-5)


def test_yaml_configs_parse() -> None:
    root = Path(__file__).resolve().parents[1]
    for name in ("sft_gemma_qlora.yaml", "sft_base_lora.yaml", "sft_colab_t4_qlora.yaml"):
        cfg = load_config(root / "configs" / name)
        assert "model" in cfg and "lora" in cfg and "training" in cfg


def test_eval_prompts_load() -> None:
    from llm_lab.ops.chain_and_eval import load_eval_prompts

    root = Path(__file__).resolve().parents[1]
    prompts = load_eval_prompts(root / "data" / "eval_prompts.jsonl")
    assert len(prompts) >= 3
    assert all("id" in p and "prompt" in p for p in prompts)
