"""Inspect open-weight Hugging Face LLM architectures, linear modules, and VRAM budgets.

Usage:
    uv run llm-inspect google/gemma-3-4b-it --config-only
    uv run llm-inspect <hf-model-id> --load-meta
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import torch
import torch.nn as nn
import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table
from transformers import AutoConfig, AutoModelForCausalLM

load_dotenv()

app = typer.Typer(help="Inspect open-weight LLM architecture, linear layers, and VRAM footprint.")
console = Console()


def extract_arch_summary(config: Any) -> dict[str, Any]:
    """Extract key architectural fields from a Hugging Face model config (handles multimodal wrappers)."""
    text_cfg = getattr(config, "text_config", config)
    num_heads = getattr(text_cfg, "num_attention_heads", None)
    num_kv_heads = getattr(text_cfg, "num_key_value_heads", num_heads)
    gqa_ratio = f"{num_heads // num_kv_heads}:1" if (num_heads and num_kv_heads) else "N/A"

    return {
        "model_type": getattr(config, "model_type", "unknown"),
        "architectures": ", ".join(getattr(config, "architectures", []) or ["unknown"]),
        "vocab_size": getattr(text_cfg, "vocab_size", "N/A"),
        "hidden_size": getattr(text_cfg, "hidden_size", "N/A"),
        "num_hidden_layers": getattr(text_cfg, "num_hidden_layers", "N/A"),
        "num_attention_heads": num_heads or "N/A",
        "num_key_value_heads": num_kv_heads or "N/A",
        "gqa_ratio": gqa_ratio,
        "head_dim": getattr(text_cfg, "head_dim", "N/A"),
        "intermediate_size": getattr(text_cfg, "intermediate_size", "N/A"),
        "hidden_act": getattr(text_cfg, "hidden_act", getattr(text_cfg, "hidden_activation", "N/A")),
        "max_position_embeddings": getattr(text_cfg, "max_position_embeddings", "N/A"),
        "rope_theta": getattr(text_cfg, "rope_theta", "N/A"),
        "sliding_window": getattr(text_cfg, "sliding_window", None),
        "num_local_experts": getattr(text_cfg, "num_local_experts", None),
        "num_experts_per_tok": getattr(text_cfg, "num_experts_per_tok", None),
    }


def summarize_linear_modules(model: nn.Module) -> dict[str, tuple[int, int]]:
    """Return {leaf_name: (count, total_params)} for every nn.Linear in the model."""
    counts: Counter[str] = Counter()
    params: Counter[str] = Counter()
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            leaf = name.split(".")[-1]
            counts[leaf] += 1
            params[leaf] += sum(p.numel() for p in module.parameters())
    return {k: (counts[k], params[k]) for k in sorted(counts.keys())}


def register_layer_hooks(
    model: nn.Module,
    name_substring: str = "mlp",
) -> tuple[dict[str, dict[str, float]], list[torch.utils.hooks.RemovableHandle]]:
    """Attach forward hooks to inspect activation shapes and L2 norms without editing model code."""
    stats: dict[str, dict[str, float]] = {}
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(layer_name: str):
        def _hook(_module: nn.Module, _inp: Any, out: Any) -> None:
            tensor = out[0] if isinstance(out, tuple) else out
            if isinstance(tensor, torch.Tensor):
                with torch.no_grad():
                    stats[layer_name] = {
                        "shape": list(tensor.shape),
                        "mean": float(tensor.float().mean().item()),
                        "std": float(tensor.float().std().item()),
                        "l2_norm": float(tensor.float().norm().item()),
                    }

        return _hook

    for name, mod in model.named_modules():
        if name_substring in name and len(list(mod.children())) == 0:
            handles.append(mod.register_forward_hook(_make_hook(name)))
    return stats, handles


@app.command()
def inspect(
    model_id: str = typer.Argument(..., help="Hugging Face repo ID or local path"),
    config_only: bool = typer.Option(
        True,
        "--config-only/--load-meta",
        help="Inspect config only (fast) or instantiate on meta device to inspect exact nn.Linear names.",
    ),
    trust_remote_code: bool = typer.Option(False, help="Allow custom model code from HF Hub"),
) -> None:
    """Inspect model config, linear projection names (for LoRA target_modules), and estimated VRAM."""
    console.print(f"[bold cyan]Loading config:[/bold cyan] {model_id}")
    config = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    summary = extract_arch_summary(config)

    table = Table(title=f"Architecture Summary: {model_id}")
    table.add_column("Field", style="cyan")
    table.add_column("Value", style="white")
    for key, val in summary.items():
        if val is not None:
            table.add_row(key, str(val))
    console.print(table)

    if not config_only:
        console.print("\n[bold cyan]Instantiating model on 'meta' device (0 bytes RAM/VRAM)...[/bold cyan]")
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(config, trust_remote_code=trust_remote_code)

        total_params = sum(p.numel() for p in model.parameters())
        bf16_gb = total_params * 2 / (1024**3)
        int4_gb = total_params * 0.5 / (1024**3)
        console.print(
            f"[bold green]Total parameters:[/bold green] {total_params:,} "
            f"({total_params / 1e9:.2f}B) | Weights only: ~{bf16_gb:.2f} GB (bf16), ~{int4_gb:.2f} GB (4-bit)"
        )

        lin_table = Table(title="nn.Linear Leaf Modules (Candidate LoRA target_modules)")
        lin_table.add_column("Leaf Name", style="magenta")
        lin_table.add_column("Count", justify="right")
        lin_table.add_column("Params", justify="right")
        for leaf, (cnt, n_params) in summarize_linear_modules(model).items():
            lin_table.add_row(leaf, str(cnt), f"{n_params:,}")
        console.print(lin_table)


if __name__ == "__main__":
    app()
