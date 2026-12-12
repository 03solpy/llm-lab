"""Merge a trained LoRA adapter into its base model and optionally push to Hugging Face Hub.

Usage:
    uv run llm-merge \
      --base-model google/gemma-3-4b-it \
      --adapter outputs/gemma3-4b-qlora-demo/final_adapter \
      --output outputs/gemma3-4b-merged
"""

from __future__ import annotations

from pathlib import Path

import torch
import typer
from dotenv import load_dotenv
from rich.console import Console
from transformers import AutoModelForCausalLM, AutoTokenizer

load_dotenv()

app = typer.Typer(help="Merge LoRA adapter weights into a base model for vLLM or GGUF export.")
console = Console()


@app.command()
def merge(
    base_model: str = typer.Option(..., help="Base Hugging Face model ID or local path"),
    adapter: str = typer.Option(..., help="Trained LoRA adapter directory or HF repo ID"),
    output: Path = typer.Option(..., help="Directory to save merged model"),
    dtype: str = typer.Option("bfloat16", help="Target dtype: bfloat16 or float16"),
    push_to_hub: str | None = typer.Option(None, help="Optional HF repo ID to upload merged model"),
    private: bool = typer.Option(True, help="Keep uploaded HF repo private"),
) -> None:
    """Load base model in bf16/fp16, merge LoRA adapter, and save standalone weights."""
    from peft import PeftModel

    torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
    console.print(f"[bold cyan]Loading base model:[/bold cyan] {base_model} ({dtype})")
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch_dtype,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(adapter)

    console.print(f"[bold cyan]Attaching and merging adapter:[/bold cyan] {adapter}")
    model = PeftModel.from_pretrained(base, adapter)
    merged = model.merge_and_unload()

    output.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    console.print(f"[bold green]Merged model saved to:[/bold green] {output}")

    if push_to_hub:
        console.print(f"[bold cyan]Pushing merged model to HF Hub:[/bold cyan] {push_to_hub} (private={private})")
        merged.push_to_hub(push_to_hub, private=private)
        tokenizer.push_to_hub(push_to_hub, private=private)
        console.print("[bold green]Upload complete.[/bold green]")


if __name__ == "__main__":
    app()
