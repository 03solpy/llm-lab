"""YAML-driven SFT + LoRA / QLoRA training script using Transformers, PEFT, and TRL.

Usage:
    uv run llm-train configs/sft_gemma_qlora.yaml
    uv run llm-train configs/sft_base_lora.yaml --dry-run
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import typer
import yaml
from datasets import load_dataset
from dotenv import load_dotenv
from rich.console import Console
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

load_dotenv()

app = typer.Typer(help="Run YAML-configured SFT LoRA / QLoRA training with W&B and HF Hub backup.")
console = Console()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_dataset(cfg: dict[str, Any]):
    ds_cfg = cfg["dataset"]
    path_str = ds_cfg["path"]
    if Path(path_str).exists():
        dataset = load_dataset("json", data_files=path_str, split="train")
    else:
        dataset = load_dataset(path_str, split=ds_cfg.get("split", "train"))

    val_ratio = float(ds_cfg.get("val_ratio", 0.0))
    if val_ratio > 0.0 and len(dataset) >= 10:
        split = dataset.train_test_split(test_size=val_ratio, seed=int(cfg.get("seed", 42)))
        return split["train"], split["test"]
    return dataset, None


@app.command()
def train(
    config_path: Path = typer.Argument(..., exists=True, help="Path to YAML training config"),
    dry_run: bool = typer.Option(False, help="Validate config and dataset loading without GPU training"),
) -> None:
    """Train a LoRA/QLoRA adapter from a YAML config."""
    cfg = load_config(config_path)
    run_name = cfg["run_name"]
    model_id = cfg["model"]["id"]
    use_4bit = bool(cfg["model"].get("load_in_4bit", True))
    output_dir = Path(cfg.get("output_dir", f"outputs/{run_name}"))

    console.print(f"[bold cyan]Run:[/bold cyan] {run_name} | [bold cyan]Model:[/bold cyan] {model_id} | 4-bit={use_4bit}")
    train_ds, eval_ds = resolve_dataset(cfg)
    console.print(f"Dataset loaded: train={len(train_ds)}, eval={len(eval_ds) if eval_ds else 0}")

    if dry_run:
        console.print("[bold green]Dry run passed:[/bold green] config and dataset are valid.")
        return

    from peft import LoraConfig, prepare_model_for_kbit_training
    from trl import SFTConfig, SFTTrainer

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant_config = None
    if use_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=bool(cfg["model"].get("trust_remote_code", False)),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=quant_config,
        torch_dtype=compute_dtype,
        device_map="auto",
        attn_implementation=cfg["model"].get("attn_implementation", "sdpa"),
        trust_remote_code=bool(cfg["model"].get("trust_remote_code", False)),
    )
    model.config.use_cache = False
    if use_4bit:
        model = prepare_model_for_kbit_training(model)

    lora_cfg = cfg["lora"]
    peft_config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["alpha"]),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        target_modules=lora_cfg["target_modules"],
        bias=lora_cfg.get("bias", "none"),
        task_type="CAUSAL_LM",
    )

    tr = cfg["training"]
    use_wandb = bool(os.getenv("WANDB_API_KEY")) and cfg.get("wandb", {}).get("enabled", True)
    if use_wandb and cfg.get("wandb", {}).get("project"):
        os.environ["WANDB_PROJECT"] = cfg["wandb"]["project"]

    hub_cfg = cfg.get("hub", {})
    push_to_hub = bool(hub_cfg.get("push_to_hub", False)) and bool(os.getenv("HF_TOKEN"))

    sft_args = SFTConfig(
        output_dir=str(output_dir),
        run_name=run_name,
        num_train_epochs=float(tr.get("epochs", 3)),
        per_device_train_batch_size=int(tr.get("batch_size", 2)),
        gradient_accumulation_steps=int(tr.get("grad_accum", 8)),
        learning_rate=float(tr.get("learning_rate", 2e-4)),
        lr_scheduler_type=tr.get("lr_scheduler", "cosine"),
        warmup_ratio=float(tr.get("warmup_ratio", 0.05)),
        max_length=int(tr.get("max_seq_length", 2048)),
        bf16=(compute_dtype == torch.bfloat16),
        fp16=(compute_dtype == torch.float16),
        gradient_checkpointing=bool(tr.get("gradient_checkpointing", True)),
        logging_steps=int(tr.get("logging_steps", 5)),
        save_strategy=tr.get("save_strategy", "epoch"),
        eval_strategy="epoch" if eval_ds is not None else "no",
        optim=tr.get("optim", "paged_adamw_8bit" if use_4bit else "adamw_torch"),
        report_to="wandb" if use_wandb else "none",
        push_to_hub=push_to_hub,
        hub_model_id=hub_cfg.get("repo_id") if push_to_hub else None,
        hub_private_repo=bool(hub_cfg.get("private", True)),
        seed=int(cfg.get("seed", 42)),
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        peft_config=peft_config,
        args=sft_args,
    )

    trainer.model.print_trainable_parameters()
    trainer.train()

    final_dir = output_dir / "final_adapter"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    console.print(f"[bold green]Saved LoRA adapter to:[/bold green] {final_dir}")

    if push_to_hub:
        trainer.push_to_hub()
        console.print(f"[bold green]Pushed adapter to HF Hub:[/bold green] {hub_cfg.get('repo_id')}")


if __name__ == "__main__":
    app()
