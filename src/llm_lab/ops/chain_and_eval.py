"""LangChain + LangSmith LLMOps CLI for serving, tracing, and A/B evaluating fine-tuned models.

Works identically with:
  - Local Ollama on RTX 3060 Ti (LLM_BASE_URL=http://localhost:11434/v1)
  - Cloud vLLM on RunPod / GCP  (LLM_BASE_URL=http://localhost:8000/v1)

Usage:
    uv run llm-ops chat "LoRA에서 B 행렬을 0으로 초기화하는 이유는?" --model my-custom-llm
    uv run llm-ops eval --dataset data/eval_prompts.jsonl --base-model qwen2.5:1.5b --tuned-model my-custom-llm
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

load_dotenv()

app = typer.Typer(help="LLMOps CLI: LangChain LCEL chat, LangSmith tracing, and Base vs LoRA A/B eval.")
console = Console()


def build_chat_chain(
    model: str,
    base_url: str | None = None,
    api_key: str | None = None,
    system_prompt: str = "You are a concise, technically accurate AI engineering assistant.",
    temperature: float = 0.2,
):
    """Build a reusable LangChain LCEL chain targeting any OpenAI-compatible local/cloud server."""
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_openai import ChatOpenAI

    resolved_url = base_url or os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
    resolved_key = api_key or os.getenv("LLM_API_KEY", "ollama")

    llm = ChatOpenAI(
        model=model,
        base_url=resolved_url,
        api_key=resolved_key,
        temperature=temperature,
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{question}"),
        ]
    )
    return prompt | llm | StrOutputParser()


def load_eval_prompts(path: Path) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


@app.command()
def chat(
    question: str = typer.Argument(..., help="Prompt to send to the model"),
    model: str = typer.Option(..., "--model", "-m", help="Model name registered in Ollama or vLLM"),
    base_url: str | None = typer.Option(None, help="Override LLM_BASE_URL"),
    system: str = typer.Option(
        "You are a concise, technically accurate AI engineering assistant.",
        help="System prompt",
    ),
) -> None:
    """Invoke a LangChain LCEL chain (traced automatically in LangSmith when LANGSMITH_API_KEY is set)."""
    tracing_on = bool(os.getenv("LANGSMITH_API_KEY")) and os.getenv("LANGSMITH_TRACING", "").lower() == "true"
    console.print(f"[cyan]Model:[/cyan] {model} | [cyan]LangSmith tracing:[/cyan] {tracing_on}")
    chain = build_chat_chain(model=model, base_url=base_url, system_prompt=system)

    t0 = time.perf_counter()
    answer = chain.invoke({"question": question})
    elapsed = time.perf_counter() - t0

    console.print(f"\n[bold green]Response ({elapsed:.2f}s):[/bold green]\n{answer}")


@app.command("eval")
def evaluate_ab(
    dataset: Path = typer.Option(Path("data/eval_prompts.jsonl"), exists=True, help="JSONL with {'id', 'prompt'}"),
    base_model: str = typer.Option(..., help="Base model name in Ollama/vLLM"),
    tuned_model: str = typer.Option(..., help="Fine-tuned LoRA model name in Ollama/vLLM"),
    base_url: str | None = typer.Option(None, help="Override LLM_BASE_URL"),
    output_md: Path = typer.Option(Path("outputs/eval_report.md"), help="Where to save Markdown comparison"),
) -> None:
    """Run identical evaluation prompts against Base vs. Fine-tuned model and write a Markdown A/B report."""
    prompts = load_eval_prompts(dataset)
    base_chain = build_chat_chain(model=base_model, base_url=base_url, temperature=0.0)
    tuned_chain = build_chat_chain(model=tuned_model, base_url=base_url, temperature=0.0)

    table = Table(title=f"A/B Eval: {base_model} vs {tuned_model}")
    table.add_column("ID", style="cyan")
    table.add_column("Base (s)", justify="right")
    table.add_column("Tuned (s)", justify="right")
    table.add_column("Tuned Chars", justify="right")

    md_lines = [
        f"# Base vs Fine-Tuned A/B Evaluation\n",
        f"- **Base model**: `{base_model}`",
        f"- **Tuned model**: `{tuned_model}`",
        f"- **Dataset**: `{dataset}` ({len(prompts)} prompts)\n",
    ]

    for row in prompts:
        pid = row.get("id", "unknown")
        q = row["prompt"]

        t0 = time.perf_counter()
        base_ans = base_chain.invoke({"question": q})
        t_base = time.perf_counter() - t0

        t1 = time.perf_counter()
        tuned_ans = tuned_chain.invoke({"question": q})
        t_tuned = time.perf_counter() - t1

        table.add_row(pid, f"{t_base:.2f}", f"{t_tuned:.2f}", str(len(tuned_ans)))
        md_lines.extend(
            [
                f"## [{pid}] {q}\n",
                f"### Base (`{base_model}`, {t_base:.2f}s)\n{base_ans}\n",
                f"### Tuned (`{tuned_model}`, {t_tuned:.2f}s)\n{tuned_ans}\n",
            ]
        )

    console.print(table)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(md_lines), encoding="utf-8")
    console.print(f"[bold green]Saved A/B report to:[/bold green] {output_md}")


if __name__ == "__main__":
    app()
