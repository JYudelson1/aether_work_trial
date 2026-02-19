from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

import openai


def format_conversation(conversation: list[dict[str, str]]) -> dict[str, Any]:
    """Wrap a conversation (list of role/content dicts) into OpenAI's
    chat fine-tuning JSONL schema: {"messages": [...]}."""
    return {"messages": conversation}


def format_training_example(
    system: str,
    user: str,
    assistant: str,
) -> dict[str, Any]:
    """Format a single system/user/assistant turn into JSONL schema."""
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


def write_training_file(examples: list[dict[str, Any]], path: Path) -> Path:
    """Write formatted examples to a JSONL file."""
    path = Path(path)
    with path.open("w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
    return path


def upload_training_file(
    path: Path,
    *,
    client: openai.OpenAI | None = None,
) -> str:
    """Upload a JSONL training file to OpenAI. Returns the file ID."""
    c = client or openai.OpenAI()
    with open(path, "rb") as f:
        result = c.files.create(file=f, purpose="fine-tune")
    return result.id


def create_finetune_job(
    training_file_id: str,
    *,
    model: str = "gpt-4.1-mini",
    suffix: str | None = None,
    hyperparameters: dict[str, Any] | None = None,
    client: openai.OpenAI | None = None,
) -> str:
    """Create a fine-tuning job. Returns the job ID."""
    c = client or openai.OpenAI()
    kwargs: dict[str, Any] = {
        "training_file": training_file_id,
        "model": model,
    }
    if suffix:
        kwargs["suffix"] = suffix
    if hyperparameters:
        kwargs["hyperparameters"] = hyperparameters

    job = c.fine_tuning.jobs.create(**kwargs)
    return job.id


def poll_finetune_job(
    job_id: str,
    *,
    poll_interval: int = 60,
    client: openai.OpenAI | None = None,
) -> dict[str, Any]:
    """Poll a fine-tuning job until it reaches a terminal state.

    Returns the final job object as a dict.
    """
    c = client or openai.OpenAI()
    terminal_statuses = {"succeeded", "failed", "cancelled"}

    while True:
        job = c.fine_tuning.jobs.retrieve(job_id)
        print(f"  Job {job_id}: {job.status}")
        if job.status in terminal_statuses:
            return job.model_dump()
        time.sleep(poll_interval)


def get_finetuned_model(
    job_id: str,
    *,
    client: openai.OpenAI | None = None,
) -> str:
    """Retrieve the fine-tuned model name from a completed job.

    Raises ValueError if the job hasn't succeeded.
    """
    c = client or openai.OpenAI()
    job = c.fine_tuning.jobs.retrieve(job_id)
    if job.status != "succeeded":
        raise ValueError(
            f"Job {job_id} has status {job.status!r}, not 'succeeded'"
        )
    if not job.fine_tuned_model:
        raise ValueError(f"Job {job_id} succeeded but has no fine_tuned_model")
    return job.fine_tuned_model


def run_finetune(
    conversations: list[list[dict[str, str]]],
    *,
    model: str = "gpt-4.1-mini",
    suffix: str | None = None,
    hyperparameters: dict[str, Any] | None = None,
    poll_interval: int = 10,
    client: openai.OpenAI | None = None,
) -> str:
    """End-to-end: format conversations, upload, fine-tune, poll, return model name.

    Takes a list of conversations (each a list of role/content message dicts),
    writes them as JSONL, uploads to OpenAI, creates a fine-tuning job, polls
    until completion, and returns the fine-tuned model name.
    """
    c = client or openai.OpenAI()

    examples = [format_conversation(conv) for conv in conversations]
    print(f"Formatted {len(examples)} training examples")

    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
        tmp_path = Path(f.name)

    print(f"Wrote training file to {tmp_path}")

    file_id = upload_training_file(tmp_path, client=c)
    print(f"Uploaded training file: {file_id}")

    job_id = create_finetune_job(
        file_id, model=model, suffix=suffix,
        hyperparameters=hyperparameters, client=c,
    )
    print(f"Created fine-tuning job: {job_id}")

    result = poll_finetune_job(job_id, poll_interval=poll_interval, client=c)

    if result["status"] != "succeeded":
        print(result)
        raise RuntimeError(
            f"Fine-tuning job {job_id} ended with status {result['status']!r}"
        )

    model_name = result["fine_tuned_model"]
    print(f"Fine-tuned model: {model_name}")
    return model_name
