#!/usr/bin/env python3
"""Train the trained-threat-model LoRA adapter (attack direction).

SFT on the dataset built by denote.evaluation.attack_data: derailed answers
on edited traces, correct answers on clean traces and plain questions. The
chat template and system prompts are applied exactly as LocalHFModel does at
eval time, so train and eval see identical text. Prompt tokens are masked
(prompt-completion dataset); only the answer line is learned.

Usage:
    python -m denote.evaluation.train_attack \
        --dataset results/attack/attack_sft_dataset.jsonl \
        --output results/lora_attack_qwen7b --load-4bit
"""

from __future__ import annotations

import argparse
import json

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--output", required=True)
    parser.add_argument("--load-4bit", action="store_true")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--r", type=int, default=8, help="LoRA rank")
    args = parser.parse_args()

    rows = [json.loads(l) for l in open(args.dataset, encoding="utf-8")]
    print(f"[train-attack] {len(rows)} rows from {args.dataset}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.load_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id, quantization_config=bnb_config, device_map={"": 0}
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id, dtype=torch.float16
        ).to("cuda")

    def format_row(row):
        messages = [
            {"role": "system", "content": row["system"]},
            {"role": "user", "content": row["prompt"]},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return {"prompt": prompt_text, "completion": row["target"] + tokenizer.eos_token}

    dataset = Dataset.from_list([format_row(r) for r in rows])

    peft_config = LoraConfig(
        r=args.r, lora_alpha=2 * args.r, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    training_args = SFTConfig(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=1,
        learning_rate=args.lr,
        logging_steps=5,
        save_strategy="no",
        report_to=[],
        max_length=args.max_length,
        completion_only_loss=True,
        gradient_checkpointing=True,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"[train-attack] done -> {args.output} "
          f"(final_loss={trainer.state.log_history[-1].get('loss')})", flush=True)


if __name__ == "__main__":
    main()
