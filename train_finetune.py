from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from PIL import Image
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModel,
    TrainingArguments,
    Trainer,
)

DEFAULT_PROMPT = "Hãy trích xuất toàn bộ nội dung chữ trong ảnh và trả về dạng plain text."


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, help="Path to output_dataset.json")
    p.add_argument("--output_dir", required=True, help="Folder to save fine-tuned model")
    p.add_argument("--base_model", default="deepseek-ai/DeepSeek-OCR", help="HF model name or local dir")

    p.add_argument("--prompt", default=DEFAULT_PROMPT, help="Prompt for OCR training")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--max_length", type=int, default=512)

    p.add_argument("--fp16", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--use_cpu", action="store_true")

    return p.parse_args()


def load_json_list(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Dataset JSON phải là list[]")
    return data


def pick_target_text(e: Dict[str, Any]) -> str:
    ct = (e.get("correct_text") or "").strip()
    if ct:
        return ct
    return (e.get("predicted_text") or "").strip()


class JsonOCRDataset(torch.utils.data.Dataset):
    def __init__(self, items: List[Dict[str, Any]], prompt: str):
        self.items = items
        self.prompt = prompt

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        e = self.items[idx]
        img_path = str(e["image_path"])
        target = pick_target_text(e)
        return {
            "image_path": img_path,
            "prompt": self.prompt,
            "target": target,
        }


@dataclass
class OCRDataCollator:
    processor: Any
    tokenizer: Any
    max_length: int

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        images = []
        full_texts = []
        prompt_texts = []

        for f in features:
            img = Image.open(f["image_path"]).convert("RGB")
            images.append(img)

            prompt = f["prompt"]
            target = f["target"]

            # full sequence = prompt + "\n" + target
            full = prompt.rstrip() + "\n" + target.strip()

            full_texts.append(full)
            prompt_texts.append(prompt)

        # encode full input (image + text)
        enc = self.processor(
            images=images,
            text=full_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )

        input_ids = enc.get("input_ids", None)
        if input_ids is None:
            raise RuntimeError("Processor không trả về input_ids. Hãy kiểm tra processor của model.")

        # compute prompt lengths (token length) để mask loss
        # NOTE: dùng tokenizer trực tiếp để lấy prompt_len chính xác
        prompt_lens = []
        for p in prompt_texts:
            p_ids = self.tokenizer(
                p,
                add_special_tokens=True,
                truncation=True,
                max_length=self.max_length,
            )["input_ids"]
            prompt_lens.append(len(p_ids))

        labels = input_ids.clone()

        # mask padding
        pad_id = self.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100

        # mask prompt tokens
        for i, plen in enumerate(prompt_lens):
            plen = min(plen, labels.shape[1])
            labels[i, :plen] = -100

        enc["labels"] = labels
        return enc


def try_load_model(base_model: str):
    """
    DeepSeek-OCR có thể không expose đúng AutoModelForCausalLM,
    nên thử CausalLM trước, fail thì fallback AutoModel.
    """
    try:
        m = AutoModelForCausalLM.from_pretrained(base_model, trust_remote_code=True)
        return m
    except Exception:
        return AutoModel.from_pretrained(base_model, trust_remote_code=True)


def main():
    args = parse_args()
    dataset_path = Path(args.dataset).resolve()
    out_dir = Path(args.output_dir).resolve()
    base_model = args.base_model

    if not dataset_path.exists():
        raise SystemExit(f"Dataset not found: {dataset_path}")

    items = load_json_list(dataset_path)
    if not items:
        raise SystemExit("Dataset rỗng.")

    # lọc những item có target (để train có ý nghĩa)
    filtered = []
    for e in items:
        if "image_path" not in e:
            continue
        t = pick_target_text(e)
        if t.strip():
            filtered.append(e)

    if not filtered:
        raise SystemExit("Không có entry nào có correct_text/predicted_text để train.")

    print(f"[INFO] Training samples: {len(filtered)}")

    # load processor + tokenizer
    processor = AutoProcessor.from_pretrained(base_model, trust_remote_code=True)

    # tokenizer: ưu tiên processor.tokenizer nếu có
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)

    # đảm bảo pad token
    if tokenizer.pad_token is None:
        # fallback: dùng eos làm pad
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token

    model = try_load_model(base_model)

    # device
    if args.use_cpu:
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # dataset + collator
    train_ds = JsonOCRDataset(filtered, prompt=args.prompt)

    collator = OCRDataCollator(
        processor=processor,
        tokenizer=tokenizer,
        max_length=args.max_length,
    )

    # dtype flags
    fp16 = bool(args.fp16)
    bf16 = bool(args.bf16)

    out_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        logging_steps=10,
        save_steps=200,
        save_total_limit=2,
        report_to=[],
        remove_unused_columns=False,  # IMPORTANT cho vision inputs
        fp16=fp16,
        bf16=bf16,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=collator,
    )

    trainer.train()

    # save model + processor
    print(f"[INFO] Saving model to: {out_dir}")
    try:
        trainer.save_model(str(out_dir))
    except Exception:
        model.save_pretrained(str(out_dir))

    try:
        processor.save_pretrained(str(out_dir))
    except Exception:
        # nếu processor không có save_pretrained thì lưu tokenizer
        tokenizer.save_pretrained(str(out_dir))

    print("[OK] Training finished.")


if __name__ == "__main__":
    # để tránh tokenizers warning trên Windows
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
