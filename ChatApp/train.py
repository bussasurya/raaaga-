from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List
import shutil
import zipfile

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from alignment import align_phonemes
from ctc_utils import collapse_ctc_ids
from data_loader import CTCBatchCollator, SanskritPronunciationDataset, load_samples, train_val_split
from model import build_ctc_model, freeze_feature_encoder, load_feature_extractor
from phonemizer import get_default_vocab


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune wav2vec2/HuBERT for Sanskrit phoneme CTC")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--manifest_path", type=str, default=None)
    parser.add_argument("--transcript_dir", type=str, default=None)
    parser.add_argument("--transcript_variant", type=str, default="Devanagari", choices=["Devanagari"])
    parser.add_argument("--output_dir", type=str, default="outputs/sanskrit_ctc")
    parser.add_argument("--checkpoint", type=str, default="facebook/wav2vec2-xls-r-300m")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze_feature_encoder", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--speaker_balanced_sampling", action="store_true")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--max_val_samples", type=int, default=0)
    parser.add_argument("--best_model_backup_dir", type=str, default="")
    parser.add_argument("--zip_best_model", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def _sample_metrics(ref: List[str], hyp: List[str]) -> Dict[str, int]:
    alignment = align_phonemes(ref, hyp)
    edits = sum(1 for s in alignment if not s.operation == "correct")
    correct = sum(1 for s in alignment if s.operation == "correct")
    return {"edits": edits, "correct": correct, "ref_len": len(ref)}


def evaluate(model, loader, vocab, device) -> Dict[str, float]:
    model.eval()
    totals = {"edits": 0, "correct": 0, "ref_len": 0}
    losses = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="val", leave=False):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            losses.append(float(out.loss.item()))

            frame_ids = torch.argmax(out.logits, dim=-1).detach().cpu().numpy()
            labels = batch["labels"].detach().cpu().numpy()

            for pred_frames, label_ids in zip(frame_ids, labels):
                hyp_ids = collapse_ctc_ids(pred_frames.tolist(), vocab.pad_token_id)
                ref_ids = [int(x) for x in label_ids.tolist() if x >= 0]

                hyp = vocab.decode(hyp_ids)
                ref = vocab.decode(ref_ids)
                m = _sample_metrics(ref, hyp)
                for k in totals:
                    totals[k] += m[k]

    per = totals["edits"] / max(1, totals["ref_len"])
    acc = totals["correct"] / max(1, totals["ref_len"])
    return {
        "val_loss": float(np.mean(losses) if losses else 0.0),
        "per": float(per),
        "phoneme_accuracy": float(acc),
    }


def make_train_loader(args, dataset, collator):
    if not args.speaker_balanced_sampling:
        return DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=collator,
            num_workers=args.num_workers,
            pin_memory=True,
        )

    speaker_ids = [s.speaker_id for s in dataset.samples]
    counts = Counter(speaker_ids)
    weights = [1.0 / counts[s] for s in speaker_ids]
    sampler = WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)

    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=True,
    )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    vocab = get_default_vocab()
    vocab.save(output_dir / "vocab.json")

    samples = load_samples(
        args.data_dir,
        manifest_path=args.manifest_path,
        transcript_dir=args.transcript_dir,
        transcript_variant=args.transcript_variant,
    )
    if not samples:
        raise RuntimeError("No training samples found. Expected audio + transcript sidecars or transcript.txt folders.")

    train_samples, val_samples = train_val_split(samples, val_ratio=args.val_ratio, seed=args.seed)
    if args.max_train_samples > 0:
        train_samples = train_samples[: args.max_train_samples]
    if args.max_val_samples > 0:
        val_samples = val_samples[: args.max_val_samples]

    feature_extractor = load_feature_extractor(args.checkpoint)

    train_dataset = SanskritPronunciationDataset(train_samples, vocab=vocab)
    val_dataset = SanskritPronunciationDataset(val_samples, vocab=vocab)

    collator = CTCBatchCollator(feature_extractor=feature_extractor, pad_token_id=vocab.pad_token_id)
    train_loader = make_train_loader(args, train_dataset, collator)
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    model = build_ctc_model(
        checkpoint=args.checkpoint,
        vocab_size=len(vocab.id2token),
        pad_token_id=vocab.pad_token_id,
        gradient_checkpointing=args.gradient_checkpointing,
    )

    if args.freeze_feature_encoder:
        freeze_feature_encoder(model)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_per = 1e9
    history: List[Dict[str, float]] = []
    best_model_dir = output_dir / "best_model"

    def _zip_dir(src_dir: Path, zip_path: Path) -> None:
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in src_dir.rglob("*"):
                if p.is_file():
                    zf.write(p, arcname=str(p.relative_to(src_dir.parent)))

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []

        for batch in tqdm(train_loader, desc=f"train epoch {epoch}"):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_losses.append(float(loss.item()))

        val_metrics = evaluate(model, val_loader, vocab, device)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses) if train_losses else 0.0),
            **val_metrics,
        }
        history.append(row)
        print(json.dumps(row, indent=2))

        if val_metrics["per"] < best_per:
            best_per = val_metrics["per"]
            best_model_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_model_dir)
            feature_extractor.save_pretrained(best_model_dir)
            vocab.save(best_model_dir / "vocab.json")

            # Always keep a permanent zip artifact for the latest best model.
            latest_zip = output_dir / "best_model_latest.zip"
            _zip_dir(best_model_dir, latest_zip)

            # Keep epoch-stamped zips if explicitly requested.
            if args.zip_best_model:
                _zip_dir(best_model_dir, output_dir / f"best_model_epoch_{epoch}.zip")

            # Optional backup mirror (for Kaggle workflows, point this to /kaggle/working/<folder>)
            if args.best_model_backup_dir:
                backup_root = Path(args.best_model_backup_dir)
                backup_root.mkdir(parents=True, exist_ok=True)

                backup_dir = backup_root / "best_model"
                if backup_dir.exists():
                    shutil.rmtree(backup_dir)
                shutil.copytree(best_model_dir, backup_dir)

                shutil.copy2(latest_zip, backup_root / "best_model_latest.zip")
                if args.zip_best_model:
                    shutil.copy2(output_dir / f"best_model_epoch_{epoch}.zip", backup_root / f"best_model_epoch_{epoch}.zip")

    (output_dir / "metrics_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
