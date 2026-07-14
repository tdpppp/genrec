"""Analyze catalog and target exposure to RQ-VAE semantic-ID collisions."""

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import pandas as pd

from genrec.data.amazon import (
    DATASET_CONFIGS,
    AmazonSeqDataset,
    parse_gzip_json,
)


def build_sid_groups(
    sem_ids_list: Sequence[Sequence[int]],
) -> Dict[Tuple[int, ...], List[int]]:
    groups = defaultdict(list)
    for item_id, sem_id in enumerate(sem_ids_list):
        groups[tuple(int(code) for code in sem_id)].append(item_id)
    return dict(groups)


def target_exposure(
    targets: Iterable[int],
    sem_ids_list: Sequence[Sequence[int]],
    sid_groups: Dict[Tuple[int, ...], List[int]],
) -> dict:
    target_list = [int(target) for target in targets]
    valid_targets = [target for target in target_list if 0 <= target < len(sem_ids_list)]
    invalid_count = len(target_list) - len(valid_targets)

    def is_colliding(item_id: int) -> bool:
        sid = tuple(int(code) for code in sem_ids_list[item_id])
        return len(sid_groups[sid]) > 1

    collision_samples = sum(is_colliding(target) for target in valid_targets)
    unique_targets = set(valid_targets)
    collision_unique_targets = sum(is_colliding(target) for target in unique_targets)

    return {
        "sample_count": len(target_list),
        "valid_sample_count": len(valid_targets),
        "invalid_target_count": invalid_count,
        "collision_sample_count": collision_samples,
        "collision_sample_rate": (collision_samples / len(valid_targets) if valid_targets else 0.0),
        "unique_target_item_count": len(unique_targets),
        "collision_unique_target_item_count": collision_unique_targets,
        "collision_unique_target_item_rate": (
            collision_unique_targets / len(unique_targets) if unique_targets else 0.0
        ),
    }


def inspect_item_alignment(root: str, split: str, encoder_model_name: str) -> dict:
    raw_reviews_path = os.path.join(root, "raw", split, DATASET_CONFIGS[split]["reviews"])
    raw_items = {}
    for review in parse_gzip_json(raw_reviews_path):
        asin = review.get("asin")
        if asin and asin not in raw_items:
            raw_items[asin] = len(raw_items)

    encoder_short_name = os.path.basename(encoder_model_name.rstrip("/\\"))
    parquet_path = os.path.join(
        root,
        "processed",
        split,
        f"item_emb_{encoder_short_name}.parquet",
    )
    frame = pd.read_parquet(parquet_path)
    item_ids = frame["ItemID"].astype(int).tolist() if "ItemID" in frame else []
    expected_item_ids = list(range(1, len(frame) + 1))
    contiguous_item_ids = bool(item_ids) and item_ids == expected_item_ids

    return {
        "raw_unique_item_count": len(raw_items),
        "embedding_row_count": len(frame),
        "parquet_path": parquet_path,
        "has_item_id_column": bool(item_ids),
        "item_id_column_is_contiguous": contiguous_item_ids,
        "raw_and_embedding_counts_match": len(raw_items) == len(frame),
        "safe_for_row_index_mapping": (contiguous_item_ids and len(raw_items) == len(frame)),
    }


def render_markdown(report: dict) -> str:
    catalog = report["catalog"]
    alignment = report["item_alignment"]
    lines = [
        "# TIGER Semantic ID Collision Analysis",
        "",
        f"- Split: `{report['split']}`",
        f"- RQ-VAE checkpoint: `{report['checkpoint']}`",
        f"- Total items: {catalog['total_item_count']}",
        f"- Unique semantic IDs: {catalog['unique_sid_count']}",
        f"- Collision rate `(N-U)/N`: {catalog['collision_rate']:.6f}",
        f"- Collision groups: {catalog['collision_group_count']}",
        f"- Affected items: {catalog['affected_item_count']}",
        f"- Maximum group size: {catalog['max_collision_group_size']}",
        f"- Item row mapping safe: {alignment['safe_for_row_index_mapping']}",
        "",
        "## Target exposure",
        "",
        "| Split | Samples | Collision samples | Exposure | Unique targets | Colliding unique targets |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split_name in ("train", "valid", "test"):
        values = report["target_exposure"][split_name]
        lines.append(
            f"| {split_name} | {values['sample_count']} | "
            f"{values['collision_sample_count']} | "
            f"{values['collision_sample_rate']:.6f} | "
            f"{values['unique_target_item_count']} | "
            f"{values['collision_unique_target_item_count']} |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="dataset/amazon")
    parser.add_argument("--split", default="beauty", choices=sorted(DATASET_CONFIGS))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--encoder-model", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-markdown")
    parser.add_argument("--rqvae-input-dim", type=int, default=768)
    parser.add_argument("--rqvae-embed-dim", type=int, default=32)
    parser.add_argument("--rqvae-hidden-dims", type=int, nargs="+", default=[512, 256, 128, 64])
    parser.add_argument("--rqvae-codebook-size", type=int, default=256)
    parser.add_argument("--rqvae-layers", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = AmazonSeqDataset(
        root=args.root,
        split=args.split,
        train_test_split="train",
        max_seq_len=50,
        add_disambiguation=False,
        pretrained_rqvae_path=args.checkpoint,
        encoder_model_name=args.encoder_model,
        rqvae_input_dim=args.rqvae_input_dim,
        rqvae_embed_dim=args.rqvae_embed_dim,
        rqvae_hidden_dims=args.rqvae_hidden_dims,
        rqvae_codebook_size=args.rqvae_codebook_size,
        rqvae_n_layers=args.rqvae_layers,
    )

    item_alignment = inspect_item_alignment(args.root, args.split, args.encoder_model)
    if not item_alignment["safe_for_row_index_mapping"]:
        raise RuntimeError(
            "Item embedding rows do not safely align with review item indices. "
            "Fix the catalog mapping before interpreting target collision exposure. "
            f"Details: {item_alignment}"
        )

    sem_ids_list = dataset.base_sem_ids_list
    sid_groups = build_sid_groups(sem_ids_list)
    collision_groups = {sid: items for sid, items in sid_groups.items() if len(items) > 1}
    group_size_histogram = Counter(len(items) for items in collision_groups.values())
    total_items = len(sem_ids_list)
    unique_sids = len(sid_groups)

    train_targets = [int(sample["target"]) for sample in dataset.samples]
    valid_targets = [sequence[-2] for sequence in dataset.sequences]
    test_targets = [sequence[-1] for sequence in dataset.sequences]

    report = {
        "split": args.split,
        "checkpoint": args.checkpoint,
        "catalog": {
            "total_item_count": total_items,
            "unique_sid_count": unique_sids,
            "duplicate_excess_item_count": total_items - unique_sids,
            "collision_rate": ((total_items - unique_sids) / total_items if total_items else 0.0),
            "collision_group_count": len(collision_groups),
            "affected_item_count": sum(len(items) for items in collision_groups.values()),
            "affected_item_rate": (
                sum(len(items) for items in collision_groups.values()) / total_items
                if total_items
                else 0.0
            ),
            "max_collision_group_size": max(
                (len(items) for items in collision_groups.values()), default=1
            ),
            "collision_group_size_histogram": {
                str(size): count for size, count in sorted(group_size_histogram.items())
            },
        },
        "item_alignment": item_alignment,
        "target_exposure": {
            "train": target_exposure(train_targets, sem_ids_list, sid_groups),
            "valid": target_exposure(valid_targets, sem_ids_list, sid_groups),
            "test": target_exposure(test_targets, sem_ids_list, sid_groups),
        },
        "largest_collision_groups": [
            {"semantic_id": list(sid), "item_ids": items, "size": len(items)}
            for sid, items in sorted(
                collision_groups.items(), key=lambda pair: len(pair[1]), reverse=True
            )[:20]
        ],
    }

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    output_markdown = (
        Path(args.output_markdown) if args.output_markdown else output_json.with_suffix(".md")
    )
    output_markdown.parent.mkdir(parents=True, exist_ok=True)
    output_markdown.write_text(render_markdown(report), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved JSON: {output_json}")
    print(f"Saved Markdown: {output_markdown}")


if __name__ == "__main__":
    main()
