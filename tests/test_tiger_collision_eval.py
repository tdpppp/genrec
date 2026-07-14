import pytest
import torch

from genrec.data.amazon import AmazonSeqDataset
from genrec.data.schemas import SeqData
from genrec.trainers.tiger_trainer import (
    build_sid_to_items,
    build_train_popularity_tie_break,
    calculate_item_pos_indices,
    offset_semantic_id,
    t5_collate,
)


def test_collate_preserves_target_item_id_for_four_token_sid():
    batch = [
        SeqData(
            user_id=1,
            item_ids=[1, 2, 3, 0],
            target_ids=[4, 5, 6, 1],
            target_item_id=42,
        )
    ]

    result = t5_collate(batch, codebook_size=256, sem_id_dim=4, max_history_tokens=4)

    assert result["input_ids"].shape == (1, 4)
    assert result["labels"].shape == (1, 4)
    assert result["target_item_ids"].tolist() == [42]


def test_collision_metrics_separate_upper_unique_and_strict_hits():
    sem_ids = [[1, 2, 3], [1, 2, 3], [4, 5, 6]]
    sid_to_items = build_sid_to_items(sem_ids, codebook_size=256)
    collision_sid = offset_semantic_id(sem_ids[0], 256)
    unique_sid = offset_semantic_id(sem_ids[2], 256)
    preds = torch.tensor(
        [
            [collision_sid, unique_sid],
            [unique_sid, collision_sid],
        ],
        dtype=torch.long,
    )
    targets = torch.tensor([1, 2])
    train_samples = [{"target": 1}, {"target": 1}, {"target": 0}, {"target": 2}]
    tie_break = build_train_popularity_tie_break(sid_to_items, train_samples)

    indices = calculate_item_pos_indices(preds, targets, sid_to_items, tie_break_items=tie_break)

    assert indices["ItemUpper"].tolist() == [[True, False], [True, False]]
    assert indices["ItemUnique"].tolist() == [[False, False], [True, False]]
    assert indices["ItemStrict"].tolist() == [[True, False], [True, False]]


def test_disambiguation_suffix_is_injective_and_checks_token_capacity():
    dataset = AmazonSeqDataset.__new__(AmazonSeqDataset)
    dataset.rqvae_codebook_size = 256
    result = dataset._add_disambiguation_suffix([[1, 2, 3], [1, 2, 3], [4, 5, 6]])
    assert result == [[1, 2, 3, 0], [1, 2, 3, 1], [4, 5, 6, 0]]

    dataset.rqvae_codebook_size = 2
    with pytest.raises(ValueError, match="max collision group size is 3"):
        dataset._add_disambiguation_suffix([[1, 2, 3]] * 3)
