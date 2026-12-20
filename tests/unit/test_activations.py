from __future__ import annotations

import pytest
import torch

from value_mechanism.activations import (
    layerwise_response_means,
    masked_token_mean,
    response_token_mask,
)


def test_response_token_mask_right_padding() -> None:
    attention = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]])
    mask = response_token_mask(attention, [2, 4])
    assert mask.tolist() == [
        [False, False, True, True, False],
        [False, False, False, False, True],
    ]


def test_response_token_mask_left_padding() -> None:
    attention = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]])
    mask = response_token_mask(attention, [1, 3], padding_side="left")
    assert mask.tolist() == [
        [False, False, True, True],
        [False, False, False, True],
    ]


def test_masked_layer_means_exclude_prompt_and_padding() -> None:
    embedding = torch.zeros(1, 5, 2)
    layer_one = torch.tensor([[[100.0, 100.0], [100.0, 100.0], [2.0, 4.0], [4.0, 8.0], [0.0, 0.0]]])
    layer_two = layer_one * 2
    means = layerwise_response_means(
        (embedding, layer_one, layer_two),
        torch.tensor([[1, 1, 1, 1, 0]]),
        [2],
    )
    assert means.shape == (1, 2, 2)
    assert torch.allclose(means[0, 0], torch.tensor([3.0, 6.0]))
    assert torch.allclose(means[0, 1], torch.tensor([6.0, 12.0]))


def test_empty_response_is_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        masked_token_mean(torch.zeros(1, 2, 3), torch.zeros(1, 2, dtype=torch.bool))
