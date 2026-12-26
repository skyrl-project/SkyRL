"""Regression test for TensorBatch.repeat and repeat_interleave on 2D+ tensors."""

import torch

from skyrl.backends.skyrl_train.training_batch import TrainingInputBatch


def test_tensor_batch_repeat_and_repeat_interleave_preserve_2d_shapes():
    """repeat and repeat_interleave must act along batch dim 0 for multi-dimensional tensors."""
    batch = TrainingInputBatch(
        {
            "sequences": torch.tensor([[1, 2, 3], [4, 5, 6]]),
            "scores": torch.tensor([10.0, 20.0]),
        }
    )

    rep = batch.repeat(2)
    assert rep.batch_size == 4
    assert torch.equal(rep["sequences"], torch.tensor([[1, 2, 3], [4, 5, 6], [1, 2, 3], [4, 5, 6]]))
    assert torch.equal(rep["scores"], torch.tensor([10.0, 20.0, 10.0, 20.0]))

    ri = batch.repeat_interleave(2)
    assert ri.batch_size == 4
    assert torch.equal(ri["sequences"], torch.tensor([[1, 2, 3], [1, 2, 3], [4, 5, 6], [4, 5, 6]]))
    assert torch.equal(ri["scores"], torch.tensor([10.0, 10.0, 20.0, 20.0]))
