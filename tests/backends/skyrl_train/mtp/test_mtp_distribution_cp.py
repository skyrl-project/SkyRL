"""The distribution draft loss under context parallelism (CP), on CPU (gloo).

``build_teacher_logits`` must give each position the policy's output ``depth + 1`` tokens later, across the CP ranks'
zigzag chunks. ``MegatronModelWrapper.forward_backward_mini_batch`` must log the same metrics at CP = 2 as at CP = 1:
each CP rank scores only its own share of the draft loss, and the worker logs CP rank 0's metrics (its reduction over
the data-parallel group excludes the CP ranks). The model is a lookup table, so its logits do not depend on the layout.
"""

import contextlib
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytest.importorskip("megatron.core.transformer.multi_token_prediction", reason="requires the megatron extra")

# Runs in the CPU megatron job (`-m megatron`); without the marker that job deselects it.
pytestmark = pytest.mark.megatron

DEPTHS = 4
# (CP size, real segment lengths, padded lengths): the zigzag split needs multiples of 2 * CP.
SHIFT_CASES = (
    (2, (9, 5, 12, 2), (12, 8, 12, 4)),
    (4, (9, 5, 16, 2, 8), (16, 8, 16, 8, 8)),
    (8, (33, 16, 1), (48, 16, 16)),
)

VOCAB, SEQ, NUM_ACTIONS, HEADS = 32, 24, 12, 2
ROW_LENGTHS = (24, 17, 9)
MTP_LOSS_WEIGHT = 0.5


def _spawn(worker, cp: int, *args) -> dict:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with mp.Manager() as manager:
        ret = manager.dict()
        mp.spawn(_run_rank, args=(cp, port, worker, args, ret), nprocs=cp, join=True)
        ret = dict(ret)
    assert sorted(ret) == list(range(cp))
    return ret


def _run_rank(rank, cp, port, worker, args, ret):
    torch.set_num_threads(1)
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=cp)
    try:
        ret[rank] = worker(rank, cp, *args)
    finally:
        dist.destroy_process_group()


def _shift_worker(rank, cp, real, padded):
    from megatron.core.packed_seq_params import PackedSeqParams

    from skyrl.backends.skyrl_train.distributed.megatron.model_utils import (
        packed_cp_local_values,
    )
    from skyrl.backends.skyrl_train.mtp.draft_loss import distribution_valid_mask
    from skyrl.backends.skyrl_train.mtp.soft_ce import build_teacher_logits

    cu = torch.tensor([0, *torch.tensor(padded).cumsum(0).tolist()], dtype=torch.int32)
    params = PackedSeqParams(
        qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, cu_seqlens_q_padded=cu, cu_seqlens_kv_padded=cu
    )
    # Each row holds its own position in the full packed stream.
    positions = packed_cp_local_values(torch.arange(int(cu[-1])), cu, cp, rank)
    rows = positions[None, :, None].float()
    kept = []
    for depth in range(DEPTHS):
        teacher = build_teacher_logits(rows, depth, params, dist.group.WORLD)[0, :, 0]
        mask = distribution_valid_mask(torch.tensor(real), depth, cu, cp, rank).reshape(-1).bool()
        kept.append((teacher[mask].long().tolist(), positions[mask].tolist()))
    return kept


@pytest.mark.parametrize(("cp", "real", "padded"), SHIFT_CASES, ids=[f"cp{c[0]}" for c in SHIFT_CASES])
def test_teacher_is_the_policy_output_depth_plus_one_tokens_later(cp, real, padded):
    ret = _spawn(_shift_worker, cp, real, padded)
    for depth in range(DEPTHS):
        for rank in range(cp):
            teacher, positions = ret[rank][depth]
            assert teacher == [p + depth + 1 for p in positions], (rank, depth)
        # Together the ranks keep every position whose target, one token after its teacher, is real and in its segment.
        num_kept = sum(len(ret[rank][depth][1]) for rank in range(cp))
        assert num_kept == sum(max(0, n - depth - 2) for n in real), depth


class _TableModel(torch.nn.Module):
    """Policy and MTP-head logits looked up by token id."""

    def __init__(self):
        super().__init__()
        from megatron.core.transformer import TransformerConfig

        self.config = TransformerConfig(num_layers=1, hidden_size=8, num_attention_heads=1)
        self.config.mtp_num_layers = HEADS
        self.pre_process = True  # read by RankView.for_model
        gen = torch.Generator().manual_seed(0)
        self.policy = torch.nn.Parameter(3.0 * torch.randn(VOCAB, VOCAB, generator=gen))
        self.heads = torch.nn.Parameter(3.0 * torch.randn(HEADS, VOCAB, VOCAB, generator=gen))

    def forward(self, input_ids, position_ids, attention_mask, **kwargs):
        self.input_ids = input_ids
        return self.policy[input_ids]


class _TableCapture:
    def __init__(self, model):
        self.model = model

    def compute_student_hidden_states(self):
        return [head[self.model.input_ids] for head in self.model.heads]


def _metrics_worker(rank, cp, loss_type, topk, temperature):
    from megatron.core import parallel_state as mpu

    from skyrl.backends.skyrl_train.distributed.megatron.rank_microbatch import (
        HostMicrobatch,
        LossTensors,
    )
    from skyrl.backends.skyrl_train.training_batch import REAL_SAMPLE_MASK
    from skyrl.backends.skyrl_train.utils.loss_normalization import (
        MinibatchLossNormalization,
    )
    from skyrl.backends.skyrl_train.utils.ppo_utils import PolicyLossRegistry
    from skyrl.backends.skyrl_train.workers.megatron import (
        megatron_model_wrapper as wrapper_mod,
    )
    from skyrl.train.config import SkyRLTrainConfig
    from skyrl.train.utils.utils import _apply_mtp_config

    class Rows(dict):
        real_sample_mask = property(lambda self: self[REAL_SAMPLE_MASK])

    mpu.initialize_model_parallel(context_parallel_size=cp)
    cfg = SkyRLTrainConfig()
    cfg.trainer.strategy = "megatron"
    cfg.trainer.remove_microbatch_padding = True
    cfg.trainer.algorithm.policy_loss_type = "regular"
    cfg.trainer.algorithm.use_kl_loss = False
    cfg.trainer.policy.megatron_config.mtp_loss_topk = topk
    cfg.trainer.mtp.enabled = True
    cfg.trainer.mtp.loss_type = loss_type
    cfg.trainer.mtp.loss_weight = MTP_LOSS_WEIGHT
    _apply_mtp_config(cfg)

    # This process only: the table model has no MTP block to hook, and there is no GPU or pipeline schedule.
    wrapper_mod.maybe_capture_mtp_hidden = lambda model, *a, **k: contextlib.nullcontext(_TableCapture(model))
    wrapper_mod.project_mtp_hidden_to_logits = lambda hidden, model: hidden
    torch.cuda.current_device = lambda: "cpu"

    def schedule(*, forward_step_func, data_iterator, model, num_microbatches, **kwargs):
        batches = data_iterator[0] if isinstance(data_iterator, list) else data_iterator
        metrics = []
        for _ in range(num_microbatches):
            outputs, loss_func = forward_step_func(batches, model[0])
            metrics.append(loss_func(outputs)[-1])
        return metrics

    wrapper_mod.get_forward_backward_func = lambda: schedule

    gen = torch.Generator().manual_seed(1)
    rows = len(ROW_LENGTHS)
    attention_mask = torch.stack([(torch.arange(SEQ) >= SEQ - n).long() for n in ROW_LENGTHS])  # left padded
    loss_mask = attention_mask[:, -NUM_ACTIONS:].float()
    real = torch.ones(rows, dtype=torch.bool)
    normalization = MinibatchLossNormalization.from_batch(
        Rows(attention_mask=attention_mask, loss_mask=loss_mask, **{REAL_SAMPLE_MASK: real}),
        dp_group=mpu.get_data_parallel_group(with_context_parallel=False),
    )
    micro = HostMicrobatch(
        sequences=torch.randint(0, VOCAB, (rows, SEQ), generator=gen) * attention_mask,
        attention_mask=attention_mask,
        position_ids=(attention_mask.cumsum(1) - 1).clamp(min=0),
        num_actions=NUM_ACTIONS,
        loss=LossTensors(
            old_action_log_probs=-3.0 - torch.rand(rows, NUM_ACTIONS, generator=gen),
            advantages=0.1 * torch.randn(rows, NUM_ACTIONS, generator=gen),
            loss_mask=loss_mask,
            num_microbatches=1,
            real_sample_mask=real,
            loss_normalization=normalization,
        ),
    )
    wrapper = wrapper_mod.MegatronModelWrapper(
        cfg.trainer, [_TableModel()], policy_loss_fn=PolicyLossRegistry.get("regular")
    )
    (metrics,) = wrapper.forward_backward_mini_batch(
        [micro], seq_len=SEQ, micro_batch_size=rows, temperature=temperature
    )
    return {k: metrics[k] for k in ("final_loss", "policy_loss", "mtp_loss")}


@pytest.mark.parametrize(
    ("loss_type", "topk"),
    [("distribution", None), ("distribution", 4), ("hard_label", None)],
    ids=["distribution", "distribution-top4", "hard_label"],
)
def test_metrics_at_cp2_match_cp1(loss_type, topk):
    ref = _spawn(_metrics_worker, 1, loss_type, topk, 1.0)[0]
    # A zero term would hide a wrong share of it.
    assert abs(ref["policy_loss"]) > 1e-3 and ref["mtp_loss"] > 0.1, ref
    assert ref["final_loss"] == pytest.approx(ref["policy_loss"] + MTP_LOSS_WEIGHT * ref["mtp_loss"], abs=1e-5)
    for rank, metrics in _spawn(_metrics_worker, 2, loss_type, topk, 1.0).items():
        assert metrics == pytest.approx(ref, abs=1e-5), rank


def test_distribution_loss_does_not_depend_on_the_temperature():
    """The policy's logits are divided by the temperature in place; the teacher is the policy at temperature 1."""
    ref = _spawn(_metrics_worker, 1, "distribution", None, 1.0)[0]
    scaled = _spawn(_metrics_worker, 1, "distribution", None, 0.7)[0]
    assert scaled["mtp_loss"] == pytest.approx(ref["mtp_loss"], abs=1e-5)
    assert abs(scaled["policy_loss"] - ref["policy_loss"]) > 1e-3  # the temperature did reach the policy loss
