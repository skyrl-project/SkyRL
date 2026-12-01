"""Comprehensive unit and GPU tests for generic RL LoRA & runtime infrastructure.

Covers:
1. Unified HTTP + WeightTransferEngine multi-DP LoRA sync client + HTTP safetensors
   fallback + /weight_checker compute_lora_checksums verification.
2. Zero-replication 3D shared-outer MoE LoRA wire packing & shape validation.
3. Pinned-host bounce + fdatasync + POSIX_FADV_DONTNEED NVMe frozen-base offload
   (preserving LoRA params & FP32 Adam optimizer states; exact GPU restore).
4. Adapter-only sharded state dict filtering, per-rank 4-stream RNG save/restore,
   and < 2 GiB/node adapter checkpoint validation.
5. Token-level TIS (tis_imp_ratio_cap=2.0), online pre-optimizer-step mismatch/health
   monitor (logprob_mae > 0.04, clip-outlier > 0.05, 2-window +30% tail-KL trend stop),
   and atomic STOP file clean exit.
6. Safe <=1 MiB write / <=4 MiB read fdatasync + DONTNEED + EFAULT retry staggered
   mirror helper and persistent JSONL memory telemetry.
"""

from __future__ import annotations

import errno
import http.server
import json
import os
import random
import socketserver
import threading
from pathlib import Path
from typing import Any, List

import numpy as np
import pytest
import torch
import torch.nn as nn
from safetensors.torch import load as safetensors_load

from skyrl.backends.skyrl_train.distributed.megatron.adapter_checkpoint import (
    collect_per_rank_rng_state,
    filter_adapter_only_sharded_state_dict,
    load_per_rank_rng_state,
    restore_per_rank_rng_state,
    save_per_rank_rng_state,
    validate_adapter_checkpoint,
)
from skyrl.backends.skyrl_train.distributed.megatron.frozen_param_offload import (
    FrozenParamNVMeOffloader,
)
from skyrl.backends.skyrl_train.distributed.megatron.lora_export import (
    pack_shared_outer_moe_lora_3d,
    verify_shared_outer_3d_wire_shapes,
)
from skyrl.backends.skyrl_train.utils.off_policy_correction_utils import (
    apply_off_policy_correction,
)
from skyrl.backends.skyrl_train.weight_sync.control_plane import SkyrlWeightSyncClient
from skyrl.backends.skyrl_train.weight_sync.http_lora_transfer import (
    HttpLoRASyncConfig,
    HttpLoRAWeightTransferClient,
    LoRASyncIntegrityError,
    build_default_peft_config,
)
from skyrl.backends.skyrl_train.workers.worker_utils import reduce_metrics
from skyrl.train.config.config import OffPolicyCorrectionConfig
from skyrl.train.utils.health_monitor import (
    MismatchHealthMonitorConfig,
    OnlineMismatchHealthMonitor,
    compute_online_mismatch_metrics,
    reconstruct_token_weighted_health_metrics,
    write_atomic_stop_file,
)
from skyrl.train.utils.memory_telemetry import (
    MemoryTelemetryLogger,
    check_dynamic_save_headroom,
)
from skyrl.train.utils.storage_mirror import (
    ChunkedMirrorConfig,
    StaggeredDirectoryMirror,
    copy_file_chunked_safe,
)


class _MockDPWorkerServer:
    """In-process HTTP server emulating one vLLM DP worker control-plane endpoint."""

    def __init__(self, dp_rank: int) -> None:
        self.dp_rank = dp_rank
        self.calls: List[tuple[str, Any]] = []
        self.checksum_revision = 0
        self.adapter_enabled = "1"
        self.received_safetensors_keys: List[str] = []
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b""
                body = json.loads(raw.decode("utf-8")) if raw else None
                parent.calls.append((self.path, body))

                if self.path == "/update_weights" and isinstance(body, dict):
                    info = body.get("update_info", {})
                    if isinstance(info, dict) and "safetensors_b64" in info:
                        import base64

                        decoded = safetensors_load(base64.b64decode(info["safetensors_b64"]))
                        parent.received_safetensors_keys = sorted(decoded.keys())
                if self.path == "/finish_weight_update":
                    parent.checksum_revision += 1

                if self.path == "/weight_checker":
                    lid = body.get("lora_int_id", 1) if isinstance(body, dict) else 1
                    prefix = f"dp{parent.dp_rank}:pp0:pcp0:tp0:lora_id{lid}:slot0:"
                    resp = {
                        "checksums": {
                            f"{prefix}layer1.experts.adapter_enabled": parent.adapter_enabled,
                            f"{prefix}layer1.experts.w1_lora_a[0]": f"sha_w1a_r{parent.checksum_revision}",
                            f"{prefix}layer1.experts.w2_lora_b[0]": f"sha_w2b_r{parent.checksum_revision}",
                        }
                    }
                else:
                    resp = {"message": "ok"}

                encoded = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        self._httpd = socketserver.TCPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def test_http_lora_weight_transfer_engine_and_http_safetensors_fallback():
    servers = [_MockDPWorkerServer(dp_rank=0), _MockDPWorkerServer(dp_rank=1)]
    client = SkyrlWeightSyncClient([s.url for s in servers], data_parallel_size=2)
    try:
        cfg = HttpLoRASyncConfig(
            lora_name="rl_policy_lora",
            lora_int_id=1,
            rank=32,
            alpha=64.0,
            is_3d_lora_weight=True,
            enable_moe_shared_loras=True,
        )
        sync_client = HttpLoRAWeightTransferClient(client, cfg)
        sync_client.init_weight_transfer_engine({"master_address": "127.0.0.1", "world_size": 3})

        peft_cfg = build_default_peft_config(
            rank=32,
            alpha=64.0,
            target_modules=["qkv", "o_proj", "experts"],
            enable_moe_shared_loras=True,
        )

        class _FakeEngine:
            def send_weights(self) -> None:
                client.start_weight_update()
                client.update_weights(
                    {"names": ["m.w1.lora_A.weight"], "dtypes": ["bfloat16"], "shapes": [[1, 32, 64]]}
                )
                client.finish_weight_update()

        res1 = sync_client.sync_via_weight_transfer_engine(_FakeEngine(), peft_config=peft_cfg)
        assert res1.num_servers == 2
        assert res1.lora_int_id == 1
        assert res1.transport == "weight_transfer_engine"
        for srv in servers:
            endpoints = [p for p, _ in srv.calls]
            assert endpoints == [
                "/init_weight_transfer_engine",
                "/start_weight_update",
                "/update_weights",
                "/finish_weight_update",
                "/weight_checker",
            ]
            start_body = srv.calls[1][1]
            assert start_body["lora_adapter"]["lora_int_id"] == 1
            assert start_body["lora_adapter"]["is_3d_lora_weight"] is True
            assert start_body["lora_adapter"]["peft_config"]["r"] == 32
            assert start_body["lora_adapter"]["peft_config"]["lora_alpha"] == 64
            assert start_body["lora_adapter"]["peft_config"]["enable_moe_shared_loras"] is True

        # Pure-HTTP safetensors fallback + verify checksum advancement.
        tensors = {
            "base_model.model.layers.1.experts.w1.lora_A.weight": torch.randn(1, 32, 64, dtype=torch.bfloat16),
            "base_model.model.layers.1.experts.w1.lora_B.weight": torch.randn(4, 32, 32, dtype=torch.bfloat16),
        }
        res2 = sync_client.sync_via_http_safetensors(
            tensors,
            peft_config=peft_cfg,
            expect_changed_from=res1.checksums_by_server,
        )
        assert res2.transport == "http_safetensors"
        for srv in servers:
            assert srv.received_safetensors_keys == sorted(tensors.keys())

        # Integrity error if any server reports disabled adapter slot.
        servers[1].adapter_enabled = "0"
        with pytest.raises(LoRASyncIntegrityError, match="adapter slot disabled"):
            sync_client.verify_lora_checksums(lora_int_id=1)
    finally:
        client.close()
        for srv in servers:
            srv.close()


def test_zero_replication_3d_shared_outer_moe_lora_packing():
    e, r, k, n = 16, 32, 128, 64
    raw = {
        "base_model.model.model.layers.1.feed_forward.experts.up_proj.lora_A.weight": torch.randn(
            1, r, k, dtype=torch.bfloat16
        ),
        "base_model.model.model.layers.1.feed_forward.experts.up_proj.lora_B.weight": torch.randn(
            e, n, r, dtype=torch.bfloat16
        ),
        "base_model.model.model.layers.1.feed_forward.experts.down_proj.lora_A.weight": torch.randn(
            e, r, n, dtype=torch.bfloat16
        ),
        "base_model.model.model.layers.1.feed_forward.experts.down_proj.lora_B.weight": torch.randn(
            1, k, r, dtype=torch.bfloat16
        ),
        "base_model.model.model.layers.1.attention.wo.lora_A.weight": torch.randn(r, k, dtype=torch.bfloat16),
        "base_model.model.model.layers.1.attention.wo.lora_B.weight": torch.randn(k, r, dtype=torch.bfloat16),
    }
    packed, stats = pack_shared_outer_moe_lora_3d(raw, is_non_gated_moe=True, num_moe_experts=e)
    assert packed["base_model.model.model.layers.1.feed_forward.experts.w1.lora_A.weight"].shape == (1, r, k)
    assert packed["base_model.model.model.layers.1.feed_forward.experts.w1.lora_B.weight"].shape == (e, n, r)
    assert packed["base_model.model.model.layers.1.feed_forward.experts.w2.lora_A.weight"].shape == (e, r, n)
    assert packed["base_model.model.model.layers.1.feed_forward.experts.w2.lora_B.weight"].shape == (1, k, r)
    assert stats["shared_outer_tensors"] == 2
    assert stats["per_expert_3d_tensors"] == 2
    assert stats["saved_replication_bytes"] == 2 * (e - 1) * r * k * 2
    assert verify_shared_outer_3d_wire_shapes(packed, num_experts=e, rank=r, is_non_gated_moe=True) == 4


def test_frozen_param_nvme_offload_and_exact_reload(tmp_path: Path):
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    class _ToyLoRAModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_w = nn.Parameter(torch.randn(512, 256, dtype=torch.bfloat16, device=device), requires_grad=False)
            self.base_fp32 = nn.Parameter(torch.randn(256, dtype=torch.float32, device=device), requires_grad=False)
            self.adapter_lora_a = nn.Parameter(
                torch.randn(16, 256, dtype=torch.bfloat16, device=device), requires_grad=True
            )
            self.adapter_lora_b = nn.Parameter(
                torch.zeros(512, 16, dtype=torch.bfloat16, device=device), requires_grad=True
            )

    model = _ToyLoRAModel()
    opt = torch.optim.Adam([model.adapter_lora_a, model.adapter_lora_b], lr=1e-3)
    # Initialize FP32 Adam state
    loss = (model.adapter_lora_b @ model.adapter_lora_a).float().pow(2).mean()
    loss.backward()
    opt.step()

    orig_base_w = model.base_w.detach().clone()
    orig_base_fp32 = model.base_fp32.detach().clone()
    orig_lora_a = model.adapter_lora_a.detach().clone()
    orig_exp_avg = opt.state[model.adapter_lora_a]["exp_avg"].detach().clone()

    offloader = FrozenParamNVMeOffloader(
        str(tmp_path / "frozen_offload"),
        bounce_buffer_bytes=64 * 1024,  # force multi-chunk streaming
        allow_memory_fs=True,
        compute_sha256=True,
    )
    try:
        s1 = offloader.offload_models([model], cuda_only=(device.type == "cuda"))
        assert s1.num_params_offloaded == 2
        assert s1.num_params_written_to_nvme == 2
        assert model.base_w.data.untyped_storage().size() == 0
        assert model.base_fp32.data.untyped_storage().size() == 0
        # LoRA params & Adam optimizer states stay completely intact.
        assert torch.equal(model.adapter_lora_a.data, orig_lora_a)
        assert torch.equal(opt.state[model.adapter_lora_a]["exp_avg"], orig_exp_avg)

        r1 = offloader.reload_models([model], device=device, verify_sha256=True)
        assert r1.num_params_reloaded == 2
        assert torch.equal(model.base_w.data, orig_base_w)
        assert torch.equal(model.base_fp32.data, orig_base_fp32)

        # Second offload skips NVMe writes because frozen base weights are immutable.
        s2 = offloader.offload_models([model], cuda_only=(device.type == "cuda"))
        assert s2.num_params_offloaded == 2
        assert s2.num_params_written_to_nvme == 0
        assert s2.bytes_written_to_nvme == 0

        r2 = offloader.reload_models([model], device=device, verify_sha256=True)
        assert r2.num_params_reloaded == 2
        assert torch.equal(model.base_w.data, orig_base_w)
    finally:
        offloader.close()


def test_adapter_only_ckpt_filter_and_4stream_rng(tmp_path: Path):
    sharded = {
        "decoder.layers.0.self_attention.linear_qkv.to_wrap.weight": torch.zeros(1024, 1024),
        "decoder.layers.0.self_attention.linear_qkv.adapter.linear_in.weight": torch.ones(32, 1024),
        "decoder.layers.0.self_attention.linear_qkv.adapter.linear_out.weight": torch.ones(1024, 32),
        "decoder.layers.1.mlp.experts.linear_fc1.to_wrap.weight": torch.zeros(2048, 1024),
        "decoder.layers.1.mlp.experts.linear_fc1.adapter.lora_a.weight": torch.ones(32, 1024),
    }
    filtered = filter_adapter_only_sharded_state_dict(sharded)
    assert len(filtered) == 3
    assert all("to_wrap" not in k for k in filtered)

    # Save & restore all 4 RNG streams per rank.
    torch.manual_seed(1234)
    np.random.seed(5678)
    random.seed(9012)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(3456)

    saved_rng = collect_per_rank_rng_state(include_megatron_cuda_rng=False)
    save_per_rank_rng_state(str(tmp_path), rank=0, rng_state=saved_rng)

    expected_cpu = torch.randn(4)
    expected_np = np.random.randn(4)
    expected_py = [random.random() for _ in range(4)]
    expected_cuda = torch.randn(4, device="cuda") if torch.cuda.is_available() else None

    # Perturb RNGs then restore.
    _ = torch.randn(100)
    _ = np.random.randn(100)
    _ = random.random()
    if torch.cuda.is_available():
        _ = torch.randn(100, device="cuda")

    loaded_rng = load_per_rank_rng_state(str(tmp_path), rank=0)
    restore_per_rank_rng_state(loaded_rng)
    assert torch.equal(torch.randn(4), expected_cpu)
    assert np.array_equal(np.random.randn(4), expected_np)
    assert [random.random() for _ in range(4)] == expected_py
    if expected_cuda is not None:
        assert torch.equal(torch.randn(4, device="cuda"), expected_cuda)

    # Validate checkpoint completeness & <2 GiB/node budget.
    torch.save({"model_state_dict": filtered}, tmp_path / "adapter_tp0_pp0_cp0_dp0_ep0_etp0.pt")
    torch.save({"step": 1}, tmp_path / "data.pt")
    val_ok = validate_adapter_checkpoint(
        str(tmp_path),
        expected_world_size=1,
        num_nodes=1,
        max_bytes_per_node=2 * 1024**3,
        require_dataloader_state=True,
    )
    assert val_ok.ok, val_ok.errors

    val_too_big = validate_adapter_checkpoint(
        str(tmp_path),
        expected_world_size=1,
        num_nodes=1,
        max_bytes_per_node=64,
        require_dataloader_state=True,
    )
    assert not val_too_big.ok


def test_tis_cap_and_online_pre_optimizer_health_monitor_and_stop_file(tmp_path: Path):
    # Token-level TIS cap=2.0 via tis_imp_ratio_cap alias.
    opc = OffPolicyCorrectionConfig(tis_imp_ratio_cap=2.0)
    assert opc.tis_ratio_type == "token"
    assert opc.token_tis_ratio_clip_high == 2.0

    old_lp = torch.tensor([[-1.0, -0.5, -2.0, -0.2]])
    roll_lp = torch.tensor([[-3.0, -0.5, -2.0, -0.2]])
    loss = torch.ones_like(old_lp)
    mask = torch.ones_like(old_lp)
    corrected_loss, _, tis_metrics = apply_off_policy_correction(loss, old_lp, roll_lp, mask, opc)
    assert pytest.approx(corrected_loss[0, 0].item(), rel=1e-5) == 2.0  # exp(2.0)=7.389 capped at 2.0
    assert pytest.approx(corrected_loss[0, 1].item(), rel=1e-5) == 1.0
    assert "is_ratio_mean" in tis_metrics

    # Single-step logprob_mae > 0.04 hard stop BEFORE optimizer.step().
    stop_path = str(tmp_path / "STOP")
    diag_dir = str(tmp_path / "diag")
    mon = OnlineMismatchHealthMonitor(
        MismatchHealthMonitorConfig(
            hard_stop_logprob_mae=0.04,
            clip_outlier_token_fraction_max=0.05,
            tail_kl_window_size=10,
            tail_kl_relative_rise_limit=0.30,
            tail_kl_consecutive_windows=2,
            stop_file_path=stop_path,
            diagnostic_dump_dir=diag_dir,
        )
    )
    d_bad_mae = mon.evaluate_pre_optimizer_step(
        1,
        {"health/logprob_mae": 0.045, "health/clip_outlier_token_fraction": 0.01, "health/tail_kl_contribution": 0.001},
    )
    assert d_bad_mae.should_halt is True
    assert "logprob_mae" in (d_bad_mae.reason or "")
    scene_path = mon.save_diagnostic_scene(d_bad_mae)
    assert scene_path is not None and os.path.exists(scene_path)

    # Single-step clip-outlier > 0.05 hard stop.
    d_bad_clip = mon.evaluate_pre_optimizer_step(
        1,
        {"health/logprob_mae": 0.015, "health/clip_outlier_token_fraction": 0.06, "health/tail_kl_contribution": 0.001},
    )
    assert d_bad_clip.should_halt is True
    assert "clip_outlier_token_fraction" in (d_bad_clip.reason or "")

    # 10-step window tail-KL trend stop: >30% above steps 1..10 baseline for 2 consecutive windows.
    mon2 = OnlineMismatchHealthMonitor(
        MismatchHealthMonitorConfig(
            tail_kl_window_size=10,
            tail_kl_relative_rise_limit=0.30,
            tail_kl_consecutive_windows=2,
            stop_file_path=stop_path,
        )
    )
    # Baseline steps 1..10: tail_kl = 0.01
    for s in range(1, 11):
        dec = mon2.evaluate_pre_optimizer_step(
            s,
            {
                "health/logprob_mae": 0.01,
                "health/clip_outlier_token_fraction": 0.01,
                "health/tail_kl_contribution": 0.01,
            },
        )
        assert not dec.should_halt
    assert pytest.approx(mon2.baseline_tail_kl_mean, rel=1e-6) == 0.01

    # Window 2 (steps 11..20): +40% rise -> 1st breach, should NOT halt yet.
    for s in range(11, 21):
        dec = mon2.evaluate_pre_optimizer_step(
            s,
            {
                "health/logprob_mae": 0.015,
                "health/clip_outlier_token_fraction": 0.01,
                "health/tail_kl_contribution": 0.014,
            },
        )
        assert not dec.should_halt
    assert mon2.consecutive_tail_kl_breaches == 1

    # Window 3 (steps 21..30): +50% rise -> 2nd consecutive breach -> MUST halt at step 30!
    for s in range(21, 30):
        dec = mon2.evaluate_pre_optimizer_step(
            s,
            {
                "health/logprob_mae": 0.015,
                "health/clip_outlier_token_fraction": 0.01,
                "health/tail_kl_contribution": 0.015,
            },
        )
        assert not dec.should_halt
    dec30 = mon2.evaluate_pre_optimizer_step(
        30,
        {"health/logprob_mae": 0.015, "health/clip_outlier_token_fraction": 0.01, "health/tail_kl_contribution": 0.015},
    )
    assert dec30.should_halt is True
    assert "Tail-KL trend stop" in (dec30.reason or "")

    # Online metrics calculation check.
    m = compute_online_mismatch_metrics(
        torch.tensor([[-1.0, -1.0, -1.0, -1.0]]),
        torch.tensor([[-1.01, -1.01, -1.01, -2.5]]),
        torch.tensor([[1, 1, 1, 1]]),
    )
    assert m["health/tail_token_fraction"] == pytest.approx(0.25)
    assert m["health/tail_kl_contribution"] > 0.0

    # Atomic STOP file with stop_after_step=50.
    write_atomic_stop_file(stop_path, stop_after_step=50, reason="stop after step 50")
    assert mon2.check_atomic_stop_file(49) is None
    reason50 = mon2.check_atomic_stop_file(50)
    assert reason50 is not None and "stop after step 50" in reason50


def test_chunked_mirror_efault_retry_stagger_and_memory_telemetry(tmp_path: Path, monkeypatch):
    # Enforce hard chunk ceilings (>1 MiB write or >4 MiB read rejected).
    with pytest.raises(ValueError):
        ChunkedMirrorConfig(write_chunk_bytes=2 * 1024 * 1024)
    with pytest.raises(ValueError):
        ChunkedMirrorConfig(read_chunk_bytes=8 * 1024 * 1024)

    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "dst"
    src_dir.mkdir()
    payload = os.urandom(3 * 1024 * 1024 + 12345)  # >3 MiB across multiple 1 MiB write chunks
    (src_dir / "shard0.bin").write_bytes(payload)

    # Inject a simulated transient EFAULT on the first os.write call.
    real_write = os.write
    state = {"injected": False}

    def flaky_write(fd: int, data: Any) -> int:
        if not state["injected"]:
            state["injected"] = True
            raise OSError(errno.EFAULT, "Simulated transient EFAULT")
        return real_write(fd, data)

    monkeypatch.setattr(os, "write", flaky_write)
    res = copy_file_chunked_safe(
        str(src_dir / "shard0.bin"),
        str(dst_dir / "shard0.bin"),
        config=ChunkedMirrorConfig(write_chunk_bytes=1024 * 1024, read_chunk_bytes=4 * 1024 * 1024),
    )
    assert res.bytes_copied == len(payload)
    assert res.efault_retries == 1
    assert (dst_dir / "shard0.bin").read_bytes() == payload

    # Staggered mirror must refuse mirroring during sleep/wake/sync transition_guard.
    mirror = StaggeredDirectoryMirror(
        lock_file_path=str(tmp_path / "mirror.lock"),
        config=ChunkedMirrorConfig(write_chunk_bytes=512 * 1024, read_chunk_bytes=1024 * 1024),
    )
    with mirror.transition_guard("vllm_wake"):
        with pytest.raises(RuntimeError, match="transition"):
            mirror.mirror_directory(str(src_dir), str(dst_dir / "dir_copy"))
    dir_res = mirror.mirror_directory(str(src_dir), str(dst_dir / "dir_copy"))
    assert dir_res.files_copied == 1
    assert dir_res.total_bytes == len(payload)

    # Persistent JSONL memory telemetry & dynamic save headroom guard.
    fake_meminfo = tmp_path / "meminfo"
    fake_meminfo.write_text("MemTotal: 958398464 kB\nMemAvailable: 500000000 kB\nCached: 10000000 kB\n")
    fake_cg = tmp_path / "cgroup"
    fake_cg.mkdir()
    (fake_cg / "memory.current").write_text(str(350 * 1024**3))
    (fake_cg / "memory.peak").write_text(str(410 * 1024**3))
    (fake_cg / "memory.max").write_text(str(914 * 1024**3))

    tel_path = tmp_path / "telemetry" / "memory_events.jsonl"
    logger_tel = MemoryTelemetryLogger(
        str(tel_path),
        nvme_path=str(tmp_path),
        rank=0,
        proc_meminfo_path=str(fake_meminfo),
        cgroup_root=str(fake_cg),
    )
    snap = logger_tel.record(step=1, phase="post_sleep_l1", extra={"note": "test"})
    assert snap.cgroup_memory_current_bytes == 350 * 1024**3
    assert snap.mem_available_bytes == 500000000 * 1024
    lines = tel_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["phase"] == "post_sleep_l1"

    safe = check_dynamic_save_headroom(
        non_save_host_peak_bytes=450 * 1024**3,
        measured_save_delta_bytes=20 * 1024**3,
        host_memory_limit_bytes=914 * 1024**3,
    )
    assert safe.safe_to_save is True
    unsafe = check_dynamic_save_headroom(
        non_save_host_peak_bytes=800 * 1024**3,
        measured_save_delta_bytes=30 * 1024**3,
        host_memory_limit_bytes=914 * 1024**3,
    )
    assert unsafe.safe_to_save is False


def test_validate_cfg_http_weight_transfer_and_lora_name_resolution():
    from types import SimpleNamespace

    from skyrl.backends.skyrl_train.inference_servers.utils import (
        resolve_policy_model_name,
    )
    from skyrl.train.config.config import SkyRLTrainConfig
    from skyrl.train.utils.utils import validate_cfg

    cfg = SkyRLTrainConfig()
    cfg.trainer.strategy = "megatron"
    cfg.trainer.logger = "console"
    cfg.trainer.policy.model.path = "/fake/model"
    cfg.generator.max_input_length = cfg.trainer.max_prompt_length
    cfg.trainer.policy.megatron_config.lora_config.merge_lora = False
    cfg.trainer.policy.model.lora.rank = 32
    cfg.trainer.policy.model.lora.alpha = 64
    cfg.trainer.policy.model.lora.lora_name = "policy_custom_lora"
    cfg.trainer.policy.model.lora.sync_mode = "http_weight_transfer"
    cfg.trainer.policy.model.lora.http_lora_transport = "weight_transfer_engine"
    # Should pass LoRA sync_mode validation without raising ValueError on sync_mode.
    validate_cfg(cfg)

    assert resolve_policy_model_name(cfg) == "policy_custom_lora"
    cfg_no_lora = SimpleNamespace(
        trainer=SimpleNamespace(
            policy=SimpleNamespace(
                model=SimpleNamespace(path="/fake/base", lora=SimpleNamespace(rank=0, lora_name="x"))
            )
        ),
        generator=SimpleNamespace(inference_engine=SimpleNamespace(served_model_name=None)),
    )
    assert resolve_policy_model_name(cfg_no_lora) == "/fake/base"

    cfg_bad = SkyRLTrainConfig()
    cfg_bad.trainer.strategy = "megatron"
    cfg_bad.trainer.logger = "console"
    cfg_bad.trainer.policy.model.path = "/fake/model"
    cfg_bad.generator.max_input_length = cfg_bad.trainer.max_prompt_length
    cfg_bad.trainer.policy.megatron_config.lora_config.merge_lora = False
    cfg_bad.trainer.policy.model.lora.rank = 32
    cfg_bad.trainer.policy.model.lora.sync_mode = "http_weight_transfer"
    cfg_bad.trainer.policy.model.lora.http_lora_transport = "bogus_transport"
    with pytest.raises(ValueError, match="http_lora_transport"):
        validate_cfg(cfg_bad)

    # Cross-container IPC guard: http_weight_transfer + colocate_all=True MUST use NCCL, never IPC.
    from skyrl.backends.skyrl_train.weight_sync import (
        get_transfer_strategy,
        get_vllm_receive_backend,
    )

    assert get_transfer_strategy("nccl", True, lora_sync_mode="http_weight_transfer") == "nccl"
    assert get_vllm_receive_backend("nccl", True, lora_sync_mode="http_weight_transfer") == "skyrl_nccl"
    with pytest.raises(ValueError, match="CUDA IPC"):
        get_transfer_strategy("ipc", True, lora_sync_mode="http_weight_transfer")

    cfg_ipc = SkyRLTrainConfig()
    cfg_ipc.trainer.strategy = "megatron"
    cfg_ipc.trainer.logger = "console"
    cfg_ipc.trainer.policy.model.path = "/fake/model"
    cfg_ipc.generator.max_input_length = cfg_ipc.trainer.max_prompt_length
    cfg_ipc.trainer.policy.megatron_config.lora_config.merge_lora = False
    cfg_ipc.trainer.policy.model.lora.rank = 32
    cfg_ipc.trainer.policy.model.lora.sync_mode = "http_weight_transfer"
    cfg_ipc.generator.inference_engine.weight_sync_backend = "ipc"
    with pytest.raises((ValueError, AssertionError)):
        validate_cfg(cfg_ipc)


def test_megatron_lora_adapter_source_3d_shared_outer_and_multi_round_reset(monkeypatch):
    import sys
    import types

    # Ensure real megatron namespace package (if installed) is loaded before stubbing peft_bridge.
    try:
        import megatron  # noqa: F401
    except ImportError:
        pkg = types.ModuleType("megatron")
        pkg.__path__ = []  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "megatron", pkg)

    from skyrl.backends.skyrl_train.weight_sync.sources import MegatronLoraAdapterSource

    e, r, k, n = 8, 16, 64, 32
    seen_stack_flags: List[bool] = []

    # Stub megatron.bridge.models.conversion.peft_bridge so this test is standalone.
    fake_peft_bridge = types.ModuleType("megatron.bridge.models.conversion.peft_bridge")
    fake_peft_bridge.build_adapter_config_dict = lambda *args, **kw: {
        "r": kw.get("dim", r),
        "lora_alpha": kw.get("alpha", 32),
        "target_modules": list(kw.get("target_modules", [])),
    }
    fake_peft_bridge.infer_target_modules_from_adapter_weights = lambda names: ["w1", "w2"]
    for mod_name in (
        "megatron.bridge",
        "megatron.bridge.models",
        "megatron.bridge.models.conversion",
    ):
        if mod_name not in sys.modules:
            stub = types.ModuleType(mod_name)
            stub.__path__ = []  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, mod_name, stub)
    monkeypatch.setitem(sys.modules, "megatron.bridge.models.conversion.peft_bridge", fake_peft_bridge)

    class _FakeBridge:
        def export_adapter_weights(self, model, **kwargs):
            seen_stack_flags.append(bool(kwargs.get("stack_3d_moe", False)))
            yield (
                "model.layers.1.feed_forward.experts.up_proj.lora_A.weight",
                torch.randn(1, r, k, dtype=torch.bfloat16),
            )
            yield (
                "model.layers.1.feed_forward.experts.up_proj.lora_B.weight",
                torch.randn(e, n, r, dtype=torch.bfloat16),
            )
            yield (
                "model.layers.1.feed_forward.experts.down_proj.lora_A.weight",
                torch.randn(e, r, n, dtype=torch.bfloat16),
            )
            yield (
                "model.layers.1.feed_forward.experts.down_proj.lora_B.weight",
                torch.randn(1, k, r, dtype=torch.bfloat16),
            )

    lora_cls = type("LC", (), {"dim": r, "alpha": 32, "target_modules": ["linear_fc1", "linear_fc2"]})()
    src = MegatronLoraAdapterSource(
        dtype=torch.bfloat16,
        experts_per_shared_adapter=1,
        bridge=_FakeBridge(),
        actor_module=[nn.Linear(4, 4)],
        lora_cls=lora_cls,
        base_model_name_or_path="/fake/model",
        preserve_shared_outer_3d=True,
        is_non_gated_moe=True,
        num_moe_experts=e,
    )

    # Round 1
    src.set_lora_name("rl_policy_lora")
    src.prepare()
    assert src.receive_target.get("aliases", {}) == {}
    batch1 = dict(src.iter_full())
    assert seen_stack_flags == [True]
    assert sorted(batch1.keys()) == [
        "base_model.model.model.layers.1.feed_forward.experts.w1.lora_A.weight",
        "base_model.model.model.layers.1.feed_forward.experts.w1.lora_B.weight",
        "base_model.model.model.layers.1.feed_forward.experts.w2.lora_A.weight",
        "base_model.model.model.layers.1.feed_forward.experts.w2.lora_B.weight",
    ]
    assert batch1["base_model.model.model.layers.1.feed_forward.experts.w1.lora_A.weight"].shape == (1, r, k)
    assert batch1["base_model.model.model.layers.1.feed_forward.experts.w1.lora_B.weight"].shape == (e, n, r)
    assert batch1["base_model.model.model.layers.1.feed_forward.experts.w2.lora_A.weight"].shape == (e, r, n)
    assert batch1["base_model.model.model.layers.1.feed_forward.experts.w2.lora_B.weight"].shape == (1, k, r)

    # Simulate rank>0 http_safetensors fallback: prepare() -> reset_prepared() (without iter_full) -> next round prepare().
    src.prepare()
    src.reset_prepared()
    src.prepare()
    batch2 = dict(src.iter_full())
    assert seen_stack_flags == [True, True, True]
    assert len(batch2) == 4


def test_http_lora_client_monotonic_version_and_enable_moe_shared_loras_spec():
    srv = _MockDPWorkerServer(dp_rank=0)
    client = SkyrlWeightSyncClient([srv.url], data_parallel_size=1)
    try:
        cfg = HttpLoRASyncConfig(
            lora_name="rl_policy_lora",
            lora_int_id=1,
            rank=32,
            alpha=64.0,
            is_3d_lora_weight=True,
            enable_moe_shared_loras=True,
        )
        sync_client = HttpLoRAWeightTransferClient(client, cfg)
        # Even if caller passes a minimal peft_config omitting enable_moe_shared_loras,
        # build_adapter_spec must propagate cfg.enable_moe_shared_loras.
        spec = sync_client.build_adapter_spec(peft_config={"r": 32, "lora_alpha": 64})
        assert spec["peft_config"]["enable_moe_shared_loras"] is True

        tensors = {"base_model.model.layers.1.experts.w1.lora_A.weight": torch.randn(1, 32, 64, dtype=torch.bfloat16)}
        r1 = sync_client.sync_via_http_safetensors(tensors, peft_config={"r": 32, "lora_alpha": 64})
        r2 = sync_client.sync_via_http_safetensors(
            tensors, peft_config={"r": 32, "lora_alpha": 64}, expect_changed_from=r1.checksums_by_server
        )
        assert r1.weight_version == "lora_v1" and r2.weight_version == "lora_v2"
        finish_bodies = [body for path, body in srv.calls if path == "/finish_weight_update"]
        assert finish_bodies[0]["weight_version"] == "lora_v1"
        assert finish_bodies[1]["weight_version"] == "lora_v2"
    finally:
        client.close()
        srv.close()


def test_frozen_param_nvme_offload_single_fd_many_params_and_scalar(tmp_path: Path):
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    class _ManyParamModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scalar_frozen = nn.Parameter(
                torch.tensor(3.14159, dtype=torch.float32, device=device), requires_grad=False
            )
            self.weights = nn.ParameterList(
                [
                    nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16, device=device), requires_grad=False)
                    for _ in range(1500)
                ]
            )
            self.lora_a = nn.Parameter(torch.randn(4, 16, dtype=torch.bfloat16, device=device), requires_grad=True)

    model = _ManyParamModel()
    orig_scalar = model.scalar_frozen.detach().clone()
    orig_first = model.weights[0].detach().clone()
    orig_last = model.weights[-1].detach().clone()

    offloader = FrozenParamNVMeOffloader(
        str(tmp_path / "single_fd_offload"),
        bounce_buffer_bytes=64 * 1024,
        allow_memory_fs=True,
        compute_sha256=True,
    )
    try:
        s1 = offloader.offload_models([model], cuda_only=(device.type == "cuda"))
        assert s1.num_params_offloaded == 1501
        assert s1.num_params_written_to_nvme == 1501
        assert offloader.open_fd_count == 1
        assert model.scalar_frozen.data.untyped_storage().size() == 0

        r1 = offloader.reload_models([model], device=device, verify_sha256=True)
        assert r1.num_params_reloaded == 1501
        assert torch.equal(model.scalar_frozen.data, orig_scalar)
        assert torch.equal(model.weights[0].data, orig_first)
        assert torch.equal(model.weights[-1].data, orig_last)
    finally:
        offloader.close()


def test_token_weighted_health_metrics_strict_missing_halt_and_diagnostic_bundle(tmp_path: Path):
    # Microbatch 1: 10 valid tokens with abs diff 0.08
    mb1 = compute_online_mismatch_metrics(
        torch.full((1, 10), -1.0),
        torch.full((1, 10), -1.08),
        torch.ones((1, 10)),
    )
    # Microbatch 2: 90 valid tokens with abs diff 0.01
    mb2 = compute_online_mismatch_metrics(
        torch.full((1, 90), -1.0),
        torch.full((1, 90), -1.01),
        torch.ones((1, 90)),
    )
    merged_mbs = {k: [mb1[k], mb2[k]] for k in mb1}
    reduced = reduce_metrics(merged_mbs, sum_loss_metrics=True)
    reconstructed = reconstruct_token_weighted_health_metrics(reduced)
    # True token-weighted MAE = (10*0.08 + 90*0.01) / 100 = 0.017 (unweighted mean would be 0.045!)
    assert reconstructed["health/logprob_mae"] == pytest.approx(0.017, rel=1e-5)
    assert reconstructed["health/logprob_max_abs"] == pytest.approx(0.08, rel=1e-5)

    mon = OnlineMismatchHealthMonitor(
        MismatchHealthMonitorConfig(
            hard_stop_logprob_mae=0.04,
            diagnostic_dump_dir=str(tmp_path / "diag_bundle"),
        )
    )
    # Missing required mismatch metrics must trigger strict halt (never silent 0.0).
    dec_missing = mon.evaluate_pre_optimizer_step(1, {"policy_loss": 0.1})
    assert dec_missing.should_halt is True
    assert "missing" in (dec_missing.reason or "").lower()

    # Deduplication on repeated step evaluation.
    dec_ok1 = mon.evaluate_pre_optimizer_step(2, reconstructed)
    dec_ok2 = mon.evaluate_pre_optimizer_step(2, reconstructed)
    assert not dec_ok1.should_halt and not dec_ok2.should_halt
    assert len(mon._tail_kl_history) == 1

    # Diagnostic scene bundle persists both JSON and .pt tensor bundle.
    scene_path = mon.save_diagnostic_scene(
        dec_missing,
        rollout_samples={"sequences": torch.tensor([[1, 2, 3]])},
        old_log_probs=torch.tensor([[-1.0, -1.1]]),
        rollout_log_probs=torch.tensor([[-1.5, -1.6]]),
        loss_mask=torch.tensor([[1, 1]]),
        adapter_state={"lora_a": torch.ones(2, 4)},
        manifests={"step": 1},
    )
    assert scene_path is not None and os.path.exists(scene_path)
    meta = json.loads(Path(scene_path).read_text(encoding="utf-8"))
    bundle_path = meta["artifact_bundle_path"]
    assert os.path.exists(bundle_path)
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    assert set(bundle.keys()) >= {"rollout_samples", "old_log_probs", "rollout_log_probs", "loss_mask", "adapter_state"}
