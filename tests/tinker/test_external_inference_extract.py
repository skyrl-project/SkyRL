"""Extraction of external-inference checkpoints when the first samples for one arrive together."""

import io
import os
import tarfile
import threading
import time
from pathlib import Path

import pytest
from cloudpathlib.local import LocalS3Client, LocalS3Path

from skyrl.tinker.extra import external_inference

ADAPTER_CONFIG = '{"peft_type": "LORA"}'


def _archive_bytes() -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        data = ADAPTER_CONFIG.encode()
        info = tarfile.TarInfo("adapter_config.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def test_a_process_that_loses_the_rename_reuses_the_winners_directory(tmp_path, monkeypatch):
    """Renaming onto another process's non-empty directory raises ENOTEMPTY, not FileExistsError."""
    archive = tmp_path / "ckpt.tar.gz"
    archive.write_bytes(_archive_bytes())
    target = tmp_path / "lora" / "model-a_ckpt"
    real_exists = Path.exists
    checked = []

    def exists_then_lose(path):
        # This process checks before the other one finishes; then the other's directory appears.
        if path == target and not checked:
            checked.append(path)
            target.mkdir(parents=True)
            (target / "adapter_config.json").write_text(ADAPTER_CONFIG)
            return False
        return real_exists(path)

    monkeypatch.setattr(Path, "exists", exists_then_lose)
    external_inference._extract_checkpoint_sync(archive, target)
    assert (target / "adapter_config.json").read_text() == ADAPTER_CONFIG


def test_extraction_errors_without_a_winner_still_raise(tmp_path):
    with pytest.raises(OSError):
        external_inference._extract_checkpoint_sync(tmp_path / "missing.tar.gz", tmp_path / "lora" / "x")


def test_concurrent_first_samples_extract_once_and_all_succeed(tmp_path, monkeypatch):
    """Concurrent downloads of one object share cloudpathlib's cache file; a reader that saw another's
    partial download as newer than the object raised OverwriteNewerLocalError."""
    client = LocalS3Client(local_storage_dir=tmp_path / "s3")
    client.set_as_default_client()
    source = LocalS3Path("s3://bucket/ckpts/model-a/sampler_weights/ckpt.tar.gz")
    source.write_bytes(_archive_bytes())
    past = time.time() - 60  # The object predates any cache file, as in S3.
    os.utime(client._cloud_path_to_local(source), (past, past))
    source.clear_cache()

    downloads = []

    def slow_download(self, cloud_path, local_path):
        # Write half the object, pause, then finish: the window other readers raced into.
        downloads.append(str(cloud_path))
        payload = Path(self._cloud_path_to_local(cloud_path)).read_bytes()
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        with open(local_path, "wb") as f:
            f.write(payload[: len(payload) // 2])
            f.flush()
            time.sleep(0.5)
            f.write(payload[len(payload) // 2 :])
        return Path(local_path)

    monkeypatch.setattr(LocalS3Client, "_download_file", slow_download)
    target = tmp_path / "lora" / "model-a_ckpt"
    errors = []

    def first_sample(delay):
        time.sleep(delay)  # Later requests arrive while the first download is in progress.
        try:
            # Each request builds its own path object, as the external client does.
            external_inference._extract_checkpoint_sync(LocalS3Path(str(source)), target)
        except Exception as error:  # noqa: BLE001 - collected and asserted below
            errors.append(error)

    threads = [threading.Thread(target=first_sample, args=(0.1 * i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert len(downloads) == 1
    assert (target / "adapter_config.json").read_text() == ADAPTER_CONFIG
