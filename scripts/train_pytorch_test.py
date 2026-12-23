import dataclasses
import datetime
import os
import random
from unittest import mock

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest
import safetensors.torch
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from openpi.training import config as _config
from openpi.training.ema import ExponentialMovingAverage

from . import train_pytorch as train


class TinyPolicy(torch.nn.Module):
    def __init__(self, config=None):
        super().__init__()
        if config is not None:
            assert config.dtype == "float32"
        self.weight = torch.nn.Parameter(torch.tensor([1.0, 0.01]))
        self.alias = self.weight

    def set_training_compute_dtype(self, precision):
        self.compute_dtype = precision

    def forward(self, observation, actions):
        return (observation["state"] * self.weight - actions).square()


class StochasticPolicy(TinyPolicy):
    def __init__(self, config=None):
        super().__init__(config)
        # Real model construction consumes RNGs before checkpoint restoration.
        with torch.no_grad():
            self.weight.add_(torch.randn_like(self.weight) + float(np.random.normal()) + random.random())

    def forward(self, observation, actions):
        noise = torch.randn_like(actions)
        target = actions + noise + float(np.random.normal()) + random.random()
        return (observation["state"] * self.weight - target).square()


class SnapshotPolicy(TinyPolicy):
    def __init__(self):
        super().__init__()
        self.register_buffer("counter", torch.tensor(7))


class _Batches(list):
    """A one-batch loader that accepts the trainer's resume call."""

    def skip_batches(self, num_batches):
        pass


def make_config(tmp_path, **kwargs):
    return dataclasses.replace(
        _config.get_config("debug_pi05"),
        checkpoint_base_dir=str(tmp_path),
        exp_name="test",
        overwrite=False,
        save_interval=2,
        num_train_steps=3,
        **kwargs,
    )


def update_once(model, optimizer, ema):
    model.weight.sum().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    if ema is not None:
        ema.update(model)


@pytest.mark.parametrize("decay", [None, 0.99])
def test_checkpoint_exports_ema_but_resumes_raw(tmp_path, decay):
    config = make_config(tmp_path, ema_decay=decay)
    model = TinyPolicy()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    ema = ExponentialMovingAverage(model, decay) if decay is not None else None
    update_once(model, optimizer, ema)
    update_once(model, optimizer, ema)
    raw = model.weight.detach().clone()
    ptr = model.weight.data_ptr()
    train.save_checkpoint(model, optimizer, 2, config, is_main=True, data_config=_config.DataConfig(), ema=ema)
    assert model.weight.data_ptr() == ptr
    torch.testing.assert_close(model.weight, raw)

    inference = TinyPolicy()
    inference_path = config.checkpoint_dir / "2" / "model.safetensors"
    safetensors.torch.load_model(inference, inference_path)
    expected = raw if ema is None else ema.shadow["weight"]
    torch.testing.assert_close(inference.weight, expected)
    restored = TinyPolicy()
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.1)
    restored_ema = ExponentialMovingAverage(restored, decay) if decay is not None else None
    step = train.load_checkpoint(restored, restored_optimizer, config.checkpoint_dir, "cpu", ema=restored_ema)
    assert step == 2
    torch.testing.assert_close(restored.weight, raw)
    for state in restored_optimizer.state.values():
        assert state["exp_avg"].dtype == torch.float32
        assert state["exp_avg_sq"].dtype == torch.float32
    update_once(model, optimizer, ema)
    update_once(restored, restored_optimizer, restored_ema)
    torch.testing.assert_close(restored.weight, model.weight)
    if ema is not None:
        torch.testing.assert_close(restored_ema.shadow["weight"], ema.shadow["weight"])


@pytest.mark.parametrize("keep_period", [None, 3])
def test_checkpoint_retention_keeps_recent_and_periodic_steps(tmp_path, keep_period):
    config = dataclasses.replace(make_config(tmp_path), save_interval=1, num_train_steps=10, keep_period=keep_period)
    directory = config.checkpoint_dir
    directory.mkdir(parents=True)
    for name in ("tmp_999", "notes"):
        (directory / name).mkdir()
        (directory / name / "marker").write_text("keep")
    (directory / "999").write_text("numeric file")
    link_target = tmp_path / "linked-checkpoint"
    link_target.mkdir()
    (link_target / "marker").write_text("keep link target")
    (directory / "0").symlink_to(link_target, target_is_directory=True)

    model = TinyPolicy()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    ema = ExponentialMovingAverage(model, 0.99)
    checkpoint_files = {
        "training_model.safetensors",
        "model.safetensors",
        "ema.pt",
        "optimizer.pt",
        "metadata.pt",
        "rng.pt",
        "config.json",
    }
    removed = []
    original_rmtree = train.shutil.rmtree

    def check_completed_save(path, *args, **kwargs):
        # Cleanup must only start after every component has reached the final directory.
        assert checkpoint_files <= {item.name for item in (directory / str(step)).iterdir()}
        removed.append(path.name)
        return original_rmtree(path, *args, **kwargs)

    with mock.patch.object(train.shutil, "rmtree", side_effect=check_completed_save):
        for step in range(1, 11):
            update_once(model, optimizer, ema)
            train.save_checkpoint(
                model, optimizer, step, config, is_main=True, data_config=_config.DataConfig(), ema=ema
            )

    expected = {7, 8, 9, 10} if keep_period is None else {3, 6, 7, 8, 9, 10}
    kept = {
        int(path.name)
        for path in directory.iterdir()
        if path.name.isdigit() and not path.is_symlink() and path.is_dir()
    }
    assert kept == expected
    assert removed
    for name in ("tmp_999", "notes"):
        assert (directory / name / "marker").read_text() == "keep"
    assert (directory / "999").read_text() == "numeric file"
    assert (directory / "0").is_symlink()
    assert (link_target / "marker").read_text() == "keep link target"

    restored = TinyPolicy()
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.1)
    restored_ema = ExponentialMovingAverage(restored, 0.99)
    assert train.load_checkpoint(restored, restored_optimizer, directory, "cpu", ema=restored_ema) == 10
    torch.testing.assert_close(restored.weight, model.weight, atol=0, rtol=0)
    torch.testing.assert_close(restored_ema.shadow, ema.shadow, atol=0, rtol=0)
    update_once(model, optimizer, ema)
    update_once(restored, restored_optimizer, restored_ema)
    torch.testing.assert_close(restored.weight, model.weight, atol=0, rtol=0)
    torch.testing.assert_close(restored_ema.shadow, ema.shadow, atol=0, rtol=0)


@pytest.mark.parametrize("stage", ["write_failure", "rename_failure", "non_main"])
def test_checkpoint_retention_requires_a_completed_main_save(tmp_path, stage):
    config = dataclasses.replace(make_config(tmp_path), save_interval=1, num_train_steps=6, keep_period=None)
    directory = config.checkpoint_dir
    for step in range(1, 6):
        (directory / str(step)).mkdir(parents=True)
        (directory / str(step) / "marker").write_text(str(step))
    model = TinyPolicy()
    optimizer = torch.optim.AdamW(model.parameters())
    if stage == "non_main":
        train._save_checkpoint_on_main(  # noqa: SLF001 - Exercise the rank guard after shared checkpoint gathering.
            model, optimizer, 6, config, is_main=False, data_config=_config.DataConfig(), rng_states=[]
        )
    else:
        target, name = (safetensors.torch, "save_model") if stage == "write_failure" else (type(directory), "rename")
        with (
            mock.patch.object(target, name, side_effect=OSError("simulated checkpoint failure")),
            pytest.raises(OSError, match="simulated checkpoint failure"),
        ):
            train.save_checkpoint(model, optimizer, 6, config, is_main=True, data_config=_config.DataConfig())
    assert not (directory / "6").exists()
    for step in range(1, 6):
        assert (directory / str(step) / "marker").read_text() == str(step)


def test_ema_checkpoint_uses_snapshot_without_mutating_live_model(tmp_path):
    config = make_config(tmp_path, ema_decay=0.5)
    model = SnapshotPolicy()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    ema = ExponentialMovingAverage(model, 0.5)
    ema.update(model)
    with torch.no_grad():
        model.weight.add_(4)
        model.counter.fill_(13)

    before = {
        name: (tensor.data_ptr(), tensor.device, tensor._version, tensor.detach().clone())  # noqa: SLF001
        for name, tensor in model.state_dict(keep_vars=True).items()
    }
    raw_weight = before["weight"][3]
    raw_buffer = before["counter"][3]

    train.save_checkpoint(model, optimizer, 2, config, is_main=True, data_config=_config.DataConfig(), ema=ema)

    assert model.weight is model.alias
    for name, tensor in model.state_dict(keep_vars=True).items():
        pointer, device, version, values = before[name]
        assert tensor.data_ptr() == pointer
        assert tensor.device == device
        assert tensor._version == version  # noqa: SLF001 - Regression guard for DDP autograd hooks.
        torch.testing.assert_close(tensor, values, atol=0, rtol=0)

    inference = SnapshotPolicy()
    safetensors.torch.load_model(inference, config.checkpoint_dir / "2" / "model.safetensors")
    assert inference.weight is inference.alias
    torch.testing.assert_close(inference.weight, ema.shadow["weight"], atol=0, rtol=0)
    torch.testing.assert_close(inference.counter, raw_buffer, atol=0, rtol=0)

    resumed = SnapshotPolicy()
    safetensors.torch.load_model(resumed, config.checkpoint_dir / "2" / "training_model.safetensors")
    assert resumed.weight is resumed.alias
    torch.testing.assert_close(resumed.weight, raw_weight, atol=0, rtol=0)
    torch.testing.assert_close(resumed.counter, raw_buffer, atol=0, rtol=0)


def test_resume_refuses_missing_raw_weights(tmp_path):
    config = make_config(tmp_path)
    model = TinyPolicy()
    optimizer = torch.optim.AdamW(model.parameters())
    ema = ExponentialMovingAverage(model, 0.99)
    train.save_checkpoint(model, optimizer, 2, config, is_main=True, data_config=_config.DataConfig(), ema=ema)
    (config.checkpoint_dir / "2" / "training_model.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="No model checkpoint"):
        train.load_checkpoint(model, optimizer, config.checkpoint_dir, "cpu")


def test_legacy_resume_cannot_invent_ema_history(tmp_path):
    config = make_config(tmp_path)
    model = TinyPolicy()
    optimizer = torch.optim.AdamW(model.parameters())
    train.save_checkpoint(model, optimizer, 2, config, is_main=True, data_config=_config.DataConfig())
    with pytest.raises(ValueError, match="no EMA history"):
        train.load_checkpoint(model, optimizer, config.checkpoint_dir, "cpu", ExponentialMovingAverage(model, 0.99))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_initial_checkpoint_precision_guard(tmp_path, dtype):
    path = tmp_path / "model.safetensors"
    safetensors.torch.save_file({"weight": torch.ones(2, dtype=dtype)}, path)
    if dtype == torch.float32:
        train.validate_fp32_initial_weights(path)
    else:
        with pytest.raises(ValueError, match="Re-convert the original JAX"):
            train.validate_fp32_initial_weights(path)


@pytest.mark.parametrize("policy_type", [TinyPolicy, StochasticPolicy])
def test_toy_resume_preserves_model_optimizer_and_ema(tmp_path, monkeypatch, policy_type):
    monkeypatch.setattr(train.openpi.models_pytorch.pi0_pytorch, "PI0Pytorch", policy_type)
    monkeypatch.setattr(train, "setup_ddp", lambda: (False, 0, torch.device("cpu")))
    monkeypatch.setattr(train, "cleanup_ddp", lambda: None)
    monkeypatch.setattr(train, "init_wandb", lambda *args, **kwargs: None)
    batch = ({"state": torch.ones(2, 2)}, torch.zeros(2, 2))
    monkeypatch.setattr(train, "build_datasets", lambda config: (_Batches([batch]), _config.DataConfig()))
    config = make_config(tmp_path / "resumed")
    original_model_dtype = config.model.dtype
    train.train_loop(config)
    assert config.model.dtype == original_model_dtype
    assert {d.name for d in config.checkpoint_dir.iterdir()} == {"2", "3"}
    train.train_loop(dataclasses.replace(config, resume=True, num_train_steps=5))
    uninterrupted = dataclasses.replace(config, checkpoint_base_dir=str(tmp_path / "full"), num_train_steps=5)
    train.train_loop(uninterrupted)
    assert_matching_checkpoints(config.checkpoint_dir / "5", uninterrupted.checkpoint_dir / "5")
    assert torch.load(config.checkpoint_dir / "5" / "ema.pt", weights_only=True)["num_updates"] == 5


def assert_matching_checkpoints(resumed, uninterrupted):
    for filename in ("training_model.safetensors", "model.safetensors"):
        torch.testing.assert_close(
            safetensors.torch.load_file(resumed / filename),
            safetensors.torch.load_file(uninterrupted / filename),
            rtol=0,
            atol=0,
        )
    for filename in ("optimizer.pt", "ema.pt"):
        torch.testing.assert_close(
            torch.load(resumed / filename, weights_only=True),
            torch.load(uninterrupted / filename, weights_only=True),
            rtol=0,
            atol=0,
        )

    resumed_rng = torch.load(resumed / "rng.pt", weights_only=True)
    uninterrupted_rng = torch.load(uninterrupted / "rng.pt", weights_only=True)
    assert resumed_rng["version"] == uninterrupted_rng["version"]
    for got, want in zip(resumed_rng["rank_states"], uninterrupted_rng["rank_states"], strict=True):
        torch.testing.assert_close(got["torch_cpu"], want["torch_cpu"], rtol=0, atol=0)
        torch.testing.assert_close(got["torch_cuda"], want["torch_cuda"], rtol=0, atol=0)
        assert got["numpy"] == want["numpy"]
        assert got["python"] == want["python"]


def _ddp_train(rank, directory, *, invalid_resume=False):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["WORLD_SIZE"] = "2"
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{directory}/rendezvous",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=60),
    )
    config = make_config(directory, batch_size=4)
    if invalid_resume:
        config = dataclasses.replace(config, resume=True)
    batch = ({"state": torch.full((2, 2), float(rank + 1))}, torch.zeros(2, 2))
    with (
        mock.patch.object(train.openpi.models_pytorch.pi0_pytorch, "PI0Pytorch", TinyPolicy),
        mock.patch.object(train, "init_wandb"),
        mock.patch.object(train, "build_datasets", return_value=(_Batches([batch]), _config.DataConfig())),
    ):
        if invalid_resume:
            try:
                with pytest.raises(RuntimeError, match="EMA update count does not match"):
                    train.train_loop(config)
            finally:
                dist.destroy_process_group()
        else:
            train.train_loop(config)


def test_two_rank_training_with_sharded_ema(tmp_path):
    mp.spawn(_ddp_train, args=(str(tmp_path),), nprocs=2, join=True)
    config = make_config(tmp_path)
    ema = torch.load(config.checkpoint_dir / "3" / "ema.pt", map_location="cpu", weights_only=True)
    assert ema["num_updates"] == 3
    assert {d.name for d in config.checkpoint_dir.iterdir()} == {"2", "3"}
    metadata = torch.load(config.checkpoint_dir / "3" / "metadata.pt", weights_only=False)
    assert metadata["ema_storage"] == "ddp_sharded"


def _ddp_invalid_resume(rank, directory):
    _ddp_train(rank, directory, invalid_resume=True)


def test_two_rank_ema_restore_failure_is_propagated(tmp_path):
    config = make_config(tmp_path)
    model = TinyPolicy()
    optimizer = torch.optim.AdamW(model.parameters())
    # Intentionally inconsistent: checkpoint step two with zero EMA updates.
    train.save_checkpoint(
        model,
        optimizer,
        2,
        config,
        is_main=True,
        data_config=_config.DataConfig(),
        ema=ExponentialMovingAverage(model, 0.99),
    )
    mp.spawn(_ddp_invalid_resume, args=(str(tmp_path),), nprocs=2, join=True)


def test_pretrained_preset_cannot_silently_start_from_random_weights(monkeypatch):
    config = _config.get_config("pi05_rby1_sample")
    setup = mock.Mock(side_effect=AssertionError("DDP must not initialize"))
    monkeypatch.setattr(train, "setup_ddp", setup)
    with pytest.raises(ValueError, match="requires --pytorch-weight-path"):
        train.train_loop(config)
    setup.assert_not_called()


def _ddp_checkpoint_roundtrip(rank, directory, fail_save):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    dist.init_process_group(
        "gloo",
        init_method=f"file://{directory}/checkpoint_rendezvous",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=60),
    )
    try:
        config = make_config(directory)
        model = TinyPolicy()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
        ema = ExponentialMovingAverage(model, 0.99, rank=rank, world_size=2)
        assert sum(value.numel() for value in ema.shadow.values()) == 1
        assert train.load_checkpoint(model, optimizer, config.checkpoint_dir, "cpu", ema=ema) == 2
        update_once(model, optimizer, ema)
        raw = model.weight.detach().clone()
        ptr = model.weight.data_ptr()
        if fail_save:
            original_save = safetensors.torch.save_model

            def fail_inference_save(model_to_save, filename):
                if str(filename).endswith("/model.safetensors"):
                    raise OSError("simulated full disk")
                return original_save(model_to_save, filename)

            with (
                mock.patch.object(safetensors.torch, "save_model", side_effect=fail_inference_save),
                pytest.raises(RuntimeError, match="Checkpoint save failed across ranks.*simulated full disk"),
            ):
                train.save_checkpoint(model, optimizer, 3, config, rank == 0, _config.DataConfig(), ema=ema)
        else:
            train.save_checkpoint(model, optimizer, 3, config, rank == 0, _config.DataConfig(), ema=ema)
        assert model.weight.data_ptr() == ptr
        assert model.weight is model.alias
        torch.testing.assert_close(model.weight, raw, atol=0, rtol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("fail_save", [False, True])
def test_legacy_to_sharded_checkpoint_roundtrip_and_writer_failure(tmp_path, fail_save):
    config = make_config(tmp_path)
    model = TinyPolicy()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    ema = ExponentialMovingAverage(model, 0.99)
    for _ in range(2):
        update_once(model, optimizer, ema)
    # This full CPU checkpoint has the same structure as the old rank-zero-only EMA.
    train.save_checkpoint(model, optimizer, 2, config, is_main=True, data_config=_config.DataConfig(), ema=ema)
    mp.spawn(_ddp_checkpoint_roundtrip, args=(str(tmp_path), fail_save), nprocs=2, join=True)
    if fail_save:
        assert not (config.checkpoint_dir / "3").exists()
        assert train.get_latest_checkpoint_step(config.checkpoint_dir) == 2
        return
    update_once(model, optimizer, ema)
    restored = TinyPolicy()
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.1)
    restored_ema = ExponentialMovingAverage(restored, 0.99)
    assert train.load_checkpoint(restored, restored_optimizer, config.checkpoint_dir, "cpu", ema=restored_ema) == 3
    inference = TinyPolicy()
    safetensors.torch.load_model(inference, config.checkpoint_dir / "3" / "model.safetensors")
    torch.testing.assert_close(inference.weight, ema.shadow["weight"], atol=0, rtol=0)
    update_once(model, optimizer, ema)
    update_once(restored, restored_optimizer, restored_ema)
    torch.testing.assert_close(restored.weight, model.weight, atol=0, rtol=0)
    torch.testing.assert_close(restored_ema.shadow["weight"], ema.shadow["weight"], atol=0, rtol=0)


def test_existing_experiment_is_preserved_before_model_or_logging_initialization(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    config.checkpoint_dir.mkdir(parents=True)
    marker = config.checkpoint_dir / "existing-checkpoint"
    marker.write_bytes(b"keep existing training")
    monkeypatch.setattr(train, "setup_ddp", lambda: (False, 0, torch.device("cpu")))
    initialize = mock.Mock(side_effect=AssertionError("must reject before initializing training"))
    monkeypatch.setattr(train, "init_wandb", initialize)
    monkeypatch.setattr(train, "build_datasets", initialize)
    monkeypatch.setattr(train.openpi.models_pytorch.pi0_pytorch, "PI0Pytorch", initialize)
    with pytest.raises(FileExistsError, match="--overwrite or --resume"):
        train.train_loop(config)
    initialize.assert_not_called()
    assert marker.read_bytes() == b"keep existing training"


def test_indivisible_batch_size_is_rejected_before_overwrite_deletes_anything(tmp_path, monkeypatch):
    config = dataclasses.replace(make_config(tmp_path, batch_size=100), overwrite=True)
    marker = config.checkpoint_dir / "1" / "marker"
    marker.parent.mkdir(parents=True)
    marker.write_text("keep")
    monkeypatch.setattr(train, "setup_ddp", lambda: (True, 0, torch.device("cpu")))
    monkeypatch.setattr(train.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(train.dist, "get_world_size", lambda: 8)
    with pytest.raises(ValueError, match="divisible by world size"):
        train.train_loop(config)
    assert marker.read_text() == "keep"


def test_explicit_overwrite_prepares_a_clean_directory(tmp_path):
    config = dataclasses.replace(make_config(tmp_path), overwrite=True)
    config.checkpoint_dir.mkdir(parents=True)
    (config.checkpoint_dir / "old-checkpoint").write_text("old")
    assert not train.prepare_checkpoint_directory(config, is_main=True)
    assert list(config.checkpoint_dir.iterdir()) == []


def test_legacy_checkpoint_without_rng_resumes_with_warning(tmp_path, caplog):
    config = make_config(tmp_path)
    model = TinyPolicy()
    optimizer = torch.optim.AdamW(model.parameters())
    train.save_checkpoint(model, optimizer, 2, config, is_main=True, data_config=_config.DataConfig())
    (config.checkpoint_dir / "2" / "rng.pt").unlink()
    assert train.load_checkpoint(model, optimizer, config.checkpoint_dir, "cpu") == 2
    assert "Checkpoint has no RNG state" in caplog.text


def test_rng_world_size_change_keeps_fresh_seed_with_warning(tmp_path, caplog):
    train.set_seed(42, 0)
    state = train.capture_rng_state()
    torch.save({"version": 1, "rank_states": [state, state]}, tmp_path / "rng.pt")
    train.set_seed(17, 0)
    expected = torch.rand(4)
    train.set_seed(17, 0)
    train.restore_rng_state(tmp_path, "cpu")
    torch.testing.assert_close(torch.rand(4), expected, rtol=0, atol=0)
    assert "RNG checkpoint world size changed from 2 to 1" in caplog.text


def test_cuda_rng_is_restored_to_the_rank_device(tmp_path):
    cuda_state = torch.tensor([1, 2, 3], dtype=torch.uint8)
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "get_rng_state", return_value=cuda_state),
    ):
        state = train.capture_rng_state()
    torch.save({"version": 1, "rank_states": [state]}, tmp_path / "rng.pt")
    with mock.patch.object(torch.cuda, "set_rng_state") as restore:
        train.restore_rng_state(tmp_path, torch.device("cuda:3"))
    assert torch.equal(restore.call_args.args[0], cuda_state)
    assert restore.call_args.kwargs["device"] == torch.device("cuda:3")


def _ddp_existing_directory_worker(rank, directory):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    dist.init_process_group(
        "gloo",
        init_method=f"file://{directory}/directory-rendezvous",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        config = make_config(directory)
        with pytest.raises(RuntimeError, match="Checkpoint directory preparation failed.*already exists"):
            train.prepare_checkpoint_directory(config, is_main=rank == 0)
        # Both ranks must receive the error and remain able to enter a collective.
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_existing_directory_failure_reaches_every_ddp_rank(tmp_path):
    config = make_config(tmp_path)
    config.checkpoint_dir.mkdir(parents=True)
    marker = config.checkpoint_dir / "existing-checkpoint"
    marker.write_text("keep")
    mp.spawn(_ddp_existing_directory_worker, args=(str(tmp_path),), nprocs=2, join=True)
    assert marker.read_text() == "keep"


def _ddp_stochastic_resume_worker(rank, directory):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["WORLD_SIZE"] = "2"
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{directory}/rng-rendezvous",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=60),
    )
    try:
        config = make_config(f"{directory}/resumed", batch_size=4)
        batch = ({"state": torch.full((2, 2), float(rank + 1))}, torch.zeros(2, 2))
        with (
            mock.patch.object(train.openpi.models_pytorch.pi0_pytorch, "PI0Pytorch", StochasticPolicy),
            mock.patch.object(train, "init_wandb"),
            mock.patch.object(train, "cleanup_ddp"),
            mock.patch.object(train, "build_datasets", return_value=(_Batches([batch]), _config.DataConfig())),
        ):
            train.train_loop(config)
            train.train_loop(dataclasses.replace(config, resume=True, num_train_steps=5))
            train.train_loop(dataclasses.replace(config, checkpoint_base_dir=f"{directory}/full", num_train_steps=5))
    finally:
        dist.destroy_process_group()


def test_two_rank_stochastic_resume_preserves_each_rank_rng_and_training(tmp_path):
    mp.spawn(_ddp_stochastic_resume_worker, args=(str(tmp_path),), nprocs=2, join=True)
    resumed = make_config(tmp_path / "resumed").checkpoint_dir / "5"
    uninterrupted = make_config(tmp_path / "full").checkpoint_dir / "5"
    assert_matching_checkpoints(resumed, uninterrupted)
    states = torch.load(resumed / "rng.pt", weights_only=True)["rank_states"]
    assert len(states) == 2
    assert not torch.equal(states[0]["torch_cpu"], states[1]["torch_cpu"])


def test_main_sets_process_environment_before_training(monkeypatch):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.setenv("TORCH_DISTRIBUTED_DEBUG", "OFF")
    seen = {}
    monkeypatch.setattr(train, "init_logging", lambda: None)
    monkeypatch.setattr(_config, "cli", lambda: "config")
    monkeypatch.setattr(
        train,
        "train_loop",
        lambda config: seen.update(
            alloc=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), debug=os.environ.get("TORCH_DISTRIBUTED_DEBUG")
        ),
    )
    train.main()
    assert seen == {"alloc": "expandable_segments:True", "debug": "OFF"}
