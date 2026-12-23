import contextlib
import datetime
from pathlib import Path
import tempfile
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from openpi.training import ema as ema_lib
from openpi.training.ema import ExponentialMovingAverage


class UnevenTiedModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.first = torch.nn.Parameter(torch.arange(7, dtype=torch.float32))
        self.first_alias = self.first
        self.scalar = torch.nn.Parameter(torch.tensor(3.0, dtype=torch.float32))
        self.tail = torch.nn.Parameter(torch.arange(5, dtype=torch.float32) + 10)
        self.register_buffer("counter", torch.tensor(17))


class OneElementModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.only = torch.nn.Parameter(torch.tensor([2.0], dtype=torch.float32))


def _set_step(model: torch.nn.Module, step: int) -> None:
    with torch.no_grad():
        for index, parameter in enumerate(model.parameters()):
            values = torch.arange(parameter.numel(), dtype=torch.float32).reshape(parameter.shape)
            parameter.copy_(values + step * 7 + index * 0.25)


def _legacy_state(model: torch.nn.Module, decay: float, steps: tuple[int, ...]) -> dict:
    ema = ExponentialMovingAverage(model, decay)
    for step in steps:
        _set_step(model, step)
        ema.update(model)
    state = ema.state_dict()
    return {
        "decay": state["decay"],
        "num_updates": state["num_updates"],
        "shadow": {name: value.detach().cpu().clone() for name, value in state["shadow"].items()},
    }


def _init_process_group(rank: int, world_size: int, rendezvous: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=30),
    )


def _destroy_process_group() -> None:
    if dist.is_initialized():
        with contextlib.suppress(Exception):
            dist.destroy_process_group()


def _spawn(worker, world_size: int) -> None:
    with tempfile.TemporaryDirectory() as directory:
        rendezvous = str(Path(directory) / "gloo-rendezvous")
        mp.spawn(worker, args=(world_size, rendezvous), nprocs=world_size, join=True)


def _assert_full_state(actual: dict, expected: dict) -> None:
    assert actual["decay"] == expected["decay"]
    assert actual["num_updates"] == expected["num_updates"]
    assert actual["shadow"].keys() == expected["shadow"].keys()
    for name, expected_value in expected["shadow"].items():
        actual_value = actual["shadow"][name]
        assert actual_value.device.type == "cpu"
        assert actual_value.dtype == torch.float32
        assert actual_value.shape == expected_value.shape
        assert torch.equal(actual_value, expected_value), name


def _contains_tensor(value) -> bool:
    if isinstance(value, torch.Tensor):
        return True
    if isinstance(value, dict):
        return any(_contains_tensor(key) or _contains_tensor(item) for key, item in value.items())
    if isinstance(value, list | tuple):
        return any(_contains_tensor(item) for item in value)
    return False


def _gather_exact_worker(rank: int, world_size: int, rendezvous: str) -> None:
    _init_process_group(rank, world_size, rendezvous)
    try:
        model = UnevenTiedModel()
        reference_model = UnevenTiedModel()
        ema = ExponentialMovingAverage(model, 0.875, rank=rank, world_size=world_size)
        reference = ExponentialMovingAverage(reference_model, 0.875)
        ema_lib._TRANSFER_CHUNK_ELEMENTS = 2  # noqa: SLF001 - Force multi-chunk transport.

        expected_local_sizes = (4, 4, 5)
        assert sum(value.numel() for value in ema.shadow.values()) == expected_local_sizes[rank]
        assert sum(value.numel() for value in ema.shadow.values()) < 13
        assert "first_alias" not in ema.shadow
        assert max(expected_local_sizes) - min(expected_local_sizes) <= 1

        for step in (1, 2, 4, 9):
            _set_step(model, step)
            _set_step(reference_model, step)
            ema.update(model)
            reference.update(reference_model)

        object_collectives = 0
        tensor_transfers = 0
        original_all_gather_object = dist.all_gather_object
        original_send = dist.send
        original_recv = dist.recv

        def checked_all_gather_object(output, value, *args, **kwargs):
            nonlocal object_collectives
            object_collectives += 1
            assert not _contains_tensor(value)
            assert dist.get_backend(kwargs.get("group")) == "gloo"
            return original_all_gather_object(output, value, *args, **kwargs)

        def checked_send(tensor, *args, **kwargs):
            nonlocal tensor_transfers
            tensor_transfers += 1
            assert tensor.device.type == "cpu"
            assert dist.get_backend(kwargs.get("group")) == "gloo"
            return original_send(tensor, *args, **kwargs)

        def checked_recv(tensor, *args, **kwargs):
            nonlocal tensor_transfers
            tensor_transfers += 1
            assert tensor.device.type == "cpu"
            assert dist.get_backend(kwargs.get("group")) == "gloo"
            return original_recv(tensor, *args, **kwargs)

        with (
            mock.patch.object(dist, "all_gather_object", side_effect=checked_all_gather_object),
            mock.patch.object(dist, "send", side_effect=checked_send),
            mock.patch.object(dist, "recv", side_effect=checked_recv),
        ):
            gathered = ema.gather_state_dict()
        assert object_collectives >= 2
        assert tensor_transfers > 0
        if rank == 0:
            assert gathered is not None
            _assert_full_state(gathered, reference.state_dict())
            assert gathered["shadow"]["first"].shape == (7,)
            assert gathered["shadow"]["scalar"].shape == torch.Size([])
            assert gathered["shadow"]["tail"].shape == (5,)
        else:
            assert gathered is None
    finally:
        _destroy_process_group()


def _resume_worker(rank: int, world_size: int, rendezvous: str) -> None:
    _init_process_group(rank, world_size, rendezvous)
    try:
        decay = 0.75
        model = UnevenTiedModel()
        legacy = _legacy_state(model, decay, (1, 3, 5))
        reference_model = UnevenTiedModel()
        reference = ExponentialMovingAverage(reference_model, decay)
        reference.load_state_dict(legacy)

        sharded_model = UnevenTiedModel()
        sharded = ExponentialMovingAverage(sharded_model, decay, rank=rank, world_size=world_size)
        ema_lib._TRANSFER_CHUNK_ELEMENTS = 3  # noqa: SLF001 - Force multi-chunk transport.
        sharded.load_state_dict(legacy)
        for step in (8, 13):
            _set_step(sharded_model, step)
            _set_step(reference_model, step)
            sharded.update(sharded_model)
            reference.update(reference_model)

        gathered = sharded.gather_state_dict()
        if rank == 0:
            assert gathered is not None
            _assert_full_state(gathered, reference.state_dict())
        else:
            assert gathered is None
    finally:
        _destroy_process_group()


def _divergent_updates_worker(rank: int, world_size: int, rendezvous: str) -> None:
    _init_process_group(rank, world_size, rendezvous)
    try:
        model = UnevenTiedModel()
        ema = ExponentialMovingAverage(model, 0.5, rank=rank, world_size=world_size)
        ema.update(model)
        if rank == 1:
            ema.update(model)

        with pytest.raises(RuntimeError, match="EMA metadata differs across ranks"):
            ema.gather_state_dict()
    finally:
        _destroy_process_group()


def _empty_owner_worker(rank: int, world_size: int, rendezvous: str) -> None:
    _init_process_group(rank, world_size, rendezvous)
    try:
        model = OneElementModel()
        reference = ExponentialMovingAverage(OneElementModel(), 0.5)
        ema = ExponentialMovingAverage(model, 0.5, rank=rank, world_size=world_size)
        assert sum(value.numel() for value in ema.shadow.values()) == (1 if rank == world_size - 1 else 0)
        _set_step(model, 6)
        reference_model = OneElementModel()
        _set_step(reference_model, 6)
        ema.update(model)
        reference.update(reference_model)
        gathered = ema.gather_state_dict()
        if rank == 0:
            assert gathered is not None
            _assert_full_state(gathered, reference.state_dict())
        else:
            assert gathered is None
    finally:
        _destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required")
def test_gather_matches_unsharded_reference_bit_exact_with_chunking():
    _spawn(_gather_exact_worker, 3)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required")
def test_full_legacy_state_resumes_in_shards_and_continues_bit_exact():
    _spawn(_resume_worker, 3)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required")
def test_gather_rejects_divergent_update_counts_on_every_rank():
    _spawn(_divergent_updates_worker, 2)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required")
def test_rank_without_owned_parameters_can_update_and_gather():
    _spawn(_empty_owner_worker, 3)


def test_single_rank_state_dict_remains_full_shape_and_cpu():
    model = UnevenTiedModel()
    ema = ExponentialMovingAverage(model, 0.9, rank=0, world_size=1)
    state = ema.state_dict()
    assert state["shadow"].keys() == {"first", "scalar", "tail"}
    for name, parameter in model.named_parameters():
        assert state["shadow"][name].shape == parameter.shape
        assert state["shadow"][name].device.type == "cpu"
        assert state["shadow"][name].dtype == torch.float32


@pytest.mark.parametrize(
    ("rank", "world_size"),
    [(-1, 2), (2, 2), (0, 0), (0, -1)],
)
def test_invalid_explicit_rank_configuration_is_rejected(rank: int, world_size: int):
    with pytest.raises(ValueError, match="EMA rank"):
        ExponentialMovingAverage(OneElementModel(), 0.9, rank=rank, world_size=world_size)


def test_sharded_state_dict_requires_collective_gather():
    ema = ExponentialMovingAverage(UnevenTiedModel(), 0.9, rank=0, world_size=2)
    with pytest.raises(RuntimeError, match="gather"):
        ema.state_dict()


def test_load_full_state_rejects_malformed_fp32_tensors():
    model = UnevenTiedModel()
    valid = _legacy_state(model, 0.9, (1,))

    cases = []
    wrong_decay = {**valid, "decay": 0.8}
    cases.append(wrong_decay)
    wrong_names = {**valid, "shadow": {**valid["shadow"], "extra": torch.ones(1)}}
    cases.append(wrong_names)
    wrong_shape = {
        **valid,
        "shadow": {**valid["shadow"], "first": torch.ones(8, dtype=torch.float32)},
    }
    cases.append(wrong_shape)
    wrong_dtype = {
        **valid,
        "shadow": {**valid["shadow"], "tail": valid["shadow"]["tail"].to(torch.float64)},
    }
    cases.append(wrong_dtype)

    for state in cases:
        ema = ExponentialMovingAverage(UnevenTiedModel(), 0.9, rank=1, world_size=3)
        with pytest.raises((TypeError, ValueError)):
            ema.load_state_dict(state)
