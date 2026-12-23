import dataclasses

import jax
import torch

from openpi.models import pi0_config
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader


class _IndexDataset:
    def __init__(self, size: int):
        self._size = size

    def __getitem__(self, index: int) -> int:
        return index

    def __len__(self) -> int:
        return self._size


def _distributed_loader(
    *, rank: int, shuffle: bool, seed: int, num_batches: int, dataset_size: int = 12, batch_size: int = 2
):
    dataset = _IndexDataset(dataset_size)
    sampler = torch.utils.data.distributed.DistributedSampler(
        dataset,
        num_replicas=2,
        rank=rank,
        shuffle=shuffle,
        seed=seed,
        drop_last=True,
    )
    return _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=batch_size,
        sampler=sampler,
        num_batches=num_batches,
        framework="pytorch",
    )


def _indices(loader: _data_loader.TorchDataLoader) -> list[int]:
    return [index for batch in loader for index in batch.tolist()]


def test_torch_data_loader():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 16)

    loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=4,
        num_batches=2,
    )
    batches = list(loader)

    assert len(batches) == 2
    for batch in batches:
        assert all(x.shape[0] == 4 for x in jax.tree.leaves(batch))


def test_torch_data_loader_infinite():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 4)

    loader = _data_loader.TorchDataLoader(dataset, local_batch_size=4)
    data_iter = iter(loader)

    for _ in range(10):
        _ = next(data_iter)


def test_torch_data_loader_parallel():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 10)

    loader = _data_loader.TorchDataLoader(dataset, local_batch_size=4, num_batches=2, num_workers=2)
    batches = list(loader)

    assert len(batches) == 2

    for batch in batches:
        assert all(x.shape[0] == 4 for x in jax.tree.leaves(batch))


def test_distributed_sampler_reshuffles_each_dataset_pass():
    loaders = [_distributed_loader(rank=rank, shuffle=True, seed=17, num_batches=6) for rank in range(2)]
    rank_indices = [_indices(loader) for loader in loaders]

    samples_per_rank = 6
    global_orders = []
    for epoch in range(2):
        partitions = [indices[epoch * samples_per_rank : (epoch + 1) * samples_per_rank] for indices in rank_indices]
        assert set(partitions[0]).isdisjoint(partitions[1])
        assert set(partitions[0] + partitions[1]) == set(range(12))
        global_orders.append([index for pair in zip(*partitions, strict=True) for index in pair])

    assert global_orders[0] != global_orders[1]

    repeated = [_indices(_distributed_loader(rank=rank, shuffle=True, seed=17, num_batches=6)) for rank in range(2)]
    assert repeated == rank_indices


def test_distributed_sampler_does_not_reorder_when_shuffle_is_false():
    for rank in range(2):
        indices = _indices(_distributed_loader(rank=rank, shuffle=False, seed=17, num_batches=6))
        assert indices[:6] == indices[6:]


def test_distributed_sampler_num_batches_tracks_real_passes_across_iter_calls():
    loader = _distributed_loader(
        rank=0,
        shuffle=True,
        seed=29,
        num_batches=3,
        dataset_size=8,
        batch_size=2,
    )

    expected_by_epoch = []
    dataset = _IndexDataset(8)
    sampler = torch.utils.data.distributed.DistributedSampler(
        dataset,
        num_replicas=2,
        rank=0,
        shuffle=True,
        seed=29,
        drop_last=True,
    )
    for epoch in range(4):
        sampler.set_epoch(epoch)
        expected_by_epoch.append(list(sampler))

    first = _indices(loader)
    second = _indices(loader)

    assert first == expected_by_epoch[0] + expected_by_epoch[1][:2]
    assert second == expected_by_epoch[2] + expected_by_epoch[3][:2]


def test_create_torch_data_loader_passes_seed_to_distributed_sampler(monkeypatch):
    dataset = _IndexDataset(8)
    sampler_args = {}
    distributed_sampler = torch.utils.data.distributed.DistributedSampler

    class _CapturingDistributedSampler(distributed_sampler):
        def __init__(self, *args, **kwargs):
            sampler_args.update(kwargs)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(_data_loader, "create_torch_dataset", lambda *_args: dataset)
    monkeypatch.setattr(_data_loader, "transform_dataset", lambda value, *_args, **_kwargs: value)
    monkeypatch.setattr(torch.utils.data.distributed, "DistributedSampler", _CapturingDistributedSampler)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)

    _data_loader.create_torch_data_loader(
        object(),
        object(),
        action_horizon=1,
        batch_size=4,
        shuffle=True,
        seed=73,
        num_batches=1,
        framework="pytorch",
    )

    assert sampler_args["seed"] == 73


def test_with_fake_dataset():
    config = _config.get_config("debug")

    loader = _data_loader.create_data_loader(config, skip_norm_stats=True, num_batches=2)
    batches = list(loader)

    assert len(batches) == 2

    for batch in batches:
        assert all(x.shape[0] == config.batch_size for x in jax.tree.leaves(batch))

    for _, actions in batches:
        assert actions.shape == (config.batch_size, config.model.action_horizon, config.model.action_dim)


def test_with_real_dataset():
    config = _config.get_config("pi0_aloha_sim")
    config = dataclasses.replace(config, batch_size=4)

    loader = _data_loader.create_data_loader(
        config,
        # Skip since we may not have the data available.
        skip_norm_stats=True,
        num_batches=2,
        shuffle=True,
    )
    # Make sure that we can get the data config.
    assert loader.data_config().repo_id == config.data.repo_id

    batches = list(loader)

    assert len(batches) == 2

    for _, actions in batches:
        assert actions.shape == (config.batch_size, config.model.action_horizon, config.model.action_dim)


def _expected_rank_order(*, rank: int, seed: int, epochs: int, dataset_size: int = 12) -> list[int]:
    sampler = torch.utils.data.distributed.DistributedSampler(
        _IndexDataset(dataset_size), num_replicas=2, rank=rank, shuffle=True, seed=seed, drop_last=True
    )
    order = []
    for epoch in range(epochs):
        sampler.set_epoch(epoch)
        order += list(sampler)
    return order


def test_skip_batches_continues_data_order_after_resume():
    # 6 samples per rank per epoch, batch size 2 -> 3 batches per epoch.
    expected = {rank: _expected_rank_order(rank=rank, seed=5, epochs=4) for rank in range(2)}
    for consumed in (0, 2, 3, 4, 7):
        for rank in range(2):
            loader = _distributed_loader(rank=rank, shuffle=True, seed=5, num_batches=4)
            loader.skip_batches(consumed)
            start = consumed * 2
            assert _indices(loader) == expected[rank][start : start + 8]


def test_pytorch_single_process_loader_is_resumable():
    def make_loader():
        return _data_loader.create_torch_data_loader(
            _config.DataConfig(repo_id="fake"),
            model_config=pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48),
            action_horizon=50,
            batch_size=4,
            skip_norm_stats=True,
            shuffle=True,
            num_batches=6,
            seed=3,
            framework="pytorch",
        )

    def states(loader):
        return [batch[0].state for batch in loader]

    full = states(make_loader())
    resumed_loader = make_loader()
    resumed_loader.skip_batches(5)
    resumed = states(resumed_loader)
    for got, want in zip(resumed, full[5:], strict=False):
        assert torch.equal(got, want)
