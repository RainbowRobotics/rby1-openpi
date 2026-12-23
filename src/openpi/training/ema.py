"""FP32 exponential moving averages for the native PyTorch trainer."""

import torch
import torch.distributed as dist

_TRANSFER_CHUNK_ELEMENTS = 4 * 1024 * 1024  # At most 16 MiB of FP32 CPU staging memory per rank.


class ExponentialMovingAverage:
    def __init__(self, model: torch.nn.Module, decay: float, *, rank: int = 0, world_size: int = 1):
        if not 0.0 <= decay < 1.0:
            raise ValueError("EMA decay must be in [0, 1).")
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("EMA rank must be in [0, world_size), with world_size >= 1.")
        self.decay = decay
        self.num_updates = 0
        self.rank = rank
        self.world_size = world_size
        self._checkpoint_group = None
        # named_parameters removes tied aliases, so each weight is updated only once.
        parameters = dict(model.named_parameters())
        self.device = next(iter(parameters.values())).device if parameters else torch.device("cpu")
        self.shapes = {name: param.shape for name, param in parameters.items()}
        self.total_numel = sum(param.numel() for param in parameters.values())
        self.offsets = {}
        self.slices = {}
        self.shadow = {}
        offset = 0
        for name, param in parameters.items():
            if world_size > 1 and (not param.is_contiguous() or param.device != self.device):
                raise ValueError("Sharded EMA requires contiguous parameters on one device per rank.")
            self.offsets[name] = offset
            start, end = self._slice(name, rank)
            if world_size == 1:
                self.shadow[name] = param.detach().float().clone()
                self.slices[name] = (0, param.numel())
            elif end > start:
                self.slices[name] = (start, end)
                self.shadow[name] = param.detach().view(-1)[start:end].float().clone()
            offset += param.numel()

    def _slice(self, name: str, rank: int) -> tuple[int, int]:
        offset = self.offsets[name]
        size = self.shapes[name].numel()
        start = max(0, min(size, self.total_numel * rank // self.world_size - offset))
        end = max(0, min(size, self.total_numel * (rank + 1) // self.world_size - offset))
        return start, end

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for name, param in model.named_parameters():
            if name not in self.shadow:
                continue
            value = param.detach()
            if self.world_size > 1:
                start, end = self.slices[name]
                value = value.view(-1)[start:end]
            # Match the constant-decay JAX recurrence, including the first update.
            self.shadow[name].mul_(self.decay).add_(value.float(), alpha=1.0 - self.decay)
        self.num_updates += 1

    def state_dict(self) -> dict:
        if self.world_size > 1:
            raise RuntimeError("Use gather_state_dict() on all ranks to export a sharded EMA.")
        return {"decay": self.decay, "num_updates": self.num_updates, "shadow": self.shadow}

    @torch.no_grad()
    def gather_state_dict(self) -> dict | None:
        """Collect the legacy full CPU checkpoint on rank zero; all EMA ranks must call.

        CPU/Gloo transfers avoid CUDA point-to-point communicator allocations on rank
        zero. Tensor shards travel in bounded chunks; the full EMA stays on CPU.
        """
        if self.world_size == 1:
            return {
                "decay": self.decay,
                "num_updates": self.num_updates,
                "shadow": {name: value.cpu() for name, value in self.shadow.items()},
            }
        if not dist.is_initialized() or (dist.get_rank(), dist.get_world_size()) != (self.rank, self.world_size):
            raise RuntimeError("EMA rank/world_size does not match the default process group.")
        if self._checkpoint_group is None:
            self._checkpoint_group = (
                dist.group.WORLD if dist.get_backend() == "gloo" else dist.new_group(backend="gloo")
            )
        group = self._checkpoint_group

        metadata = (self.decay, self.num_updates, tuple(self.shapes.items()))
        all_metadata = [None] * self.world_size
        dist.all_gather_object(all_metadata, metadata, group=group)
        if any(item != metadata for item in all_metadata):
            raise RuntimeError("EMA metadata differs across ranks (decay, update count, or parameter shapes).")

        full_shadow = None
        buffer = None
        error = None
        try:
            if self.shadow.keys() != self.slices.keys():
                raise ValueError("Local EMA shard names do not match the partition.")
            for name, (start, end) in self.slices.items():
                value = self.shadow[name]
                if value.dtype != torch.float32 or value.numel() != end - start or value.device != self.device:
                    raise ValueError(f"Invalid local EMA shard: {name}")
            if self.rank == 0:
                full_shadow = {
                    name: torch.empty(shape, dtype=torch.float32, device="cpu") for name, shape in self.shapes.items()
                }
                buffer = torch.empty(min(_TRANSFER_CHUNK_ELEMENTS, self.total_numel), dtype=torch.float32, device="cpu")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        errors = [None] * self.world_size
        dist.all_gather_object(errors, error, group=group)
        if any(item is not None for item in errors):
            raise RuntimeError(f"EMA checkpoint preparation failed across ranks: {errors}")

        for name in self.shapes:
            for owner in range(self.world_size):
                start, end = self._slice(name, owner)
                for position in range(start, end, _TRANSFER_CHUNK_ELEMENTS):
                    count = min(_TRANSFER_CHUNK_ELEMENTS, end - position)
                    if self.rank == owner:
                        value = self.shadow[name][position - start : position - start + count]
                        if owner != 0:
                            dist.send(value.cpu(), dst=0, group=group)
                    if self.rank == 0:
                        if owner != 0:
                            value = buffer[:count]
                            dist.recv(value, src=owner, group=group)
                        full_shadow[name].view(-1)[position : position + count].copy_(value)
        if self.rank != 0:
            return None
        return {"decay": self.decay, "num_updates": self.num_updates, "shadow": full_shadow}

    @torch.no_grad()
    def load_state_dict(self, state: dict) -> None:
        if state["decay"] != self.decay:
            raise ValueError(f"EMA decay changed on resume: checkpoint={state['decay']}, config={self.decay}")
        if state["shadow"].keys() != self.shapes.keys():
            raise ValueError("EMA parameter names do not match the model.")
        for name, value in state["shadow"].items():
            if value.shape != self.shapes[name]:
                raise ValueError(f"EMA shape mismatch for {name}")
            if value.dtype != torch.float32:
                raise ValueError(f"EMA checkpoint must be float32: {name}")
        for name, shadow in self.shadow.items():
            value = state["shadow"][name]
            if self.world_size > 1:
                start, end = self.slices[name]
                value = value.reshape(-1)[start:end]
            shadow.copy_(value)
        self.num_updates = state["num_updates"]

    @torch.no_grad()
    def model_state_dict(self, model: torch.nn.Module, state: dict) -> dict:
        """Export CPU inference weights without touching live DDP parameters or hooks."""
        if state["shadow"].keys() != self.shapes.keys():
            raise ValueError("EMA parameter names do not match the model.")
        parameters = dict(model.named_parameters())
        if parameters.keys() != self.shapes.keys():
            raise ValueError("Model parameter names do not match the EMA.")
        canonical_names = {id(param): name for name, param in parameters.items()}
        weights = {}
        for name, param in parameters.items():
            value = state["shadow"][name]
            if value.shape != param.shape or value.dtype != torch.float32:
                raise ValueError(f"Invalid EMA checkpoint tensor: {name}")
            weights[name] = value.detach().to(device="cpu", dtype=param.dtype)
        aliases = {name: canonical_names[id(param)] for name, param in model.named_parameters(remove_duplicate=False)}
        return {
            name: weights[aliases[name]] if name in aliases else value.detach().cpu()
            for name, value in model.state_dict().items()
        }
