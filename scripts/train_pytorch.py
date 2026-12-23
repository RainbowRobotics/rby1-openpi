"""
PyTorch training entrypoint for PI0/PI05 with multi-GPU and multi-node (DDP) support.
This script mirrors the behavior of the JAX trainer (`scripts/train.py`) but runs
entirely in PyTorch using the `PI0Pytorch` model and your existing config/data
pipeline from `src/openpi/training/config.py` and `src/openpi/training/data_loader.py`.

Usage
Single GPU:
  python scripts/train_pytorch.py <config_name> --exp_name <run_name> --save_interval <interval>
  Example:
  python scripts/train_pytorch.py debug --exp_name pytorch_ddp_test
  python scripts/train_pytorch.py debug --exp_name pytorch_ddp_test --resume  # Resume from latest checkpoint
Multi-GPU (single node):
  torchrun --standalone --nnodes=1 --nproc_per_node=<num_gpus> scripts/train_pytorch.py <config_name> --exp_name <run_name>
  Example:
  torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_ddp_test --pytorch-weight-path <fp32_base_dir>
  torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_ddp_test --resume
Multi-Node Training:
	torchrun \
    --nnodes=<num_nodes> --nproc_per_node=<gpus_per_node> --node_rank=<rank_of_node> \
    --master_addr=<master_ip> --master_port=<port> \
    scripts/train_pytorch.py <config_name> --exp_name=<run_name> --save_interval <interval>

"""

import dataclasses
import gc
import json
import logging
import os
import platform
import random
import shutil
import time

import jax
import numpy as np
import safetensors.torch
import torch
import torch.distributed as dist
import torch.nn.parallel
import tqdm
import wandb

import openpi.models.pi0_config
import openpi.models_pytorch.pi0_pytorch
import openpi.shared.normalize as _normalize
import openpi.training.config as _config
import openpi.training.data_loader as _data
from openpi.training.ema import ExponentialMovingAverage
import openpi.training.weight_loaders as _weight_loaders


def init_logging():
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    else:
        logger.handlers[0].setFormatter(formatter)


def init_wandb(config: _config.TrainConfig, *, resuming: bool, enabled: bool = True):
    """Initialize wandb logging."""
    if not enabled:
        wandb.init(mode="disabled")
        return

    ckpt_dir = config.checkpoint_dir
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist.")

    if resuming:
        run_id = (ckpt_dir / "wandb_id.txt").read_text().strip()
        wandb.init(id=run_id, resume="must", project=config.project_name)
    else:
        wandb.init(
            name=config.exp_name,
            config=dataclasses.asdict(config),
            project=config.project_name,
        )
        (ckpt_dir / "wandb_id.txt").write_text(wandb.run.id)


def setup_ddp():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    use_ddp = world_size > 1
    if use_ddp and not torch.distributed.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        torch.distributed.init_process_group(backend=backend, init_method="env://")

    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    return use_ddp, local_rank, device


def cleanup_ddp():
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def set_seed(seed: int, local_rank: int):
    torch.manual_seed(seed + local_rank)
    np.random.seed(seed + local_rank)
    random.seed(seed + local_rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + local_rank)


def prepare_checkpoint_directory(config, is_main):
    """Let rank zero prepare the experiment and share any failure before training starts."""
    distributed = dist.is_initialized() and dist.get_world_size() > 1
    resuming = False
    error = None
    if is_main:
        try:
            directory = config.checkpoint_dir
            if config.resume:
                if not directory.is_dir():
                    raise FileNotFoundError(f"Experiment checkpoint directory {directory} does not exist for resume")
                latest_step = get_latest_checkpoint_step(directory)
                if latest_step is None:
                    raise FileNotFoundError(f"No valid checkpoints found in {directory} for resume")
                resuming = True
                logging.info(f"Resuming from {directory} at step {latest_step}")
            else:
                if directory.exists():
                    if not config.overwrite:
                        raise FileExistsError(
                            f"Checkpoint directory {directory} already exists. Use --overwrite or --resume "
                            "to indicate how to handle it."
                        )
                    shutil.rmtree(directory)
                    logging.info(f"Overwriting checkpoint directory: {directory}")
                # Reject another writer creating the experiment after the existence check.
                directory.mkdir(parents=True, exist_ok=False)
                logging.info(f"Created experiment checkpoint directory: {directory}")
        except Exception as exc:
            if not distributed:
                raise
            error = f"{type(exc).__name__}: {exc}"
    if distributed:
        result = [(resuming, error)]
        dist.broadcast_object_list(result, src=0)
        resuming, error = result[0]
        if error is not None:
            raise RuntimeError(f"Checkpoint directory preparation failed on rank zero: {error}")
    return resuming


def capture_rng_state():
    """Capture this rank's training RNGs in a weights_only-compatible representation."""
    generator, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        "numpy": (generator, keys.tolist(), position, has_gauss, cached_gaussian),
        "python": random.getstate(),
    }


def gather_rng_states():
    local_state = capture_rng_state()
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return [local_state]
    states = [None] * dist.get_world_size()
    dist.all_gather_object(states, local_state)
    return states


def restore_rng_state(checkpoint_dir, device):
    """Restore this rank's RNGs; old checkpoints and topology changes remain resumable."""
    path = checkpoint_dir / "rng.pt"
    if not path.exists():
        logging.warning("Checkpoint has no RNG state; resumed training will not reproduce uninterrupted training.")
        return
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("version") != 1:
        raise ValueError("Unsupported checkpoint RNG state version.")
    states = saved["rank_states"]
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    if len(states) != world_size:
        logging.warning(
            f"RNG checkpoint world size changed from {len(states)} to {world_size}; keeping the newly seeded RNGs. "
            "Resumed training will not reproduce uninterrupted training."
        )
        return
    state = states[rank]
    torch.set_rng_state(state["torch_cpu"])
    generator, keys, position, has_gauss, cached_gaussian = state["numpy"]
    np.random.set_state((generator, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gaussian))
    random.setstate(state["python"])
    device = torch.device(device)
    if state["torch_cuda"] is not None and device.type == "cuda":
        torch.cuda.set_rng_state(state["torch_cuda"], device=device)
    elif (state["torch_cuda"] is not None) != (device.type == "cuda"):
        logging.warning(
            "RNG checkpoint device type changed; resumed training will not reproduce uninterrupted training."
        )


def build_datasets(config: _config.TrainConfig):
    # Use the unified data loader with PyTorch framework
    data_loader = _data.create_data_loader(config, framework="pytorch", shuffle=True)
    return data_loader, data_loader.data_config()


def get_model_state_dict(model):
    """Get state dict from model, handling DDP wrapper."""
    return (
        model.module.state_dict()
        if isinstance(model, torch.nn.parallel.DistributedDataParallel)
        else model.state_dict()
    )


def get_model_parameters(model):
    """Get parameters from model, handling DDP wrapper."""
    return (
        model.module.parameters()
        if isinstance(model, torch.nn.parallel.DistributedDataParallel)
        else model.parameters()
    )


def validate_fp32_initial_weights(model_path):
    """Reject already-rounded initialization when matching JAX FP32 training."""
    with safetensors.safe_open(model_path, framework="pt", device="cpu") as checkpoint:
        keys = checkpoint.keys()
        rounded = [key for key in keys if checkpoint.get_slice(key).get_dtype() in ("BF16", "F16")]
    if rounded:
        raise ValueError(
            f"Training initialization contains {len(rounded)} low-precision tensors. "
            "Re-convert the original JAX base checkpoint with --precision float32; "
            "casting an existing BF16 checkpoint to FP32 cannot recover its precision."
        )


def save_checkpoint(model, optimizer, global_step, config, is_main, data_config, ema=None):
    """Collect EMA shards, then save on rank zero and propagate writer failures."""
    should_save = (global_step > 0 and global_step % config.save_interval == 0) or global_step == config.num_train_steps
    if not should_save:
        return
    distributed = dist.is_initialized() and dist.get_world_size() > 1
    if not distributed and not is_main:
        return
    rng_states = gather_rng_states()
    ema_state = ema.gather_state_dict() if ema is not None else None
    error = None
    try:
        _save_checkpoint_on_main(
            model,
            optimizer,
            global_step,
            config,
            is_main,
            data_config,
            ema=ema,
            ema_state=ema_state,
            rng_states=rng_states,
        )
    except Exception as exc:
        if not distributed:
            raise
        error = f"{type(exc).__name__}: {exc}"
    if distributed:
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, error)
        if any(item is not None for item in errors):
            raise RuntimeError(f"Checkpoint save failed across ranks: {errors}")


class _StateDictSnapshot(torch.nn.Module):
    """Let safetensors preserve tied-weight metadata without swapping live parameters."""

    def __init__(self, state):
        super().__init__()
        self._checkpoint_state = state

    def state_dict(self, *args, **kwargs):
        return self._checkpoint_state.copy()


def _save_checkpoint_on_main(
    model, optimizer, global_step, config, is_main, data_config, *, rng_states, ema=None, ema_state=None
):
    """Save a checkpoint with model state, optimizer state, and metadata."""
    if not is_main:
        return

    # Only save if it's time to save or if it's the final step
    if (global_step % config.save_interval == 0 and global_step > 0) or global_step == config.num_train_steps:
        # Create temporary directory for atomic checkpoint saving
        final_ckpt_dir = config.checkpoint_dir / f"{global_step}"
        tmp_ckpt_dir = config.checkpoint_dir / f"tmp_{global_step}"

        # Remove any existing temp directory and create new one
        if tmp_ckpt_dir.exists():
            shutil.rmtree(tmp_ckpt_dir)
        tmp_ckpt_dir.mkdir(parents=True, exist_ok=True)

        # Save model state using safetensors (handle shared tensors)
        model_to_save = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
        if ema is None:
            safetensors.torch.save_model(model_to_save, tmp_ckpt_dir / "model.safetensors")
        else:
            safetensors.torch.save_model(model_to_save, tmp_ckpt_dir / "training_model.safetensors")
            snapshot = _StateDictSnapshot(ema.model_state_dict(model_to_save, ema_state))
            safetensors.torch.save_model(snapshot, tmp_ckpt_dir / "model.safetensors")
            del snapshot
            torch.save(ema_state, tmp_ckpt_dir / "ema.pt")

        # Save optimizer state using PyTorch format
        torch.save(optimizer.state_dict(), tmp_ckpt_dir / "optimizer.pt")

        # Save training metadata (avoid saving full config to prevent JAX/Flax compatibility issues)
        metadata = {
            "global_step": global_step,
            "config": dataclasses.asdict(config),
            "timestamp": time.time(),
            "inference_weights": "ema" if ema is not None else "raw",
            "parameter_precision": "float32",
            "compute_precision": config.pytorch_training_precision,
            "ema_decay": ema.decay if ema is not None else None,
            "ema_storage": "ddp_sharded" if ema is not None and ema.world_size > 1 else "unsharded",
        }
        torch.save(metadata, tmp_ckpt_dir / "metadata.pt")
        torch.save({"version": 1, "rank_states": rng_states}, tmp_ckpt_dir / "rng.pt")

        checkpoint_config = {
            "action_dim": config.model.action_dim,
            "action_horizon": config.model.action_horizon,
            "paligemma_variant": config.model.paligemma_variant,
            "action_expert_variant": config.model.action_expert_variant,
            "precision": "float32",
        }
        with (tmp_ckpt_dir / "config.json").open("w") as file:
            json.dump(checkpoint_config, file, indent=2)

        # save norm stats
        norm_stats = data_config.norm_stats
        if norm_stats is not None and data_config.asset_id is not None:
            _normalize.save(tmp_ckpt_dir / "assets" / data_config.asset_id, norm_stats)

        # Atomically move temp directory to final location
        if final_ckpt_dir.exists():
            shutil.rmtree(final_ckpt_dir)
        tmp_ckpt_dir.rename(final_ckpt_dir)

        # Prune only after the new checkpoint is complete; preserve periodic snapshots.
        checkpoints = sorted(
            (
                path
                for path in config.checkpoint_dir.iterdir()
                if path.name.isdigit() and not path.is_symlink() and path.is_dir()
            ),
            key=lambda path: int(path.name),
        )
        for checkpoint in checkpoints[:-4]:
            if config.keep_period is not None and int(checkpoint.name) % config.keep_period == 0:
                continue
            shutil.rmtree(checkpoint)
            logging.info(f"Removed old checkpoint: {checkpoint}")

        logging.info(f"Saved checkpoint at step {global_step} -> {final_ckpt_dir}")

        # Log checkpoint to wandb
        if config.wandb_enabled:
            wandb.log({"checkpoint_step": global_step}, step=global_step)


def wrap_ddp(model, device):
    # Static-graph DDP defers bucket views until the first backward completes.
    # On resume, resident Adam/EMA state leaves too little room for separate grads.
    return torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=[device.index] if device.type == "cuda" else None,
        find_unused_parameters=True,
        gradient_as_bucket_view=True,
        static_graph=False,
    )


def load_checkpoint(model, optimizer, checkpoint_dir, device, ema=None, *, expected_ema_decay=None):
    """Load the latest checkpoint and return the global step."""
    checkpoint_steps = [
        int(d.name)
        for d in checkpoint_dir.iterdir()
        if d.is_dir() and d.name.isdigit() and not d.name.startswith("tmp_")
    ]

    if not checkpoint_steps:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")

    latest_step = max(checkpoint_steps)
    ckpt_dir = checkpoint_dir / f"{latest_step}"

    # Clear memory before loading checkpoints
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "before_loading_checkpoint")

    try:
        metadata = torch.load(ckpt_dir / "metadata.pt", map_location="cpu", weights_only=False)
        has_ema = metadata.get("inference_weights", "raw") == "ema"
        expected_ema_decay = ema.decay if ema is not None else expected_ema_decay
        if expected_ema_decay is not None:
            if not has_ema:
                raise ValueError(
                    "Checkpoint has no EMA history. Resume with --ema-decay None to continue the legacy run, "
                    "or start a new experiment with FP32 base weights and EMA enabled."
                )
            if metadata.get("ema_decay") != expected_ema_decay:
                raise ValueError("EMA decay changed on resume.")
        # Load model state with error handling
        logging.info("Loading model state...")
        safetensors_path = ckpt_dir / ("training_model.safetensors" if has_ema else "model.safetensors")

        if safetensors_path.exists():
            model_to_load = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
            safetensors.torch.load_model(model_to_load, safetensors_path, device=str(device))
            logging.info("Loaded model state from safetensors format")
        else:
            raise FileNotFoundError(f"No model checkpoint found at {ckpt_dir}")

        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "after_loading_model")

        # Load optimizer state with error handling
        logging.info("Loading optimizer state...")
        optimizer_path = ckpt_dir / "optimizer.pt"

        if optimizer_path.exists():
            optimizer_state_dict = torch.load(optimizer_path, map_location=device, weights_only=False)
            logging.info("Loaded optimizer state from pt format")
        else:
            raise FileNotFoundError(f"No optimizer checkpoint found at {ckpt_dir}")

        optimizer.load_state_dict(optimizer_state_dict)
        del optimizer_state_dict
        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "after_loading_optimizer")

        global_step = metadata.get("global_step", latest_step)
        if ema is not None:
            # Every rank reads only its shard's pages instead of materializing N full CPU copies.
            ema_state = torch.load(ckpt_dir / "ema.pt", map_location="cpu", weights_only=True, mmap=True)
            ema.load_state_dict(ema_state)
            del ema_state
            if ema.num_updates != global_step:
                raise ValueError("EMA update count does not match the checkpoint step.")
        del metadata
        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "after_loading_metadata")

        restore_rng_state(ckpt_dir, device)
        logging.info(f"Successfully loaded all checkpoint components from step {latest_step}")
        return global_step

    except RuntimeError as e:
        if "out of memory" in str(e):
            # Clear memory and provide detailed error message
            torch.cuda.empty_cache()
            gc.collect()
            logging.error(f"Out of memory error while loading checkpoint: {e!s}")
            log_memory_usage(device, latest_step, "after_oom_error")
            raise RuntimeError(
                "Out of memory while loading checkpoint. Try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
            ) from e
        raise


def get_latest_checkpoint_step(checkpoint_dir):
    """Get the latest checkpoint step number from a checkpoint directory."""
    checkpoint_steps = [
        int(d.name)
        for d in checkpoint_dir.iterdir()
        if d.is_dir() and d.name.isdigit() and not d.name.startswith("tmp_")
    ]
    return max(checkpoint_steps) if checkpoint_steps else None


def log_memory_usage(device, step, phase="unknown"):
    """Log detailed memory usage information."""
    if not torch.cuda.is_available():
        return

    memory_allocated = torch.cuda.memory_allocated(device) / 1e9
    memory_reserved = torch.cuda.memory_reserved(device) / 1e9
    memory_free = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    memory_free = memory_free / 1e9

    # Get more detailed memory info
    memory_stats = torch.cuda.memory_stats(device)
    max_memory_allocated = memory_stats.get("allocated_bytes.all.peak", 0) / 1e9
    max_memory_reserved = memory_stats.get("reserved_bytes.all.peak", 0) / 1e9

    # Get DDP info if available
    ddp_info = ""
    if dist.is_initialized():
        ddp_info = f" | DDP: rank={dist.get_rank()}, world_size={dist.get_world_size()}"

    logging.info(
        f"Step {step} ({phase}): GPU memory - allocated: {memory_allocated:.2f}GB, reserved: {memory_reserved:.2f}GB, free: {memory_free:.2f}GB, peak_allocated: {max_memory_allocated:.2f}GB, peak_reserved: {max_memory_reserved:.2f}GB{ddp_info}"
    )


def train_loop(config: _config.TrainConfig):
    # JAX only prepares host data here; on GPU every rank would open a CUDA context on every device.
    jax.config.update("jax_platforms", "cpu")
    if config.batch_size <= 0 or config.save_interval <= 0 or config.num_train_steps <= 0:
        raise ValueError("batch_size, save_interval and num_train_steps must be positive.")
    # Validate before starting DDP workers or loading the dataset.
    if (
        not config.resume
        and config.pytorch_weight_path is None
        and not isinstance(config.weight_loader, _weight_loaders.NoOpWeightLoader)
    ):
        raise ValueError(
            "This pretrained configuration requires --pytorch-weight-path pointing to an FP32 conversion. "
            "The JAX weight_loader is not used by the native PyTorch trainer."
        )
    if config.pytorch_weight_path is not None and not config.resume:
        validate_fp32_initial_weights(os.path.join(config.pytorch_weight_path, "model.safetensors"))
    use_ddp, local_rank, device = setup_ddp()
    is_main = (not use_ddp) or (dist.get_rank() == 0)
    # Check before --overwrite can delete an existing experiment.
    world_size = dist.get_world_size() if use_ddp else 1
    if config.batch_size % world_size:
        raise ValueError(f"Global batch size {config.batch_size} must be divisible by world size {world_size}.")
    resuming = prepare_checkpoint_directory(config, is_main)
    set_seed(config.seed, local_rank)

    # Initialize wandb (only on main process)
    if is_main:
        init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)

    # Build data loader using the unified data loader
    # Calculate effective batch size per GPU for DDP
    # For N GPUs, each GPU should get batch_size/N samples, so total across all GPUs is batch_size
    effective_batch_size = config.batch_size // world_size
    logging.info(
        f"Using batch size per GPU: {effective_batch_size} (total batch size across {world_size} GPUs: {config.batch_size})"
    )

    # Pass the original batch size to data loader - it will handle DDP splitting internally
    loader, data_config = build_datasets(config)

    # Log sample images to wandb on first batch
    if is_main and config.wandb_enabled and not resuming:
        # Create a separate data loader for sample batch to avoid consuming the main loader
        sample_data_loader = _data.create_data_loader(config, framework="pytorch", shuffle=False)
        sample_batch = next(iter(sample_data_loader))
        # Convert observation and actions to torch tensors
        observation, actions = sample_batch
        sample_batch = observation.to_dict()
        sample_batch["actions"] = actions

        # Create sample images for wandb
        images_to_log = []
        # Get batch size from the first image tensor
        batch_size = next(iter(sample_batch["image"].values())).shape[0]
        for i in range(min(5, batch_size)):
            # Concatenate all camera views horizontally for this batch item
            # Convert from NCHW to NHWC format for wandb
            img_concatenated = torch.cat([img[i].permute(1, 2, 0) for img in sample_batch["image"].values()], axis=1)
            img_concatenated = img_concatenated.cpu().numpy()
            images_to_log.append(wandb.Image(img_concatenated))

        wandb.log({"camera_views": images_to_log}, step=0)

        # Clear sample batch from memory aggressively
        del sample_batch, observation, actions, images_to_log, img_concatenated
        del sample_data_loader  # Also delete the sample data loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logging.info("Cleared sample batch and data loader from memory")

    # Build model
    if not isinstance(config.model, openpi.models.pi0_config.Pi0Config):
        # Convert dataclass to Pi0Config if needed
        model_cfg = openpi.models.pi0_config.Pi0Config(
            dtype="float32",
            action_dim=config.model.action_dim,
            action_horizon=config.model.action_horizon,
            max_token_len=config.model.max_token_len,
            paligemma_variant=getattr(config.model, "paligemma_variant", "gemma_2b"),
            action_expert_variant=getattr(config.model, "action_expert_variant", "gemma_300m"),
            pi05=getattr(config.model, "pi05", False),
        )
    else:
        model_cfg = dataclasses.replace(config.model, dtype="float32")

    model = openpi.models_pytorch.pi0_pytorch.PI0Pytorch(model_cfg).to(device)
    model.set_training_compute_dtype(config.pytorch_training_precision)

    if hasattr(model, "gradient_checkpointing_enable"):
        enable_gradient_checkpointing = True
        model.gradient_checkpointing_enable()
        logging.info("Enabled gradient checkpointing for memory optimization")
    else:
        enable_gradient_checkpointing = False
        logging.info("Gradient checkpointing is not supported for this model")

    # Log initial memory usage after model creation
    if is_main and torch.cuda.is_available():
        log_memory_usage(device, 0, "after_model_creation")

    # Enable memory optimizations for large-scale training
    if world_size >= 8:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        logging.info("Enabled memory optimizations for 8+ GPU training")

    if use_ddp:
        model = wrap_ddp(model, device)

    # Load weights from weight_loader if specified (for fine-tuning)
    if config.pytorch_weight_path is not None and not resuming:
        logging.info(f"Loading weights from: {config.pytorch_weight_path}")

        model_path = os.path.join(config.pytorch_weight_path, "model.safetensors")
        safetensors.torch.load_model(
            (model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model), model_path
        )
        logging.info(f"Loaded PyTorch weights from {config.pytorch_weight_path}")

    # Optimizer + learning rate schedule from config
    warmup_steps = config.lr_schedule.warmup_steps
    peak_lr = config.lr_schedule.peak_lr
    decay_steps = config.lr_schedule.decay_steps
    end_lr = config.lr_schedule.decay_lr

    # Create optimizer with config parameters
    optim = torch.optim.AdamW(
        model.parameters(),
        lr=peak_lr,
        betas=(config.optimizer.b1, config.optimizer.b2),
        eps=config.optimizer.eps,
        weight_decay=config.optimizer.weight_decay,
    )

    model_without_ddp = model.module if use_ddp else model
    # Each synchronized DDP replica updates a disjoint FP32 slice of the EMA.
    ema = (
        ExponentialMovingAverage(
            model_without_ddp, config.ema_decay, rank=dist.get_rank() if use_ddp else 0, world_size=world_size
        )
        if config.ema_decay is not None
        else None
    )
    if ema is not None:
        logging.info(
            "EMA storage: rank=%d/%d, local=%.3f GiB, total=%.3f GiB; checkpoints gathered on CPU",
            ema.rank,
            ema.world_size,
            sum(value.numel() * value.element_size() for value in ema.shadow.values()) / 2**30,
            ema.total_numel * 4 / 2**30,
        )

    # Load checkpoint if resuming
    global_step = 0
    if resuming:
        restore_error = None
        try:
            global_step = load_checkpoint(
                model, optim, config.checkpoint_dir, device, ema=ema, expected_ema_decay=config.ema_decay
            )
        except Exception as exc:
            if not use_ddp:
                raise
            restore_error = f"{type(exc).__name__}: {exc}"
        if use_ddp:
            # A restore failure on any rank must not leave peers entering backward.
            errors = [None] * world_size
            dist.all_gather_object(errors, restore_error)
            if any(error is not None for error in errors):
                raise RuntimeError(f"Checkpoint restore failed across ranks: {errors}")
        logging.info(f"Resumed training from step {global_step}")
        # Continue the sampler order where the checkpointed run stopped instead of replaying epoch 0.
        loader.skip_batches(global_step)

    def lr_schedule(step: int):
        if step < warmup_steps:
            # Match JAX behavior: start from peak_lr / (warmup_steps + 1)
            init_lr = peak_lr / (warmup_steps + 1)
            return init_lr + (peak_lr - init_lr) * step / warmup_steps
        # cosine decay
        progress = min(1.0, (step - warmup_steps) / max(1, decay_steps - warmup_steps))
        cos = 0.5 * (1 + np.cos(np.pi * progress))
        return end_lr + (peak_lr - end_lr) * cos

    model.train()
    start_time = time.time()
    infos = []  # Collect stats over log interval
    if is_main:
        logging.info(
            f"Running on: {platform.node()} | world_size={torch.distributed.get_world_size() if use_ddp else 1}"
        )
        logging.info(
            f"Training config: batch_size={config.batch_size}, effective_batch_size={effective_batch_size}, num_train_steps={config.num_train_steps}"
        )
        logging.info(f"Memory optimizations: gradient_checkpointing={enable_gradient_checkpointing}")
        logging.info(
            f"LR schedule: warmup={warmup_steps}, peak_lr={peak_lr:.2e}, decay_steps={decay_steps}, end_lr={end_lr:.2e}"
        )
        logging.info(
            f"Optimizer: {type(config.optimizer).__name__}, weight_decay={config.optimizer.weight_decay}, clip_norm={config.optimizer.clip_gradient_norm}"
        )
        logging.info("EMA decay: %s (inference checkpoints use EMA when enabled)", config.ema_decay)
        logging.info(
            "Training parameter/optimizer precision: float32; compute precision: %s", config.pytorch_training_precision
        )

    # Training loop - iterate until we reach num_train_steps
    pbar = (
        tqdm.tqdm(total=config.num_train_steps, initial=global_step, desc="Training", disable=not is_main)
        if is_main
        else None
    )

    while global_step < config.num_train_steps:
        for observation, actions in loader:
            # Check if we've reached the target number of steps
            if global_step >= config.num_train_steps:
                break

            # The unified data loader returns (observation, actions) tuple
            observation = jax.tree.map(lambda x: x.to(device), observation)  # noqa: PLW2901
            actions = actions.to(torch.float32)  # noqa: PLW2901
            actions = actions.to(device)  # noqa: PLW2901

            # Update LR
            for pg in optim.param_groups:
                pg["lr"] = lr_schedule(global_step)

            # Forward pass
            losses = model(observation, actions)
            # Ensure losses is a tensor and handle different return types
            if isinstance(losses, list | tuple):
                losses = torch.stack(losses)
            elif not isinstance(losses, torch.Tensor):
                losses = torch.tensor(losses, device=device, dtype=torch.float32)

            loss = losses.mean()

            # Backward pass
            loss.backward()

            # Log memory usage after backward pass
            if global_step < 5 and is_main and torch.cuda.is_available():
                log_memory_usage(device, global_step, "after_backward")

            # Gradient clipping
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.optimizer.clip_gradient_norm)

            # Optimizer step
            optim.step()
            if ema is not None:
                ema.update(model_without_ddp)
            optim.zero_grad(set_to_none=True)

            # Clear gradients more aggressively
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.detach_()
                    param.grad = None

            # Collect stats
            if is_main:
                infos.append(
                    {
                        "loss": loss.item(),
                        "learning_rate": optim.param_groups[0]["lr"],
                        "grad_norm": float(grad_norm) if isinstance(grad_norm, torch.Tensor) else grad_norm,
                    }
                )

            if is_main and (global_step % config.log_interval == 0):
                elapsed = time.time() - start_time

                # Average stats over log interval
                avg_loss = sum(info["loss"] for info in infos) / len(infos)
                avg_lr = sum(info["learning_rate"] for info in infos) / len(infos)

                avg_grad_norm = None
                if any("grad_norm" in info for info in infos):
                    vals = [
                        info["grad_norm"] for info in infos if "grad_norm" in info and info["grad_norm"] is not None
                    ]
                    if len(vals) > 0:
                        avg_grad_norm = sum(vals) / len(vals)
                logging.info(
                    f"step={global_step} loss={avg_loss:.4f} lr={avg_lr:.2e} grad_norm={avg_grad_norm:.2f} time={elapsed:.1f}s"
                    if avg_grad_norm is not None
                    else f"step={global_step} loss={avg_loss:.4f} lr={avg_lr:.2e} time={elapsed:.1f}s"
                )

                # Log to wandb
                if config.wandb_enabled and len(infos) > 0:
                    log_payload = {
                        "loss": avg_loss,
                        "learning_rate": avg_lr,
                        "step": global_step,
                        "time_per_step": elapsed / config.log_interval,
                    }
                    if avg_grad_norm is not None:
                        log_payload["grad_norm"] = avg_grad_norm
                    wandb.log(log_payload, step=global_step)

                start_time = time.time()
                infos = []  # Reset stats collection

            global_step += 1
            # Save checkpoint using the new mechanism
            save_checkpoint(model, optim, global_step, config, is_main, data_config, ema=ema)

            # Update progress bar
            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix(
                    {"loss": f"{loss.item():.4f}", "lr": f"{optim.param_groups[0]['lr']:.2e}", "step": global_step}
                )

    # Close progress bar
    if pbar is not None:
        pbar.close()

    # Finish wandb run
    if is_main and config.wandb_enabled:
        wandb.finish()

    cleanup_ddp()


def set_process_environment() -> None:
    """Environment defaults that must be in place before the first CUDA allocation and before NCCL starts.

    The CUDA caching allocator reads PYTORCH_CUDA_ALLOC_CONF once, at its first allocation; without
    expandable segments, fragmentation causes OOMs well below the batch size that otherwise fits.
    Writing the environment after init_process_group races the NCCL heartbeat thread's getenv (SIGSEGV),
    so nothing may set environment variables once DDP is up. Values given by the caller win.
    """
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TORCH_DISTRIBUTED_DEBUG", "INFO")


def main():
    set_process_environment()
    init_logging()
    config = _config.cli()
    train_loop(config)


if __name__ == "__main__":
    main()
