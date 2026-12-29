"""Require a CUDA device for every engine entry point."""

import jax


def cuda_device():
    device = jax.config.jax_default_device or jax.devices()[0]
    if isinstance(device, str):
        device = jax.devices(device)[0]
    if device.platform != "gpu" or "NVIDIA" not in device.device_kind:
        raise RuntimeError(f"SeerJAX requires NVIDIA CUDA. JAX selected {device}.")
    return device
