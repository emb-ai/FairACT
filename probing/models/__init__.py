"""Activation adapters for the five VLA policies.

Every adapter exposes ``FAMILIES`` and ``extract(image, instruction)``. ``FAMILIES``
maps each captured activation family to the names of its leading axes (the last axis
is always the hidden dimension); ``extract`` returns a dict with one CPU tensor per
family, in the model's native dtype, plus the policy output under ``"action"``.
All hidden states are taken at the last sequence position.
"""

import importlib

ADAPTERS = ("magma", "spatialvla", "xiaomi", "groot", "internvla")


def load_adapter(name: str, **kwargs):
    if name not in ADAPTERS:
        raise ValueError(f"Unknown model {name!r}; choose from {ADAPTERS}")
    return importlib.import_module(f"{__name__}.{name}").Adapter(**kwargs)
