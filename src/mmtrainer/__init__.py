"""Training Code v2 public API.

Importing this package intentionally does not import torch or any model runtime.
"""

from importlib import import_module

from mmtrainer.version import __version__

_LAZY_EXPORTS = {
    "RegistrySet": ("mmtrainer.registry", "RegistrySet"),
    "RunSpec": ("mmtrainer.config", "RunSpec"),
    "build_builtin_registries": ("mmtrainer.registry", "build_builtin_registries"),
    "load_run_spec": ("mmtrainer.config", "load_run_spec"),
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        return getattr(import_module(module_name), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "RegistrySet",
    "RunSpec",
    "__version__",
    "build_builtin_registries",
    "load_run_spec",
]
