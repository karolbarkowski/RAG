from ragdemo.loaders import formats  # noqa: F401  (registers the built-ins)
from ragdemo.loaders.base import (
    Loader,
    load_directory,
    load_file,
    register,
    supported_extensions,
)

__all__ = ["Loader", "load_directory", "load_file", "register", "supported_extensions"]
