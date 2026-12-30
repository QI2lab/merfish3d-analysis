"""
ist3d: GPU-accelerated iterative spatial transcriptomics.

This package provides tools for processing 3D MERFISH data using GPU
acceleration.
"""

from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ist3d.qi2labDataStore import qi2labDataStore as istDatastore

__version__ = "0.16.0"
__author__ = "Douglas Shepherd"
__email__ = "douglas.shepherd@asu.edu"

__all__ = [
    "DataRegistration",
    "PixelDecoder",
    "decoding",
    "istDatastore",
    "storage",
    "utils",
    "viewer",
]


def __getattr__(name: str) -> ModuleType | type:
    """Load the datastore class or a public submodule on first access.

    Parameters
    ----------
    name : str
        Public package attribute.

    Returns
    -------
    types.ModuleType or type
        Requested submodule or datastore class.
    """
    if name not in __all__:
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
    value: ModuleType | type
    if name == "istDatastore":
        from ist3d.qi2labDataStore import qi2labDataStore as istDatastore

        value = istDatastore
    else:
        try:
            value = import_module(f".{name}", __name__)
        except Exception as error:
            raise ImportError(
                f"Optional submodule '{__name__}.{name}' could not be imported; "
                "it may require environment-specific dependencies."
            ) from error
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List package attributes, including lazy exports.

    Returns
    -------
    names : list[str]
        Names available on the package.
    """
    return sorted(set(globals()) | set(__all__))
