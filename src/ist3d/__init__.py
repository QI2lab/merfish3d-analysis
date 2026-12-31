"""
ist3d: GPU-accelerated iterative spatial transcriptomics.

This package provides tools for processing 3D MERFISH data using GPU
acceleration.
"""

from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ist3d.datastore import istDatastore
    from ist3d.decode import istDecode
    from ist3d.preprocess import istPreprocess

__version__ = "0.16.0"
__author__ = "Douglas Shepherd"
__email__ = "douglas.shepherd@asu.edu"

__all__ = [
    "datastore",
    "decode",
    "decoding",
    "istDatastore",
    "istDecode",
    "istPreprocess",
    "preprocess",
    "storage",
    "utils",
    "viewer",
]


def __getattr__(name: str) -> ModuleType | type:
    """Load a public class or submodule on first access.

    Parameters
    ----------
    name : str
        Public package attribute.

    Returns
    -------
    types.ModuleType or type
        Requested class or submodule.
    """
    if name not in __all__:
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
    value: ModuleType | type
    if name == "istDatastore":
        from ist3d.datastore import istDatastore

        value = istDatastore
    elif name == "istDecode":
        from ist3d.decode import istDecode

        value = istDecode
    elif name == "istPreprocess":
        from ist3d.preprocess import istPreprocess

        value = istPreprocess
    else:
        value = import_module(f".{name}", __name__)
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
