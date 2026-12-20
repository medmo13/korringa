"""Optional NeXus/HDF5 and NOMAD Metainfo I/O helpers for `korringa`.

Runtime invariant: importing `korringa.io` stays strictly stdlib + NumPy only.
Optional packages (`h5py`, `urllib`, etc.) are imported lazily inside functions.
"""

from __future__ import annotations

from .hdf5 import (
    HDF5_SCHEMA_VERSION,
    is_hdf5_available,
    load_result_hdf5,
    save_result_hdf5,
)
from .nomad import (
    DEFAULT_SCHEMA_REF,
    NOMAD_PROD_API,
    NOMAD_SCHEMA_FILENAME,
    NOMAD_SCHEMA_VERSION,
    NOMAD_TEST_API,
    KorringaNomadParser,
    build_nomad_archive,
    bundle_nomad_zip,
    generate_nomad_schema_yaml,
    upload_nomad_bundle,
)

__all__ = [
    "DEFAULT_SCHEMA_REF",
    "HDF5_SCHEMA_VERSION",
    "NOMAD_PROD_API",
    "NOMAD_SCHEMA_FILENAME",
    "NOMAD_SCHEMA_VERSION",
    "NOMAD_TEST_API",
    "KorringaNomadParser",
    "build_nomad_archive",
    "bundle_nomad_zip",
    "generate_nomad_schema_yaml",
    "is_hdf5_available",
    "load_result_hdf5",
    "save_result_hdf5",
    "upload_nomad_bundle",
]
