"""Compatibility package for imports written before the PerfRunbench rename.

New code should import ``perfrunbench``. The old package path remains available
for existing scripts; the console entry point also keeps its former name.
"""

from perfrunbench import __version__
from perfrunbench import __path__ as _package_path

__path__ = _package_path
