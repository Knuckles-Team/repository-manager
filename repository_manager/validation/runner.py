"""Compatibility import path for staged validation execution.

The module is an alias of :mod:`repository_manager.validation_runner`: every name, public
or private, resolves to the same object through either path.
"""

import sys

from repository_manager import validation_runner

sys.modules[__name__] = validation_runner
