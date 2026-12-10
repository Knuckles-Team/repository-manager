"""Compatibility import path for staged validation policy.

The module is an alias of :mod:`repository_manager.validation_policy`: every name, public
or private, resolves to the same object through either path.
"""

import sys

from repository_manager import validation_policy

sys.modules[__name__] = validation_policy
