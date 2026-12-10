"""Compatibility import path for staged validation evidence.

The module is an alias of :mod:`repository_manager.validation_evidence`: every name, public
or private, resolves to the same object through either path.
"""

import sys

from repository_manager import validation_evidence

sys.modules[__name__] = validation_evidence
