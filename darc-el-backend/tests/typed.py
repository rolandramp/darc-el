"""What lets ty follow the tests; none of it changes what a test does."""

from __future__ import annotations

import unittest
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    ContractCase = unittest.TestCase
else:
    # The base of a contract mixin: tests that only the classes combining the mixin with a real
    # TestCase run. As a TestCase itself, the mixin would be collected and run without a store.
    ContractCase = object


def present[T](value: T | None) -> T:
    """`value`, where the test relies on it not being None."""
    assert value is not None
    return value
