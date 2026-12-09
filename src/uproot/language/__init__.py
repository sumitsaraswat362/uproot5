# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

"""
This module defines languages for expressions passed to
:ref:`uproot.behaviors.TBranch.HasBranches.arrays` (and similar).

The default is :doc:`uproot.language.python.PythonLanguage`.

All languages must be subclasses of :doc:`uproot.language.Language`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from collections.abc import Set as AbstractSet

    import uproot.behaviors.TBranch


class Language:
    """
    Abstract class for all languages, which are used to compute the expressions
    that are passed to :ref:`uproot.behaviors.TBranch.HasBranches.arrays` (and
    similar).

    The default is :doc:`uproot.language.python.PythonLanguage`.
    """

    if TYPE_CHECKING:

        def free_symbols(
            self,
            expression: str,
            keys: AbstractSet[str] | Iterable[str],
            aliases: Mapping[str, str],
            file_path: Any,
            object_path: str | None,
        ) -> list[str]: ...

        def compute_expressions(
            self,
            hasbranches: uproot.behaviors.TBranch.HasBranches,
            arrays: Mapping[str, Any],
            expression_context: list[tuple[str, dict[str, Any]]],
            keys: AbstractSet[str],
            aliases: Mapping[str, str],
            file_path: Any,
            object_path: str | None,
        ) -> dict[str, Any]: ...

        def getter_of(self, expression: str) -> str: ...
