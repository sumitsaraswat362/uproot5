# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

"""
This module defines an :doc:`uproot.interpretation.Interpretation` and
temporary array for grouped data; usually applied to a ``TBranch`` that does
not contain data but has subbranches that do.
"""

from __future__ import annotations

__lazy_modules__ = {"awkward"}

from typing import TYPE_CHECKING, Any

import awkward

import uproot

if TYPE_CHECKING:
    from collections.abc import Mapping, MutableMapping

    import uproot.behaviors.TBranch
    import uproot.interpretation.library
    import uproot.models.TBasket
    import uproot.reading
    from uproot._typing import NDArrayAny


class AsGrouped(uproot.interpretation.Interpretation):
    """
    Args:
        branch (:doc:`uproot.behaviors.TBranch.TBranch`): The ``TBranch`` that
            represents the group.
        subbranches (dict of str \u2192 :doc:`uproot.behaviors.TBranch.TBranch`): Names
            and interpretations of the ``TBranches`` that actually contain data.
        typename (None or str): If None, construct a plausible C++ typename.
            Otherwise, take the suggestion as given.

    Interpretation for a group of arrays, usually because they are all
    subbranches of the same :doc:`uproot.behaviors.TBranch.TBranch`.

    Each :doc:`uproot.interpretation.library.Library` presents a group
    differently: :doc:`uproot.interpretation.library.NumPy` puts arrays
    in a dict, :doc:`uproot.interpretation.library.Awkward` makes an
    array of records, :doc:`uproot.interpretation.library.Pandas` makes
    a ``pandas.DataFrame``, etc.
    """

    def __init__(
        self,
        branch: uproot.behaviors.TBranch.TBranch,
        subbranches: Mapping[str, uproot.interpretation.Interpretation | None],
        typename: str | None = None,
    ) -> None:
        self._branch = branch
        self._subbranches = subbranches
        self._typename = typename

    @property
    def branch(self) -> uproot.behaviors.TBranch.TBranch:
        """
        The ``TBranch`` that represents the group.
        """
        return self._branch

    @property
    def subbranches(
        self,
    ) -> Mapping[str, uproot.interpretation.Interpretation | None]:
        """
        The ``TBranches`` that contain the actual data.
        """
        return self._subbranches

    def __repr__(self) -> str:
        return f"AsGroup({self._branch}, {self._subbranches})"

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, AsGrouped)
            and self._branch == other._branch
            and self._subbranches == other._subbranches
        )

    @property
    def cache_key(self) -> str:
        return "{}({},[{}])".format(
            type(self).__name__,
            self._branch.name,
            ",".join(
                f"{x!r}:{y.cache_key}"
                for x, y in self._subbranches.items()
                if y is not None
            ),
        )

    @property
    def typename(self) -> str:
        if self._typename is not None:
            return self._typename
        else:
            return "(group of {})".format(
                ", ".join(
                    f"{x}:{y.typename}"
                    for x, y in self._subbranches.items()
                    if y is not None
                )
            )

    def awkward_form(
        self,
        file: uproot.reading.ReadOnlyFile,
        context: MutableMapping[str, Any] | None = None,
        index_format: str = "i64",
        header: bool = False,
        tobject_header: bool = False,
        breadcrumbs: tuple[type[Any], ...] = (),
    ) -> Any:
        context = self._make_context(
            context, index_format, header, tobject_header, breadcrumbs
        )
        names = []
        fields = []
        for x, y in self._subbranches.items():
            if y is not None:
                names.append(x)
                fields.append(y.awkward_form(file, context))
        return awkward.forms.RecordForm(fields, names)

    def basket_array(
        self,
        data: NDArrayAny,
        byte_offsets: NDArrayAny | None,
        basket: uproot.models.TBasket.Model_TBasket,
        branch: uproot.behaviors.TBranch.TBranch,
        context: MutableMapping[str, Any],
        cursor_offset: int,
        library: uproot.interpretation.library.Library,
        options: MutableMapping[str, Any],
    ) -> Any:
        raise ValueError(
            """grouping branches like {} should not be read directly; instead read the subbranches:

    {}

in file {}
in object {}""".format(
                repr(self._branch.name),
                ", ".join(repr(x) for x in self._subbranches),
                self._branch.file.file_path,
                self._branch.object_path,
            )
        )

    def final_array(
        self,
        basket_arrays: dict[int, Any],
        entry_start: int,
        entry_stop: int,
        entry_offsets: list[int],
        library: uproot.interpretation.library.Library,
        branch: uproot.behaviors.TBranch.TBranch,
        options: MutableMapping[str, Any],
    ) -> Any:
        raise ValueError(
            """grouping branches like {} should not be read directly; instead read the subbranches:

    {}

in file {}
in object {}""".format(
                repr(self._branch.name),
                ", ".join(repr(x) for x in self._subbranches),
                self._branch.file.file_path,
                self._branch.object_path,
            )
        )
