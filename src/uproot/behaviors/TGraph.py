# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

"""
This module defines the behaviors of ``TGraph``.
"""

from __future__ import annotations

__lazy_modules__ = {"numpy"}

from typing import TYPE_CHECKING, Any, Literal, overload

import numpy

if TYPE_CHECKING:
    from uproot._typing import NDArrayAny


class TGraph:
    """
    Behaviors for TGraph: return values as a NumPy array
    """

    # This is really just the `values` portion of TGraphAsymmErrors

    if TYPE_CHECKING:

        def member(
            self, name: str, all: bool = False, none_if_missing: bool = False
        ) -> Any: ...

    def _normalize_array(self, key: str) -> NDArrayAny:
        values = self.member(key)
        return numpy.asarray(values, dtype=values.dtype.newbyteorder("="))

    @overload
    def values(self, axis: Literal[0, -2, "x", 1, -1, "y"]) -> NDArrayAny: ...

    @overload
    def values(
        self, axis: Literal["both"] = "both"
    ) -> tuple[NDArrayAny, NDArrayAny]: ...

    @overload
    def values(
        self, axis: int | str = "both"
    ) -> NDArrayAny | tuple[NDArrayAny, NDArrayAny]: ...

    def values(
        self, axis: int | str = "both"
    ) -> NDArrayAny | tuple[NDArrayAny, NDArrayAny]:
        """
        Args:
            axis (int or str): If ``0``, ``-2``, or ``"x"``, get the *x* axis.
                If ``1``, ``-1``, or ``"y"``, get the *y* axis. If ``"both"``,
                get ``"x"`` and ``"y"`` axes as a 2-tuple.

        Returns the values of all points in the scatter plot, either as a
        1-dimensional NumPy array (if ``axis`` selects only one) or as a 2-tuple
        (if ``axis="both"``).
        """
        if axis in [0, -2, "x"]:
            return self._normalize_array("fX")
        elif axis in [1, -1, "y"]:
            return self._normalize_array("fY")
        elif axis == "both":
            return (self.values("x"), self.values("y"))
        else:
            raise ValueError(
                "axis must be 0 (-2, 'x'), 1 (-1, 'y'), or 'both' for a TGraph"
            )
