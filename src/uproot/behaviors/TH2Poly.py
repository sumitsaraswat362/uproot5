# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

"""
This module defines the behavior of ``TH2Poly``.
"""

from __future__ import annotations

__lazy_modules__ = {"typing"}

from typing import TYPE_CHECKING, cast

import uproot
import uproot.behaviors.TH1
import uproot.behaviors.TH2

if TYPE_CHECKING:
    import uproot.behaviors.TAxis


class TH2Poly(uproot.behaviors.TH1.Histogram):
    """
    Behaviors for two-dimensional polygon histograms: ROOT's ``TH2Poly``.
    """

    no_inherit = (uproot.behaviors.TH2.TH2,)

    @property
    def axes(
        self,
    ) -> tuple[uproot.behaviors.TAxis.TAxis, uproot.behaviors.TAxis.TAxis]:
        return (
            cast("uproot.behaviors.TAxis.TAxis", self.member("fXaxis")),
            cast("uproot.behaviors.TAxis.TAxis", self.member("fYaxis")),
        )

    def axis(self, axis: int | str) -> uproot.behaviors.TAxis.TAxis:
        if axis == 0 or axis == -2 or axis == "x":
            return cast("uproot.behaviors.TAxis.TAxis", self.member("fXaxis"))
        elif axis == 1 or axis == -1 or axis == "y":
            return cast("uproot.behaviors.TAxis.TAxis", self.member("fYaxis"))
        else:
            raise ValueError("axis must be 0 (-2), 1 (-1) or 'x', 'y' for a TH2")
