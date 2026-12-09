# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

"""
This module defines the behavior of ``TProfile3D``.
"""

from __future__ import annotations

__lazy_modules__ = {"numpy", "typing"}

from typing import TYPE_CHECKING, cast

import numpy

import uproot
import uproot.behaviors.TH3
import uproot.behaviors.TProfile

if TYPE_CHECKING:
    import uproot.behaviors.TAxis
    import uproot.models.TArray
    from uproot._typing import NDArrayAny


class TProfile3D(uproot.behaviors.TProfile.Profile):
    """
    Behaviors for three-dimensional profiles: ROOT's ``TProfile3D``.
    """

    no_inherit = (uproot.behaviors.TH3.TH3,)

    @property
    def axes(
        self,
    ) -> tuple[
        uproot.behaviors.TAxis.TAxis,
        uproot.behaviors.TAxis.TAxis,
        uproot.behaviors.TAxis.TAxis,
    ]:
        return (
            cast("uproot.behaviors.TAxis.TAxis", self.member("fXaxis")),
            cast("uproot.behaviors.TAxis.TAxis", self.member("fYaxis")),
            cast("uproot.behaviors.TAxis.TAxis", self.member("fZaxis")),
        )

    def axis(self, axis: int | str) -> uproot.behaviors.TAxis.TAxis:
        if axis == 0 or axis == -3 or axis == "x":
            return cast("uproot.behaviors.TAxis.TAxis", self.member("fXaxis"))
        elif axis == 1 or axis == -2 or axis == "y":
            return cast("uproot.behaviors.TAxis.TAxis", self.member("fYaxis"))
        elif axis == 2 or axis == -1 or axis == "z":
            return cast("uproot.behaviors.TAxis.TAxis", self.member("fZaxis"))
        else:
            raise ValueError(
                "axis must be 0 (-3), 1 (-2), 2 (-1) or 'x', 'y', 'z' for a TProfile3D"
            )

    def counts(self, flow: bool = False) -> NDArrayAny:
        xaxis_fNbins = self.member("fXaxis").member("fNbins")
        yaxis_fNbins = self.member("fYaxis").member("fNbins")
        zaxis_fNbins = self.member("fZaxis").member("fNbins")
        out = uproot.behaviors.TProfile._effective_counts_1d(
            numpy.asarray(self.member("fBinEntries")).reshape(-1),
            self._fBinSumw2().reshape(-1),
            self.member("fNcells"),
        )
        out = numpy.transpose(
            out.reshape(zaxis_fNbins + 2, yaxis_fNbins + 2, xaxis_fNbins + 2)
        )
        if flow:
            return out
        else:
            return out[1:-1, 1:-1, 1:-1]

    def values(self, flow: bool = False) -> NDArrayAny:
        if hasattr(self, "_values"):
            values = self._values
        else:
            (root_cont,) = self.base(uproot.models.TArray.Model_TArray)
            root_cont = numpy.asarray(root_cont, dtype=numpy.float64)
            values = uproot.behaviors.TProfile._values_1d(
                numpy.asarray(self.member("fBinEntries")).reshape(-1),
                root_cont.reshape(-1),
            )
            xaxis_fNbins = self.member("fXaxis").member("fNbins")
            yaxis_fNbins = self.member("fYaxis").member("fNbins")
            zaxis_fNbins = self.member("fZaxis").member("fNbins")
            values = numpy.transpose(
                values.reshape(zaxis_fNbins + 2, yaxis_fNbins + 2, xaxis_fNbins + 2)
            )
            self._values = values

        if flow:
            return values
        else:
            return values[1:-1, 1:-1, 1:-1]

    def _values_errors(
        self, flow: bool, error_mode: int | str | None
    ) -> tuple[NDArrayAny, NDArrayAny]:
        attr = "_errors" + uproot.behaviors.TProfile._error_mode_str(error_mode)
        if hasattr(self, attr):
            values = self._values
            errors = getattr(self, attr)
        else:
            (root_cont,) = self.base(uproot.models.TArray.Model_TArray)
            root_cont = numpy.asarray(root_cont, dtype=numpy.float64)
            fSumw2 = self.member("fSumw2", none_if_missing=True)
            if fSumw2 is not None:
                fSumw2 = numpy.asarray(fSumw2).reshape(-1)
            values, errors = uproot.behaviors.TProfile._values_errors_1d(
                error_mode,
                numpy.asarray(self.member("fBinEntries")).reshape(-1),
                root_cont.reshape(-1),
                fSumw2,
                self.member("fNcells"),
                self._fBinSumw2().reshape(-1),
            )
            xaxis_fNbins = self.member("fXaxis").member("fNbins")
            yaxis_fNbins = self.member("fYaxis").member("fNbins")
            zaxis_fNbins = self.member("fZaxis").member("fNbins")
            values = numpy.transpose(
                values.reshape(zaxis_fNbins + 2, yaxis_fNbins + 2, xaxis_fNbins + 2)
            )
            errors = numpy.transpose(
                errors.reshape(zaxis_fNbins + 2, yaxis_fNbins + 2, xaxis_fNbins + 2)
            )
            self._values = values
            setattr(self, attr, errors)

        if flow:
            return values, errors
        else:
            return values[1:-1, 1:-1, 1:-1], errors[1:-1, 1:-1, 1:-1]
