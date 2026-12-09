# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

"""
This module defines the behaviors of ``RooHist``.
"""

from __future__ import annotations

__lazy_modules__ = {"numpy"}

from typing import TYPE_CHECKING, Literal, cast, overload

import numpy

import uproot
import uproot.behaviors.TGraphAsymmErrors

if TYPE_CHECKING:
    import uproot.extras
    from uproot._typing import BoostHistogram, HistHistogram, NDArrayAny

# ['@fUniqueID', '@fBits', 'fName', 'fTitle', 'fLineColor', 'fLineStyle',
#  'fLineWidth', 'fFillColor', 'fFillStyle', 'fMarkerColor', 'fMarkerStyle',
#  'fMarkerSize', 'fNpoints', 'fX', 'fY', 'fFunctions', 'fHistogram',
#  'fMinimum', 'fMaximum', 'fEXlow', 'fEXhigh', 'fEYlow', 'fEYhigh']


class RooHist(uproot.behaviors.TGraphAsymmErrors.TGraphAsymmErrors):
    """
    Behavior for ``RooHist``.

    This consists of ``to_boost`` (and ``to_hist``) and ``to_numpy``
    providing access to the histogram.
    """

    @property
    def name(self) -> str:
        """
        The name of the histogram.
        """
        return cast(str, self.member("fName"))

    @property
    def title(self) -> str:
        """
        The title of the histogram.
        """
        return cast(str, self.member("fTitle"))

    @overload
    def to_numpy(self, dd: Literal[False] = False) -> tuple[NDArrayAny, NDArrayAny]: ...

    @overload
    def to_numpy(self, dd: Literal[True]) -> tuple[NDArrayAny, tuple[NDArrayAny]]: ...

    @overload
    def to_numpy(
        self, dd: bool = False
    ) -> tuple[NDArrayAny, NDArrayAny] | tuple[NDArrayAny, tuple[NDArrayAny]]: ...

    def to_numpy(
        self, dd: bool = False
    ) -> tuple[NDArrayAny, NDArrayAny] | tuple[NDArrayAny, tuple[NDArrayAny]]:
        """
        Args:
            dd (bool): If True, the return type follows
                `numpy.histogramdd <https://numpy.org/doc/stable/reference/generated/numpy.histogramdd.html>`__;
                otherwise, it follows `numpy.histogram <https://numpy.org/doc/stable/reference/generated/numpy.histogram.html>`__
                and `numpy.histogram2d <https://numpy.org/doc/stable/reference/generated/numpy.histogram2d.html>`__.

        Converts the ``RooHist`` into a form like the ones produced by the NumPy
        histogram functions.
        """
        bin_centers, values = self.values()
        bin_edges_low = bin_centers - self.errors(which="low", axis="x")
        bin_edges_high = bin_centers + self.errors(which="high", axis="x")
        if not numpy.all(numpy.isclose(bin_edges_low[1:], bin_edges_high[:-1])):
            raise ValueError("bin_edges_low[1:] != bin_edges_high[:-1]")
        bin_edges = numpy.append(bin_edges_low, [bin_edges_high[-1]])
        if dd:
            return values, (bin_edges,)
        else:
            return values, bin_edges

    def to_boost(self) -> BoostHistogram:
        """
        Converts ``RooHist`` into a ``boost-histogram`` object.
        """
        boost_histogram = uproot.extras.boost_histogram()
        bin_centers, values = self.values()
        bin_edges_low = bin_centers - self.errors(which="low", axis="x")
        bin_edges_high = bin_centers + self.errors(which="high", axis="x")
        # Boost histogram only supports symmetric errors
        if not numpy.all(numpy.isclose(bin_edges_low[1:], bin_edges_high[:-1])):
            raise ValueError("bin_edges_low[1:] != bin_edges_high[:-1]")
        errors = self.errors(which="mean", axis="y")
        variances = numpy.square(errors)

        # Now make the Boost histogram
        bin_edges = numpy.append(bin_edges_low, [bin_edges_high[-1]])
        axis = boost_histogram.axis.Variable(
            bin_edges,
            underflow=False,
            overflow=False,
        )
        axis.name = self.name
        axis.title = self.title
        hist = boost_histogram.Histogram(axis, storage=boost_histogram.storage.Weight())
        hist.name = self.name
        hist.title = self.title
        view = hist.view()
        view.value = values
        view.variance = variances
        return cast("BoostHistogram", hist)

    def to_hist(self) -> HistHistogram:
        """
        Converts ``RooHist`` into a ``hist`` object.
        """
        return cast("HistHistogram", uproot.extras.hist().Hist(self.to_boost()))

    def _to_boost_histogram_(self) -> BoostHistogram:
        return self.to_boost()
