# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

"""
This module defines the behaviors of ``TDatime``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import uproot

if TYPE_CHECKING:
    import datetime

    import uproot._util


class TDatime:
    """
    Behaviors for TDatime: return values as py:class:`datetime.datetime`
    """

    if TYPE_CHECKING:
        _members: dict[str, Any]

    def to_datetime(self) -> datetime.datetime:
        return uproot._util.code_to_datetime(self._members["fDatime"])
