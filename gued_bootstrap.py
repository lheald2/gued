"""Old name of gued.statistics.bootstrap, kept so existing scripts run."""

import sys as _sys

from gued.statistics import bootstrap as _bootstrap

_sys.modules[__name__] = _bootstrap
