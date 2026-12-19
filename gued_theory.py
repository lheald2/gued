"""Old name of gued.theory, kept so existing scripts and notebooks run. New code: from gued import theory."""

import sys as _sys
import types as _types

from gued import settings as _settings, theory as _theory
from gued.theory import form_factors as _tables, structures as _structures, xray as _xray

__all__ = [n for n in vars(_theory) if not n.startswith("_")] + ["FORM_FACTORS", "S_THEORY", "BEAM_ENERGY", "PATH_DCS"]
_TABLES = ("FORM_FACTORS", "S_THEORY")


class _Alias(_types.ModuleType):
    def __getattr__(self, name):
        if name == "form_factors":  # here: the x-ray coefficients, not the gued.theory.form_factors module
            return _xray.form_factors
        if name == "angs":
            return _xray.angs
        if name == "element":  # mendeleev's element()
            return _structures.element
        return getattr(_theory, name)

    def __setattr__(self, name, value):
        if name in _TABLES:
            setattr(_tables, name, value)
        elif name in _settings.NAMES:
            setattr(_settings, name, value)
        else:
            super().__setattr__(name, value)


_sys.modules[__name__].__class__ = _Alias
