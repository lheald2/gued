"""Input files: $section ... $end blocks of "key value" lines, with ! starting a comment.

    $experiment
    beam_energy   90        ! keV
    data_dir      ./data
    $end

OPTIONS lists every section and key with its type and default. An unknown section or key stops the run, since a typo
in mask_radius or threshold would otherwise change results without notice. Paths are relative to the input file.
"""

import os


class InputError(ValueError):
    """A problem in an input file or command line value, written for the person running gued."""


def _int(words):
    return int(_one(words))


def _float(words):
    return float(_one(words))


def _one(words):
    if len(words) != 1:
        raise ValueError(f"expected one value, got {len(words)}")
    return words[0]


def _flag(words):
    value = _one(words).lower()
    if value in ("1", "true", "yes"):
        return True
    if value in ("0", "false", "no"):
        return False
    raise ValueError("expected 0 or 1")


def _ints(n):
    def convert(words):
        if len(words) != n:
            raise ValueError(f"expected {n} whole numbers, got {len(words)} values")
        return [int(w) for w in words]
    return convert


def _int_list(words):
    return [int(w) for w in words]


def _circles(words):
    if len(words) % 3:
        raise ValueError("expected x y radius triples")
    v = [int(w) for w in words]
    return [v[i:i + 3] for i in range(0, len(v), 3)]


def _choice(*allowed):
    def convert(words):
        value = _one(words)
        if value not in allowed:
            raise ValueError(f"expected one of: {', '.join(allowed)}")
        return value
    return convert


def _whole(words):
    value = _int(words)
    if value < 0:
        raise ValueError("expected 0 or more")
    return value


def _positive(words):
    value = _float(words)
    if not value > 0:
        raise ValueError("expected a number above 0")
    return value


def _sign(words):
    value = _int(words)
    if value not in (1, -1):
        raise ValueError("expected 1 (delay grows with stage position) or -1 (delay falls)")
    return value


def _text(words):
    return " ".join(words)


# section -> key -> (converter, default). Keys are unique across sections, so each is also a command line option.
OPTIONS = {
    "experiment": {
        "beam_energy": (_float, 3700.0),        # keV
        "data_dir": (_text, None),              # searched with file_pattern
        "file_pattern": (_text, "**/*.tif"),
        "separators": (_text, "_"),             # between the fields of a file name
        "max_images": (_int, 0),                # 0 keeps all
        "images_per_scan": (_int, 0),           # 0 finds scans by repeated stage positions
        "images_per_run": (_int, 200),          # images processed and saved together
        "nproc": (_int, 8),
    },
    "image": {
        "center_guess": (_ints(2), [465, 475]),
        "radius_guess": (_int, 35),
        "disk_radius": (_int, 3),
        "threshold": (_float, 3000.0),
        "corner_radius": (_int, 20),
        "check_number": (_int, 50),
        "mask_center": (_ints(2), [525, 515]),
        "mask_radius": (_int, 50),
        "added_mask": (_circles, []),           # x y radius triples
        "std_factor": (_float, 3.0),
        "smooth_centers": (_flag, True),
        "center_breaks": (_int_list, []),       # image indices where the center jumps
    },
    "reduction": {
        "norm_range": (_ints(2), [50, 100]),    # bins summed to normalize each image
        "n_ref": (_int, None),                  # number of earliest delays pooled into the reference
        "t0_stage": (_float, None),             # stage position of time zero, mm
        "delay_sign": (_sign, None),            # 1: delay grows with stage position, -1: it falls
        "s_per_pixel": (_float, None),          # 1/Angstrom
        "poly_degree": (_int, None),            # polynomial baseline subtracted from dsM
        "baseline_degree": (_whole, None),      # polynomial baseline subtracted from dI/I
        "baseline_range": (_ints(2), None),     # bins the dI/I baseline is fitted over, default all
        "outlier_threshold": (_positive, None),  # leaves out images this many robust deviations off, about 10
    },
    "theory": {
        "molecule": (_text, None),              # .xyz or .csv, a path or the name of a structure shipped with gued
        "s_max": (_int, 12),                    # 1/Angstrom
    },
    "bootstrap": {
        "n_boot": (_int, 1000),
        "resample": (_choice("scan", "image"), "scan"),
        "random_seed": (_int, 123),
    },
    "output": {
        "h5_file": (_text, None),
        "plot": (_flag, False),
    },
}
SECTION_OF = {key: section for section, keys in OPTIONS.items() for key in keys}
_MAY_BE_EMPTY = ("added_mask", "center_breaks")
_PATHS = ("data_dir", "h5_file")


def defaults():
    """Every option at its default, as one flat dictionary."""
    import copy
    return {key: copy.deepcopy(default) for keys in OPTIONS.values() for key, (_, default) in keys.items()}


def convert(key, words, where):
    """Turns the words after a key into its value."""
    if not words and key not in _MAY_BE_EMPTY:
        raise InputError(f"{where}: {key} has no value")
    try:
        return OPTIONS[SECTION_OF[key]][key][0](words)
    except ValueError as err:
        raise InputError(f"{where}: bad value for {key}, '{' '.join(words)}': {err}") from None


def _suggest(name, known):
    import difflib
    close = difflib.get_close_matches(name, known, n=1)
    return f" Did you mean {close[0]}?" if close else f" Known: {', '.join(known)}."


def read_input(path):
    """
    Reads an input file.

    ARGUMENTS:

    path (str):
        input file

    RETURNS:

    params (dict):
        only the options given in the file. data_dir, h5_file and a molecule path are made absolute, relative to
        the folder of the input file.
    """
    params, section, seen = {}, None, {}
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except (OSError, UnicodeDecodeError) as err:
        raise InputError(f"cannot read input file {path}: {err}") from None
    for number, raw in enumerate(lines, 1):
        line = raw.split("!", 1)[0].strip()
        where = f"{path}, line {number}"
        if not line:
            continue
        if line.startswith("$"):
            name = line[1:].strip().lower()
            if name == "end":
                if section is None:
                    raise InputError(f"{where}: $end without a section")
                section = None
            elif section is not None:
                raise InputError(f"{where}: ${name} starts before ${section} has its $end")
            elif name not in OPTIONS:
                raise InputError(f"{where}: unknown section ${name}.{_suggest(name, list(OPTIONS))}")
            else:
                section = name
            continue
        key, *words = line.split()
        key = key.lower()
        if section is None:
            raise InputError(f"{where}: {key} is outside any section")
        if key not in OPTIONS[section]:
            hint = f" It belongs in ${SECTION_OF[key]}." if key in SECTION_OF else _suggest(key, list(OPTIONS[section]))
            raise InputError(f"{where}: unknown key {key} in ${section}.{hint}")
        if key in seen:
            raise InputError(f"{where}: {key} was already given on line {seen[key]}")
        seen[key] = number
        params[key] = convert(key, words, where)
    if section is not None:
        raise InputError(f"{path}: ${section} has no $end")
    return resolve_paths(params, os.path.dirname(os.path.abspath(path)))


def resolve_paths(params, folder):
    """Makes the path options absolute, relative to folder."""
    for key in _PATHS:
        if params.get(key):
            params[key] = os.path.normpath(os.path.join(folder, os.path.expanduser(params[key])))
    if params.get("molecule"):
        path = os.path.normpath(os.path.join(folder, os.path.expanduser(params["molecule"])))
        if os.path.isfile(path):
            params["molecule"] = path
    return params
