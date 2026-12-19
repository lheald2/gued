"""The gued command: gued input.in [--job JOB] [--key value ...]"""

import argparse
import sys

from . import jobs
from ._version import __version__
from .utils import parser as inp


def build_parser():
    p = argparse.ArgumentParser(
        prog="gued", allow_abbrev=False,
        description="Processes ultrafast electron diffraction images as described in an input file.",
        epilog="Any input file key can be given as an option, e.g. --n_boot 200. It wins over the file, with a warning.")
    p.add_argument("input", help="input file, see samples/")
    p.add_argument("--job", choices=("all",) + jobs.JOBS, default="all", help="default: all")
    p.add_argument("--version", action="version", version=f"gued {__version__}")
    for section, keys in inp.OPTIONS.items():
        group = p.add_argument_group(f"${section}")
        for key, (_, default) in keys.items():
            shown = "no default" if default is None else f"default {default}"
            nargs = "?" if key == "plot" else "*"
            group.add_argument(f"--{key}", nargs=nargs, const="1" if key == "plot" else None, metavar="VALUE",
                               help=shown)
    return p


def load_params(args):
    """Defaults, then the input file, then the command line."""
    import os
    params = inp.defaults()
    from_file = inp.read_input(args.input)
    params.update(from_file)
    given = {k: v for k, v in vars(args).items() if k in inp.SECTION_OF and v is not None}
    values = {k: inp.convert(k, [v] if isinstance(v, str) else v, "command line") for k, v in given.items()}
    inp.resolve_paths(values, os.getcwd())
    for key, value in values.items():
        if key in from_file and from_file[key] != value:
            print(f"Warning: --{key} {value} replaces {from_file[key]} from {args.input}", file=sys.stderr)
    params.update(values)
    return params


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        params = load_params(args)
        done = jobs.run(params, args.job)
        if params["plot"]:
            import matplotlib
            matplotlib.use("Agg")
            from .plot.results import plot_results
            print(f"Plot saved to {plot_results(params['h5_file'])}")
    except inp.InputError as err:
        print(f"gued: {err}", file=sys.stderr)
        return 2
    print(f"Finished {', '.join(done)}. Results are in {params['h5_file']}")
    return 0
