# Legacy notebooks and files

Lauren F. Heald's original notebooks and files, kept for reference until the tutorials cover them.

To run a notebook, install the package first (`pip install -e ".[theory]"` from the repository root). Then:

* `import gued` and `import gued_theory as gt` work as before.
* Structures moved from `packages/Molecular_coordinates/` to the package. Use `path_mol = gued.settings.MOLECULES`.
* Cells that write a `gued_globals.py` still take effect if they run before `import gued`, with a warning. A `PATH_DCS` that does not exist falls back to the form factors shipped with gued.

`all_functions_backup.py` is an older copy of `gued.py`. `Process_Trajectories.py` is a script for batches of trajectories; set its paths first.
