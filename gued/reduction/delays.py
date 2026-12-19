"""Delay times from stage positions, and the choice of reference delays."""

import numpy as np

# Light covers this many mm per ps. Moving the stage by d changes the path by 2 d.
C_MM_PER_PS = 0.299792458


def stage_to_delay(stage_positions, t0_stage, delay_sign):
    """
    Pump-probe delay in ps for delay stage positions in mm.

    ARGUMENTS:

    stage_positions (array):
        stage positions, mm
    t0_stage (float):
        stage position of time zero, mm
    delay_sign (int):
        1 if the delay grows with stage position, -1 if it falls. It depends on which arm holds the stage, so it has
        no default.

    RETURNS:

    delays (array):
        delay_sign * 2 (stage - t0_stage) / c
    """
    if delay_sign not in (1, -1):
        raise ValueError("delay_sign must be 1 or -1")
    return delay_sign * 2 * (np.asarray(stage_positions, dtype=float) - t0_stage) / C_MM_PER_PS


def reference_stages(stage_positions, t0_stage, delay_sign, n_ref):
    """
    Stage positions of the n_ref earliest delays, to pool into the reference.

    They are chosen by delay time, so the choice is right for either delay_sign. ValueError if fewer than n_ref delays
    come before time zero.
    """
    stages = np.unique(stage_positions)
    delays = stage_to_delay(stages, t0_stage, delay_sign)
    before = int(np.sum(delays < 0))
    if not 1 <= n_ref <= before:
        raise ValueError(f"n_ref is {n_ref}, but {before} delay(s) come before time zero. Check n_ref, t0_stage "
                         f"({t0_stage:g} mm) and delay_sign ({delay_sign}).")
    return stages[np.argsort(delays)[:n_ref]]
