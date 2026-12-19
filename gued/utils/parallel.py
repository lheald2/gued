"""Process pools that carry the current settings to their workers."""

import concurrent.futures

from .. import settings


def process_pool():
    """
    ProcessPoolExecutor with settings.MAX_PROCESSORS workers.

    On macOS and Windows each worker imports gued afresh and would see only default settings, so the settings of the
    main process are sent along.
    """
    return concurrent.futures.ProcessPoolExecutor(max_workers=settings.MAX_PROCESSORS, initializer=settings._apply,
                                                  initargs=(settings.snapshot(),))
