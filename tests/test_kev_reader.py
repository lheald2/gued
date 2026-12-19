"""get_image_details_keV keeps each image with its own delay, file number and current."""

import numpy as np
import pytest
import tifffile

import gued

# file number, stage position; acquisition order visits the delays out of order, one delay has an extra image
SEQUENCE = [(1, 20.0), (2, 10.0), (3, 30.0), (4, 10.0), (5, 30.0), (6, 20.0), (7, 10.0)]


def _write(folder, multistage):
    """Files in acquisition order; each image is filled with its own file number."""
    files = []
    for n, stage in SEQUENCE:
        stages = f"{stage:.3f}_uv_5.000" if multistage else f"{stage:.3f}"
        path = folder / f"img_{n:03d}_a_b_{stages}_{n / 100:.2f}A.tif" if not multistage else \
            folder / f"img_{n:03d}_a_ir_{stages}_{n / 100:.2f}A.tif"
        tifffile.imwrite(path, np.full((4, 4), n, dtype=np.uint16))
        files.append(str(path))
    return files


@pytest.mark.parametrize("multistage", [False, True])
@pytest.mark.parametrize("sort", [False, True])
@pytest.mark.parametrize("filter_data", [False, [1, 4], [0, 99]])
def test_images_stay_with_their_delays(tmp_path, multistage, sort, filter_data):
    files = _write(tmp_path, multistage)
    data, stages, order, counts, current = gued.get_image_details_keV(files, sort=sort, multistage=multistage,
                                                                      filter_data=filter_data)
    n = 3 if filter_data == [1, 4] else len(SEQUENCE)
    assert len(data) == len(stages) == len(order) == len(counts) == len(current) == n
    np.testing.assert_array_equal(data[:, 0, 0], order)
    np.testing.assert_allclose(stages, [dict(SEQUENCE)[k] for k in order])
    np.testing.assert_allclose(current, order / 100)
    if sort:  # by delay, then by file number
        np.testing.assert_array_equal(np.lexsort((order, stages)), np.arange(n))
