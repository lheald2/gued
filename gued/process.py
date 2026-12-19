"""Processes a whole data set: images to normalized azimuthal averages, saved run by run to an .h5 file."""

import time

import numpy as np
from scipy.signal import savgol_filter

from .image.azimuthal import get_azimuthal_average_pool, median_filter_pool, remove_radial_outliers_pool
from .image.background import remove_background_pool
from .image.center import find_center_pool
from .image.files import get_image_details, get_scan_ids, remove_counts
from .image.mask import apply_mask
from .image.xrays import remove_xrays_pool
from .utils.data_io import add_to_h5, clean_h5, read_combined_data, save_data


def _group_edges(n_images, group_size):
    """Start/stop indices for processing in groups, including a last, shorter group."""
    edges = list(range(0, n_images, group_size)) + [n_images]
    return np.array(edges)


def _smooth(values, window_size=101, poly_order=1):
    """Savitzky-Golay smoothing with the window shrunk to fit short data sets."""
    n = len(values)
    window = min(window_size, n if n % 2 == 1 else n - 1)
    if window <= poly_order:
        return np.asarray(values, dtype=float)
    return savgol_filter(values, window, poly_order)


def _smooth_sections(values, breaks, window_size=101, poly_order=1):
    """Smooths each section between breaks on its own, so a real jump in the center is not smeared out."""
    sections = np.split(np.asarray(values), sorted(breaks or []))
    return np.concatenate([_smooth(v, window_size, poly_order) for v in sections if len(v)])


def process_files(files, file_name, group_name, group_size=200, max_images=None, images_per_scan=None,
                  smooth_centers=True, center_breaks=None, group_note="Testing new processing with smoothed centers"):
    """
    Processes diffraction images into normalized azimuthal averages and saves them, run by run, to an h5 file.

    Each run of up to group_size images is saved with save_data/add_to_h5 as run 1, 2, ... in group_name. Besides
    the processed data, every run stores the image numbers ('file_numbers') and the delay scan of each image
    ('scan_ids', from get_scan_ids), so images can be traced back to files and resampled by scan.

    ARGUMENTS:

    files (list of str):
        image files, any order
    file_name (str):
        h5 file to write
    group_name (str):
        group in the h5 file

    OPTIONAL ARGUMENTS:

    group_size (int):
        images per run. Default 200. The last run holds the remainder.
    max_images (int or None):
        Default None processes every image that passes the counts filter. An int keeps only the first max_images.
    images_per_scan (int or None):
        passed to get_scan_ids. Default None detects scans by repeated stage positions.
    smooth_centers (bool):
        smooth the centers with a Savitzky-Golay filter before the second pass. Default True.
    center_breaks (list of int or None):
        image indices where the center jumps (beam realigned, say). Smoothing restarts at each. Default None.
    group_note (str):
        note stored on the h5 group

    RETURNS:

    n_runs (int):
        number of runs written
    """
    print(f"{len(files)} files")

    print('Loading diffraction signal')
    all_data, all_stages, all_orders, all_counts = get_image_details(files, sort=True, filter_data=False, plot=False)

    # Scan ids come from the full acquisition sequence, before any image is dropped
    all_scans = get_scan_ids(all_orders, all_stages, images_per_scan=images_per_scan)
    scan_of_file = dict(zip(all_orders.tolist(), all_scans.tolist()))

    all_data, all_stages, all_orders, all_counts = remove_counts(all_data, all_stages, all_orders,
                                                                         all_counts, added_range=[], plot=False)
    all_scans = np.array([scan_of_file[n] for n in all_orders.tolist()], dtype=int)

    # Optional cap to cut data down for speed; default keeps everything
    if max_images is not None:
        all_data = all_data[:max_images]
        all_stages = all_stages[:max_images]
        all_orders = all_orders[:max_images]
        all_counts = all_counts[:max_images]
        all_scans = all_scans[:max_images]

    print(f"writing data to {file_name}")
    save_factor = 1

    groups = _group_edges(len(all_data), group_size)
    n_runs = len(groups) - 1

    start = time.perf_counter()

    for i in range(n_runs):
        print(f"Started processing files {groups[i]} to {groups[i+1]}")

        data_array = all_data[groups[i]:groups[i+1]]
        stage_positions = all_stages[groups[i]:groups[i+1]]
        file_numbers = all_orders[groups[i]:groups[i+1]]
        scan_ids = all_scans[groups[i]:groups[i+1]]
        counts = all_counts[groups[i]:groups[i+1]]

        data_array = remove_background_pool(data_array, remove_noise=True, plot=False)

        data_array, pct_xrays = remove_xrays_pool(data_array, plot=False, return_pct=True)

        data_array = apply_mask(data_array, fill_value=0.0, plot=False)

        print(f"Finding center for files {groups[i]} to {groups[i+1]}")
        center_x, center_y = find_center_pool(data_array, plot=False)
        centers = list(zip(center_x, center_y))
        average_center = np.mean(centers, axis=0)
        print(f"Average center of data set {i} is ({average_center[0]:.2f}, {average_center[1]:.2f})")

        data_array = apply_mask(data_array, fill_value=np.nan, plot=False)

        print(f"Saving Data for files {groups[i]} to {groups[i+1]} as run number {i+save_factor}")
        data_dictionary = {
            'clean_images': np.asarray(data_array),
            'stage_positions': stage_positions,
            'file_numbers': file_numbers,
            'scan_ids': scan_ids,
            'centers': centers,
            'total_counts': counts,
            'percent_xrays': pct_xrays}

        save_data(file_name, group_name, (i+save_factor), data_dictionary, group_note=group_note)
        del data_array, stage_positions, file_numbers, scan_ids, counts

    stop = time.perf_counter()

    print(f"Finished pre-processing {int(groups[-1])-(groups[0])} in {(stop-start)/60} minutes")
    del all_counts, all_data, all_orders, all_stages, all_scans

    variable_names = ["centers", "clean_images"]
    run_numbers = list(np.arange(save_factor, save_factor + n_runs, 1))

    combined_data = read_combined_data(file_name, group_name, variable_names, run_numbers=run_numbers)
    clean_h5(file_name, group_name, "clean_images") # removing raw images to save space

    centers_x = combined_data['centers'][:,0]
    centers_y = combined_data['centers'][:,1]

    print(f"Smoothing center values using Savitzky-Golay filter")
    window_size = 101  # odd window; shrunk for data sets with fewer images
    poly_order = 1

    if smooth_centers == True:
        smoothed_x = _smooth_sections(centers_x, center_breaks, window_size, poly_order)
        smoothed_y = _smooth_sections(centers_y, center_breaks, window_size, poly_order)
        smoothed_centers = list(zip(smoothed_x, smoothed_y))
    else:
        smoothed_centers = np.array(combined_data['centers'])

    for i in range(n_runs):
        data_array = combined_data["clean_images"][groups[i]:groups[i+1]]
        centers = smoothed_centers[groups[i]:groups[i+1]]

        print(f"Removing Radial Outliers for files {groups[i]} to {groups[i+1]}")
        cleaned_data, pct_outliers = remove_radial_outliers_pool(data_array, centers, plot=False, return_pct=True)

        data_array = cleaned_data
        del cleaned_data

        print(f"Median filtering for files {groups[i]} to {groups[i+1]}")
        clean_data = median_filter_pool(data_array, centers, plot=False)

        data_array = clean_data
        del clean_data

        print(f"Calculating the Azimuthal average and Normalizing for files {groups[i]} to {groups[i+1]}")
        norm_data, norm_std,  norm_factors = get_azimuthal_average_pool(data_array, centers, normalize=True, plot=False, return_info=True)

        data_dictionary = {"percent_outliers": pct_outliers,
                           "new_centers": centers,
                           "normalization_factor": norm_factors,
                           "I": norm_data}

        add_to_h5(file_name, group_name, data_dictionary, run_number=(i+save_factor))
        del norm_data, norm_std, data_array, centers, pct_outliers
        print(f"Done post processing files {groups[i]} to {groups[i+1]}")

    stop2 = time.perf_counter()
    print(f"Finished all processing {int(groups[-1])-(groups[0])} in {(stop2-start)/60} minutes")
    return n_runs
