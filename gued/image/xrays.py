"""X-ray hit and hot-pixel removal. Flagged pixels stay masked."""

import numpy as np
import numpy.ma as ma
import matplotlib.pyplot as plt
import concurrent.futures
from functools import partial

from .. import settings


def _remove_xrays(mean_data, std_data, image, std_factor=None):
    """This is the hidden function that is run within the remove_xrays_pool function.

    ARGUMENTS:

    mean_data (2d array): 
        average image of all data in data_array from parent function.
    std_data (2d array): 
        image with standard deviation values from all data in data_array in parent function.
    image (2d array): 
        array of image like data with length N where N is number of images.

    OPTIONAL ARGUMENTS:

    std_factor (int): 
        Default set to 3. Defines the threshold for removing pixels with |pixel_value - mean| > std_factor*std

    RETURNS:

    clean_data (2d masked array): 
        image with errant pixels masked based on the set threshold. Pixels masked or NaN on input stay masked. Masked
        pixels hold NaN so the removal survives if the mask is dropped.
        amt_rmv (int): count of pixels newly flagged in this image

    """

    std_factor = settings.STD_FACTOR if std_factor is None else std_factor
    image = ma.masked_invalid(ma.asarray(image, dtype=float))
    old_mask = ma.getmaskarray(image)
    upper_threshold = mean_data + std_factor * std_data
    new_mask = ma.filled(image >= upper_threshold, False) & ~old_mask
    mask = old_mask | new_mask
    data = np.array(ma.getdata(image), dtype=float)
    data[mask] = np.nan  # keeps the removal if the mask is later dropped (np.asarray, h5py)
    clean_data = ma.masked_array(data, mask=mask)
    amt_rmv = int(np.sum(new_mask))
    return clean_data, amt_rmv


def _xray_stack(data_array):
    """Input stack as a float masked array; NaN pixels and any existing mask count as masked."""
    return ma.masked_invalid(ma.asarray(data_array, dtype=float))


def remove_xrays(data_array, plot=True): # testing for timing

    """
    Filters out any pixels that are more than set threshold value based on the standard deviation of the
    average pixel value by running the hidden function _remove_xrays in parallel.

    ARGUMENTS:

    data_array (3d array): 
        array of image like data with length N where N is number of images.

    OPTIONAL ARGUMENTS:

    plot (boolean): 
        Default set to True. Plots the percentage of pixeled removed during cleaning process
    std_factor (int): 
        Default set to 3. Defines the threshold for removing pixels with |pixel_value - mean| > std_factor*std

    RETURNS:

    clean_data (3d masked array): 
        array of image like data with shape of input data array where errant pixels are now masked based on the set threshold.
        Pixels masked or NaN on input stay masked, and masked pixels hold NaN so the removal survives np.asarray or saving.

    """

    data_array = _xray_stack(data_array)
    mean_data = data_array.mean(axis=0)
    std_data = data_array.std(axis=0)
    print("Removing hot pixels from all data")

    clean_data = []
    amt_rmv = []

    for i in range(len(data_array)):
        clean, amt = _remove_xrays(mean_data, std_data, data_array[i])
        clean_data.append(clean)
        amt_rmv.append(amt)

    clean_data = ma.stack(clean_data)
    pct_rmv = np.array(amt_rmv) / (data_array.shape[-2] * data_array.shape[-1]) * 100

    if plot == True:
        plt.figure(figsize=settings.FIGSIZE)
        plt.subplot(1, 3, 1)
        plt.plot(pct_rmv)
        plt.title("Percent Pixels Removed")
        plt.xlabel("Image Number")
        plt.ylabel("Percent")

        plt.subplot(1, 3, 2)
        plt.imshow(data_array[0])
        plt.title("Original Image")

        plt.subplot(1, 3, 3)
        plt.imshow(clean_data[0])
        plt.title("Cleaned Image")
        plt.tight_layout()
        plt.show()

    return clean_data


def remove_xrays_pool(data_array, plot=False, return_pct = False, std_factor=None):
    """
    Filters out any pixels that are more than set threshold value based on the standard deviation of the
    average pixel value by running the hidden function _remove_xrays in parallel.

    ARGUMENTS:

    data_array (3d array): 
        array of image like data with length N where N is number of images.

    OPTIONAL ARGUMENTS:

    plot (boolean): 
        Default set to True. Plots the percentage of pixeled removed during cleaning process
    return_pct (boolean):
        Default is set to False. When true, returns the pct removed along with the clean_data
    std_factor (int): 
        Default set to 3. Defines the threshold for removing pixels with |pixel_value - mean| > std_factor*std

    RETURNS:

    clean_data (3d masked array): 
        array of image like data with shape of input data array where errant pixels are now masked based on the set threshold.
        Pixels masked or NaN on input stay masked, and masked pixels hold NaN so the removal survives np.asarray or saving.

    """

    std_factor = settings.STD_FACTOR if std_factor is None else std_factor
    data_array = _xray_stack(data_array)
    mean_data = data_array.mean(axis=0)
    std_data = data_array.std(axis=0)
    print("Removing hot pixels from all data")
    with concurrent.futures.ThreadPoolExecutor(max_workers=settings.MAX_PROCESSORS) as executor:
        futures = [executor.submit(partial(_remove_xrays, mean_data, std_data), data) for
                   data in data_array]
        results = [future.result() for future in futures]

    clean_data = []
    amt_rmv = []
    for result in results:
        data, amt = result
        clean_data.append(data)
        amt_rmv.append(amt)

    clean_data = ma.stack(clean_data)  # np.array() here would drop every mask
    pct_rmv = np.array(amt_rmv) / (data_array.shape[-2] * data_array.shape[-1]) * 100

    if plot == True:
        plt.figure(figsize=settings.FIGSIZE)
        plt.subplot(1, 3, 1)
        plt.plot(pct_rmv)
        plt.title("Percent Pixels Removed")
        plt.xlabel("Image Number")
        plt.ylabel("Percent")

        plt.subplot(1, 3, 2)
        plt.imshow(data_array[0])
        plt.title("Original Image")

        plt.subplot(1, 3, 3)
        plt.imshow(clean_data[0])
        plt.title("Cleaned Image")
        plt.tight_layout()
        plt.show()
    if return_pct==True:
        return clean_data, np.array(pct_rmv)
    else:
        return clean_data
