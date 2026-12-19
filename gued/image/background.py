"""Background subtraction from the image corners or a measured background."""

import numpy as np
import numpy.ma as ma
import matplotlib.pyplot as plt
import matplotlib
import pandas as pd

from .. import settings
from ..utils.parallel import process_pool


def remove_background(data_array, remove_noise=True, plot=False, print_status=True):  
    """
    Takes in a 3d data array and calculates the means of the corners then linearly interpolates values based on corners across 3d array to 
    generate of background noise values using pandas.DataFrame.interpolate.

    ARGUMENTS:

    data_array (3d ndarray): 
        array containing all data

    OPTIONAL ARGUMENTS:

    remove_noise (boolean): 
        Default set to true, returns image with background subtracted. If false, returns
        interpolated background.
    plot (boolean): 
        Default set to False. Plots images showing the original image, interpolated background, and
        background subtracted image.
    print_status (boolean): 
        Default set to True. Prints a status update every nth image (n defined via CHECK_NUMBER).

    GLOBAL VARIABLES:

    CORNER_RADIUS (int): 
        defines the size of the corners being used in background suptraction.
    CHECK_NUMBER (int): 
        defines how often updates are given when print_status == True

    RETURNS:

    clean_data (3d ndarray): 
        Returns array of images with background subtracted if remove_noise == True, else returns
        array of interpolated background.

    """

    if not isinstance(data_array, np.ndarray):
        raise ValueError("Input data_array must be a numpy array.")
    if not isinstance(settings.CORNER_RADIUS, int) and settings.CORNER_RADIUS > 0:
        raise ValueError("bkg_range must be an integer > 0.")
    if not isinstance(remove_noise, bool):
        raise ValueError("remove_noise must be a boolean.")
    if not (2 * settings.CORNER_RADIUS < len(data_array[:, 0, :]) and
            2 * settings.CORNER_RADIUS < len(data_array[:, :, 0])):
        raise ValueError("2 * bkg-range must be less than both the number of rows and the number of columns.")

    clean_data = []
    bkg_data = []
    for i, image in enumerate(data_array):
        empty_array = np.empty(np.shape(image))
        empty_array = (ma.masked_array(empty_array, mask=True))
        empty_array[0, 0] = np.mean(image[0:settings.CORNER_RADIUS, 0:settings.CORNER_RADIUS])
        empty_array[-1, 0] = np.mean(image[-settings.CORNER_RADIUS:, 0:settings.CORNER_RADIUS])
        empty_array[0, -1] = np.mean(image[0:settings.CORNER_RADIUS, -settings.CORNER_RADIUS:])
        empty_array[-1, -1] = np.mean(image[-settings.CORNER_RADIUS:, -settings.CORNER_RADIUS:])
        empty_array = pd.DataFrame(empty_array).interpolate(axis=0)
        empty_array = pd.DataFrame(empty_array).interpolate(axis=1)
        bkg = pd.DataFrame.to_numpy(empty_array)
        bkg_data.append(bkg)
        clean_data.append(image - bkg)
        if print_status == True:
            if i % settings.CHECK_NUMBER == 0:
                print(f"Subtracting background of {i}th image.")

    if plot == True:
        plt.figure()

        plt.subplot(1, 3, 1)
        plt.imshow(data_array[0])
        plt.title("Original Data")

        plt.subplot(1, 3, 2)
        plt.imshow(bkg_data[0])
        plt.title("Interpolated Background")

        plt.subplot(1, 3, 3)
        plt.imshow(clean_data[0])
        plt.title("Background Free Data")
        plt.tight_layout()
        plt.show()

    if remove_noise == True:
        return np.array(clean_data)
    else:
        return np.array(bkg_data)


def _remove_background(image):
    """
    Takes in a 2d data array (using the mean array is recommended) and calculates the means of the corners. Linearly
    interpolates values across 2d array to generate of background noise values using pandas.DataFrame.interpolate.

    ARGUMENTS:

    image (2d ndarray): 
        single image array

    GLOBAL VARIABLES:

    CORNER_RADIUS (int): 
        defines the size of the corners being used in background suptraction.
    CHECK_NUMBER (int): 
        defines how often updates are given when print_status == True

    RETURNS:

    clean_image (2d ndarray): 
        Returns image with background subtracted if remove_noise == True, else returns array of interpolated background.

    """
    if not isinstance(image, np.ndarray):
        raise ValueError("Input data_array must be a numpy array.")
    if not isinstance(settings.CORNER_RADIUS, int) and settings.CORNER_RADIUS > 0:
        raise ValueError("bkg_range must be an integer > 0.")
    if not (2 * settings.CORNER_RADIUS < len(image[0, :]) and
            2 * settings.CORNER_RADIUS < len(image[:, 0])):
        raise ValueError("2 * bkg-range must be less than both the number of rows and the number of columns.")

    clean_data = []
    bkg_data = []

    empty_array = np.empty(np.shape(image))
    empty_array = (ma.masked_array(empty_array, mask=True))
    empty_array[0, 0] = np.mean(image[0:settings.CORNER_RADIUS, 0:settings.CORNER_RADIUS])
    empty_array[-1, 0] = np.mean(image[-settings.CORNER_RADIUS:, 0:settings.CORNER_RADIUS])
    empty_array[0, -1] = np.mean(image[0:settings.CORNER_RADIUS, -settings.CORNER_RADIUS:])
    empty_array[-1, -1] = np.mean(image[-settings.CORNER_RADIUS:, -settings.CORNER_RADIUS:])
    empty_array = pd.DataFrame(empty_array).interpolate(axis=0)
    empty_array = pd.DataFrame(empty_array).interpolate(axis=1)
    bkg = pd.DataFrame.to_numpy(empty_array)
    bkg_data.append(bkg)
    clean_data.append(image - bkg)

    return np.squeeze(np.array(clean_data)), np.squeeze(np.array(bkg_data))


def remove_background_pool(data_array, remove_noise=True, plot=False):
    """ 
    Removes the background of images based on the corners. Runs the hidden function _remove_background and runs it in parallel.

    ARGUMENTS:

    data_array (3d array): 
        data array of all images

    OPTIONAL ARGUMENTS:

    remove_noise (boolean): 
        Default set to true. Returns data array with noise removed. If false, only returns the interpolated background
    plot (boolean): 
        Default set to false. When true, plots an example of original data, interpolated background, and cleaned image.

    RETURNS:

    clean_data (3d array): 
        Original data with background removed when remove_noise==True
    or
    backgrounds (3d array):
        Interpolated background for each image when remove_noise==False

    """
    clean_data = []
    backgrounds = []
    with process_pool() as executor:
        results = executor.map(_remove_background, data_array)

    for result in results:
        clean, bkg = result
        clean_data.append(clean)
        backgrounds.append(bkg)

    clean_data = np.array(clean_data)
    backgrounds = np.array(backgrounds)

    if plot == True:   
        fig, axes = plt.subplots(1, 3, figsize=settings.FIGSIZE)
        vmin_1_1, vmax_1_1 = 10**-0, 4000 

        #Before
        img1 = axes[0].imshow(data_array[0], cmap='plasma', norm=matplotlib.colors.LogNorm(vmin=vmin_1_1, vmax=vmax_1_1))
        axes[0].set_title('Original Data with Outliers Removed')
        axes[0].set_xlabel('X-position')
        axes[0].set_ylabel('Y-position')
        colorbar1 = fig.colorbar(img1, ax=axes[0])  # Add colorbar to the first subplot

        #Noise
        img2 = axes[1].imshow(backgrounds[0], cmap='plasma',  norm=matplotlib.colors.LogNorm(vmin=vmin_1_1, vmax=vmax_1_1))  
        # Use the same normalization as img1
        axes[1].set_title('Interpolated Noise Data')
        axes[1].set_xlabel('X-position')
        axes[1].set_ylabel('Y-position')
        colorbar2 = fig.colorbar(img2, ax=axes[1])  # Add colorbar to the second subplot

        # Noise Removed
        img3 = axes[2].imshow(clean_data[0], cmap='plasma',  norm=matplotlib.colors.LogNorm(vmin=vmin_1_1, vmax=vmax_1_1))  # Logarithmic scaling
        axes[2].set_title('After Background Removal')
        axes[2].set_xlabel('X-position')
        axes[2].set_ylabel('Y-position')
        colorbar3 = fig.colorbar(img3, ax=axes[2])  # Add colorbar to the third subplot

        fig.tight_layout()
    if remove_noise == True:
        return clean_data
    else:
        return backgrounds


def subtract_background(data_array, mean_background, plot=True):
    """Takes in 3d data_array and subtracts each image from the input mean_background 2d array. Returns cleaned
    data_array

    ARGUMENTS:

    data_array (3d array): 
        original data array
    mean_background (2d array): 
        average of background images

    OPTIONAL ARGUMENTS:

    plot (boolean): 
        Default is True. Plots example original image and background subtracted image

    RETURNS:

    clean_data (3d array): 
        data_array - mean_background
    """

    clean_data = data_array - mean_background

    if plot == True:
        plt.figure(figsize=settings.FIGSIZE)
        plt.subplot(1, 2, 1)
        plt.imshow(np.log(data_array[0]))
        plt.title("Original Image")

        plt.subplot(1, 2, 2)
        plt.imshow(np.log(clean_data[0]))
        plt.title("Cleaned Image")
        plt.tight_layout()
        plt.show()

    return clean_data
