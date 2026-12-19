"""Detector hole, beam block and custom masks."""

import numpy as np
import matplotlib.pyplot as plt
from skimage import draw

from .. import settings


def add_detector_mask(data_array, mask, fill_value = np.nan, plot=False):
    """Applies a detector mask based on a boolean array."""
    # Step 1: Expand the 2D mask to 3D for broadcasting
    # This ensures the mask can be applied to each 2D image

    #print(f"Number of bad pixels = {np.nansum(mask)}")
    mask_3d = np.broadcast_to(mask, data_array.shape)

    # Step 2: Apply the mask across the 3D array, replacing values where mask == 1 with np.nan
    masked_data = np.where(mask_3d != 0, fill_value, data_array)
    #print(f"Number of nan values in single image is {np.sum(np.isnan(masked_data[0]))}")

    if plot==True:
        test = masked_data[0]
        plt.figure(figsize=settings.FIGSIZE)
        plt.subplot(1, 3, 1)
        plt.imshow(test, cmap='jet')
        plt.xlabel('Pixel')
        plt.ylabel('Pixel')
        plt.title('Linear Scale(data)')

        plt.subplot(1, 3, 2)
        plt.imshow(np.log(test), cmap='jet')
        plt.xlabel('Pixel')
        plt.ylabel('Pixel')
        plt.title('Log Scale(data)')

        plt.subplot(1, 3, 3)
        plt.hist(test.reshape(-1), bins=30, edgecolor="r", histtype="bar", alpha=0.5)
        plt.xlabel('Pixel Intensity')
        plt.ylabel('Pixel Number')
        plt.title('Hist of the pixel intensity(data)')
        plt.yscale('log')
        plt.tight_layout()
        plt.show()

    return masked_data


def mask_generator_alg(image, fill_value=np.nan, add_rectangular=False, plot=False):
    """
    Generate mask to cover unwanted area

    ARGUMENTS:

    image : 2D array
        Diffraction pattern.

    OPTIONAL ARGUMENTS: 

    fill_value : int, float, or nan, optional
        Value that use to fill the area of the mask. The default is np.nan.
    add_rectangular : boolean, optional
        Additional mask with rectangular shape. The default is True. Uses global variables to define the shape of the rectangle
    showingfigure : boolean, optional
        Show figure of the result of applied masks. The default is False.

    GLOBAL VARIABLES:

    MASK_CENTER (1d array, tuple, or list that contains only two values):
        Center for generating mask cover unscattered electron beam.
    MASK_RADIUS (int):
        Radius of the mask.
    ADDDED_MASK (list of 3-value-lists):
        Additional masks. Input gonna be [[x-center, y-center, radius], [...], ...] The default is [].
    REC_LENGTH (int):
        length of the rectangle in the vertical direction
    REC_EXTENT (tuple of ints):
        defines the length and width of the rectangle


    RETURNS:
    
    mask (binary 2D array):
        Result of all the masks in an image.

    """

    mask = np.ones(image.shape)
    rows, cols = draw.disk((settings.MASK_CENTER[1], settings.MASK_CENTER[0]), settings.MASK_RADIUS, shape=mask.shape)
    mask[rows, cols] = fill_value

    if len(settings.ADDED_MASK) == 0:
        pass
    else:
        for i in settings.ADDED_MASK:
            rows, cols = draw.disk((i[1], i[0]), i[2], shape=mask.shape)
            mask[rows, cols] = fill_value

    # retangular mask
    if add_rectangular == True:
        if settings.REC_LENGTH is None or settings.REC_EXTENT is None:
            raise ValueError("add_rectangular=True needs the settings REC_LENGTH and REC_EXTENT")
        rr, cc = draw.rectangle((0, settings.REC_LENGTH), extent=settings.REC_EXTENT, shape=image.shape)  # (0,535) for iodobenzene
        mask[rr, cc] = fill_value
        # 515

    if plot == True:
        fig, axs = plt.subplots(1, 3, figsize=settings.FIGSIZE)

        # First subplot: Mean of Unmasked Data Array
        axs[0].imshow(image)
        axs[0].set_title("Mean of Unmasked Data Array")
        cbar = plt.colorbar(axs[0].imshow(image), ax=axs[0])
        cbar.ax.set_ylabel('Intensity')

        masked_data = mask*image
        # Second subplot: Mean of Masked Data Array
        axs[1].imshow(masked_data)
        axs[1].set_title("Mean of Masked Data Array")
        cbar = plt.colorbar(axs[1].imshow(masked_data), ax=axs[1])
        cbar.ax.set_ylabel('Intensity')

        # Third subplot: Contour map of average data
        x = np.arange(300, 700)
        y = np.arange(300, 700)
        X, Y = np.meshgrid(y, x)
        pc = axs[2].pcolormesh(x, y, np.log(masked_data[300:700, 300:700]), shading='auto')
        cs = axs[2].contour(X, Y, np.log(masked_data[300:700, 300:700]), levels=20, colors='w')
        axs[2].set_title('Contour map of average data')
        cbar = fig.colorbar(pc, ax=axs[2])
        cbar.ax.set_ylabel('Log(Intensity)')

        # Adjust layout to prevent overlap
        plt.tight_layout()

        # Show the combined figure
        plt.show()

    return mask


def apply_mask(data_array, fill_value=np.nan, add_rectangular=False, plot=False, print_vals=False):  
    """ Applies a mask to individual images in the data array.

    ARGUMENTS:

    data_array (array):
        2D or 3D array of an image or images.

    OPTIONAL ARUGMENTS:

    fill_value (int, float, or nan):
        Default set to np.nan. Value used to fill the area of the mask.
    add_rectangular (boolean)
        The default is True. Adds an additional mask with rectangular shape. 
    plot (boolean):
        Default set to False. When true, plots a figure with the original data, the masked data, and a contour map of the data
    print_vals (boolean):
        Default set to False. When true, prints the values at each contour line. Useful for setting global variables

    GLOBAL VARIABLES:

    MASK_CENTER : 1D array, tuple, or list that contains only two values
        Center for generating mask cover unscattered electron beam.
    MASK_RADIUS : int
        Radius of the mask.
    ADDED_MASK : list of 3-value-lists, optional
        Additional masks. Input gonna be [[x-center, y-center, radius], [...], ...] The default is [].

    RETURNS:

    mask : binary 2D array
        Result of all the masks in an image.

    """

    if len(data_array.shape) == 2:
        masked_data = data_array * mask_generator_alg(data_array, fill_value, add_rectangular)

        if plot == True:
            fig, axs = plt.subplots(1, 3, figsize=settings.FIGSIZE)

            # First subplot: Mean of Unmasked Data Array
            axs[0].imshow(data_array)
            axs[0].set_title("Mean of Unmasked Data Array")
            cbar = plt.colorbar(axs[0].imshow(data_array), ax=axs[0])
            cbar.ax.set_ylabel('Intensity')

            # Second subplot: Mean of Masked Data Array
            axs[1].imshow(masked_data)
            axs[1].set_title("Mean of Masked Data Array")
            cbar = plt.colorbar(axs[1].imshow(masked_data), ax=axs[1])
            cbar.ax.set_ylabel('Intensity')

            # Third subplot: Contour map of average data
            x = np.arange(300, 700)
            y = np.arange(300, 700)
            X, Y = np.meshgrid(y, x)
            pc = axs[2].pcolormesh(x, y, np.log(masked_data[300:700, 300:700]), shading='auto')
            cs = axs[2].contour(X, Y, np.log(masked_data[300:700, 300:700]), levels=20, colors='w')
            axs[2].set_title('Contour map of average data')
            cbar = fig.colorbar(pc, ax=axs[2])
            cbar.ax.set_ylabel('Log(Intensity)')

            # Retrieve and print the intensity values of the contour lines
            if print_vals == True:
                intensity_values = np.exp(cs.levels)
                for value in intensity_values:
                    print(f"Intensity value: {value:.2f}")

            # Adjust layout to prevent overlap
            plt.tight_layout()

            # Show the combined figure
            plt.show()
        
    if len(data_array.shape) == 3:
        mean_data = np.nanmean(data_array, axis=0)
        masked_data = data_array * mask_generator_alg(mean_data, fill_value, add_rectangular)
        masked_mean = np.nanmean(masked_data, axis=0)

        if plot == True:
            fig, axs = plt.subplots(1, 3, figsize=settings.FIGSIZE)

            # First subplot: Mean of Unmasked Data Array
            axs[0].imshow(mean_data)
            axs[0].set_title("Mean of Unmasked Data Array")
            cbar = plt.colorbar(axs[0].imshow(mean_data), ax=axs[0])
            cbar.ax.set_ylabel('Intensity')

            # Second subplot: Mean of Masked Data Array
            axs[1].imshow(masked_mean)
            axs[1].set_title("Mean of Masked Data Array")
            cbar = plt.colorbar(axs[1].imshow(masked_mean), ax=axs[1])
            cbar.ax.set_ylabel('Intensity')

            # Third subplot: Contour map of average data
            x = np.arange(300, 700)
            y = np.arange(300, 700)
            X, Y = np.meshgrid(y, x)
            pc = axs[2].pcolormesh(x, y, np.log(masked_mean[300:700, 300:700]), shading='auto')
            cs = axs[2].contour(X, Y, np.log(masked_mean[300:700, 300:700]), levels=20, colors='w')
            axs[2].set_title('Contour map of average data')
            cbar = fig.colorbar(pc, ax=axs[2])
            cbar.ax.set_ylabel('Log(Intensity)')

            # Retrieve and print the intensity values of the contour lines
            if print_vals == True:
                intensity_values = np.exp(cs.levels)
                for value in intensity_values:
                    print(f"Intensity value: {value:.2f}")

            # Adjust layout to prevent overlap
            plt.tight_layout()

            # Show the combined figure
            plt.show()

    return masked_data
