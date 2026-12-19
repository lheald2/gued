"""Diffraction center finding."""

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import concurrent.futures
import matplotlib.patches as patches
from skimage.filters import threshold_otsu
from skimage.morphology import closing
from skimage.morphology import disk
from skimage.segmentation import clear_border
from skimage.measure import label
from skimage.measure import regionprops_table
from skimage import util

from .. import settings
from .mask import mask_generator_alg


def remove_based_on_center(centers, data_array, stage_positions, std_factor=2, plot=False):
    """ TODO ADD DOC STRING """
    centers = np.array(centers)
    center_ave = np.mean(centers, axis=0)
    center_std = np.nanstd(centers, axis=0)
    init_length = len(data_array)
    
    # Use np.logical_and for element-wise logical AND
    good_idx = np.where(
        np.logical_and(
            np.abs(centers[:, 0] - center_ave[0]) < (std_factor * center_std[0]),
            np.abs(centers[:, 1] - center_ave[1]) < (std_factor * center_std[1])
        )
    )[0]

    print(good_idx.shape)
    print(np.sum(good_idx))
    new_array = data_array[good_idx]
    new_stage_positions = stage_positions[good_idx]
    new_centers = centers[good_idx]

    print(init_length - len(new_array), " number of files removed from ", init_length, " initial files")

    if plot:
        plt.figure(figsize=settings.FIGSIZE)

        plt.subplot(1, 2, 1)
        plt.plot(new_centers[:, 0], '-d', label='New Centers')
        plt.plot(centers[:, 0], label='Original Centers')
        plt.axhline(y=center_ave[0], color='k', linestyle='-', linewidth=1, label="mean")
        plt.axhline(y=center_ave[0] - (3 * center_std[0]), color='r', linestyle='-', linewidth=0.5, label="min")
        plt.axhline(y=center_ave[0] + (3 * center_std[0]), color='r', linestyle='-', linewidth=0.5, label="max")
        plt.xlabel('Pixel Index')
        plt.ylabel('Center x Values')
        plt.legend()
        plt.title('New x Centers')

        plt.subplot(1, 2, 2)
        plt.plot(new_centers[:, 1], '-d', label='New Centers')
        plt.plot(centers[:, 1], label='Original Centers')
        plt.axhline(y=center_ave[1], color='k', linestyle='-', linewidth=1, label="mean")
        plt.axhline(y=center_ave[1] - (3 * center_std[1]), color='r', linestyle='-', linewidth=0.5, label="min")
        plt.axhline(y=center_ave[1] + (3 * center_std[1]), color='r', linestyle='-', linewidth=0.5, label="max")
        plt.xlabel('Pixel Index')
        plt.ylabel('Center y Values')
        plt.legend()
        plt.title('New y Centers')

        plt.tight_layout()
        plt.show()

    return new_array, new_stage_positions, new_centers


def finding_center_alg(image, plot=False, title='Reference Image'):
    """
    Algorithm for finding the center of diffraction pattern

    ARGUMENTS:
    
    data_array : 2D array
        Diffraction pattern.

    OPTIONAL ARGUMENTS:

    thresh_input (float):
        Default set to 0. When zero, the threshold value is calculated using threshold_otsu from scikit-images. Often doesn't work
    plot : boolean, optional
        Show figure of the result of center finding. The default is False.
    title : str, optional
        Title of the figure. The default is 'Reference image'.


    GLOBAL VARIABLES:

    DISK_RADIUS : int, optional
        Generates a flat, disk-shaped footprint. The default is 3.
    CENTER_GUESS : tuple contains 2 values, optional
        Guessing center position to generate temporary mask. The default is (532, 520).
    RADIUS_GUESS : int, optional
        Guessing radius of the temporary mask. The default is 80.

    RETURNS
    
    center_x : int
        Center value on x axis.
    center_y : int
        Center value of y axis.
    radius : int
        Radius of ring used for finding center.

    """

    if settings.THRESHOLD == 0:
        thresh = threshold_otsu(image)
    else:
        thresh = settings.THRESHOLD

    cxt, cyt = [], []
    ## apply median filter to help
    image = signal.medfilt2d(image, kernel_size=9)
    for th in [1]:
        thresh *= th
        mask_temp = mask_generator_alg(image, fill_value=False,
                                       add_rectangular=False)
        mask_temp = util.invert(mask_temp.astype(bool))
        bw = closing(image > thresh, disk(
            settings.DISK_RADIUS))  # Return grayscale morphological closing of an image. Square(): generate the footprint to close the gap between data points
        cleared = clear_border(bw + mask_temp)
        label_image = label(cleared)
        props = regionprops_table(label_image, properties=('centroid',
                                                           'axis_major_length',
                                                           'axis_minor_length'))
        dia = np.array([props['axis_major_length'], props['axis_minor_length']])
        dia = np.mean(dia, axis=0)
        radius = np.amax(dia) / 2
        idx = np.where(dia == np.amax(dia))[0][0]
        cxt.append(props['centroid-1'][idx])
        cyt.append(props['centroid-0'][idx])

    center_x = np.mean(cxt)
    center_y = np.mean(cyt)

    if plot == True:
        fig, (ax1, ax2, ax3) = plt.subplots(nrows=1, ncols=3, figsize=settings.FIGSIZE)
        ax1.imshow(image)
        ax2.imshow(label_image)
        ax3.imshow(bw)

        for cc in range(len(cxt)):
            circ = patches.Circle((cxt[cc], cyt[cc]), radius, linewidth=1, edgecolor="r", facecolor="none",
                                  linestyle='--')
            ax1.add_patch(circ)
            circ = patches.Circle((cxt[cc], cyt[cc]), radius, linewidth=2, edgecolor="r", facecolor="none")
            ax2.add_patch(circ)
            circ = patches.Circle((cxt[cc], cyt[cc]), radius, linewidth=2, edgecolor="r", facecolor="none")
            ax3.add_patch(circ)

        for ax in (ax1, ax2, ax3):
            ax.get_xaxis().set_visible(False)
            ax.get_yaxis().set_visible(False)
        ax1.set_title(title, fontsize=10)
        ax2.set_title("Center [X = " + str(center_x) + ", Y = " + str(center_y) + "]", fontsize=10)
        ax3.set_title("Binary image", fontsize=20)

        ax1.axvline(center_x, linestyle='--', lw=1, color='tab:red')
        ax1.axhline(center_y, linestyle='--', lw=1, color='tab:red')

        ax2.axvline(center_x, linestyle='--', lw=2, color='tab:red')
        ax2.axhline(center_y, linestyle='--', lw=2, color='tab:red')

        plt.tight_layout()
        plt.show()

    return center_x, center_y, radius, thresh


def find_center_pool(data_array, plot=True, print_stats=False):
    """ Finds center of each image in the data array using concurrent.futures.ThreadPoolExecutor to quickly process
    many data files.

    ARGUMENTS:

    data_array (ndarray): 
        array of image like data with shape Nx1024x1024

    OPTIONAL ARGUMENTS:

    plot (boolean): 
        Default is set to True. When true, plots an image of the values for center_x and center_y with respect to pixel number
    print_stats (boolean): 
        Default is set to True. Prints the average value for center_x and center_y and prints the percent failure rate.

    GLOBAL VARIABLES:

    CENTER_GUESS (tuple): 
        initial guess for center position
    RADIUS_GUESS (int): 
        initial guess for the radius
    DISK_RADIUS (int): 
        value for disk radius used in mapping

    RETURNS:

    center_x (array):
        One-dimensional array of x values for the center position of each image
    center_y (array): 
        One-dimensional array of y values for the center position of each image"""

    center_x = []
    center_y = []
    radii = []
    thresholds = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=settings.MAX_PROCESSORS) as executor:
        results = executor.map(finding_center_alg, data_array)

    for result in results:
        cx, cy, radius, thresh = result
        center_x.append(cx)
        center_y.append(cy)
        radii.append(radius)
        thresholds.append(thresh)

    center_x = np.array(center_x)
    center_y = np.array(center_y)
    radii = np.array(radii)
    thresholds = np.array(thresholds)
    if plot == True:
        plt.figure(figsize=settings.FIGSIZE)
        plt.subplot(2, 2, 1)
        plt.plot(center_x[:])
        plt.title("X values for Centers")
        plt.xlabel("Image Number")
        plt.ylabel("Pixel Value")

        plt.subplot(2, 2, 2)
        plt.plot(center_y[:])
        plt.title("Y values for Centers")
        plt.xlabel("Image Number")
        plt.ylabel("Pixel Value")

        plt.subplot(2,2,3)
        plt.plot(radii[:])
        plt.title("Radii found during center finding")
        plt.xlabel("Image Number")
        plt.ylabel("Radius")

        plt.subplot(2,2,4)
        plt.plot(thresholds[:])
        plt.title("Threshold Values")
        plt.xlabel("Image Number")
        plt.ylabel("Thresholds")

        plt.tight_layout()
        plt.show()

    if print_stats == True:
        x_ave = np.mean(center_x[np.where(center_x != settings.CENTER_GUESS[0])[0]])
        y_ave = np.mean(center_y[np.where(center_y != settings.CENTER_GUESS[1])[0]])
        center_x[np.where(center_x == settings.CENTER_GUESS[0])[0]] = x_ave
        center_y[np.where(center_y == settings.CENTER_GUESS[1])[0]] = y_ave
        center_ave = x_ave, y_ave
        print(r'Averaged ctr is ' + str(center_ave))
        fail_count = np.count_nonzero(np.array(center_x) == settings.CENTER_GUESS[0])

        print(
            f"Percentage of images where the center finding failed (i.e., found the guess value): {fail_count / len(data_array) * 100}")
    return center_x, center_y
