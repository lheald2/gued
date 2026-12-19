"""Radial outliers, filling and median filtering, and the azimuthal average."""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.ndimage import median_filter
from functools import partial

from .. import settings
from ..utils.parallel import process_pool
from ..reduction.normalize import normalize_to_baseline


def cart2pol(x, y): 
    """Converts cartesian x,y coordinates to polar coordinates of r, theta."""
    r = np.sqrt(x**2 + y**2)
    theta = np.arctan2(y, x)
    return r, theta


def preprocess_for_azimuthal_checking(center, dat):
    """Preprocesses the data by creating a meshgrid based on the center and shape of the original image, converts the meshgrid to polar
    coordinates to get a list of radial values then returns the length of x (int) and the r values (1d array)."""
    w, h = dat.shape
    xmat, ymat = np.meshgrid(np.arange(0,w,1)-center[0],np.arange(0,h,1)-center[1])
    rmat, _ = cart2pol(xmat, ymat)
    rmat = np.around(rmat)
    dat = dat.astype(float)
    xlength = int(np.amax([np.amax(abs(xmat)),np.amax(abs(ymat))]))
    
    return xlength, rmat


def cleaning_2d_data(center, dat, std_factor=None, fill_value='nan'):
    """Runs the outlier removal algorithm to check for instances of pixels which are outside of the radial average. """
    std_factor = settings.STD_FACTOR if std_factor is None else std_factor
    xlength, rmat = preprocess_for_azimuthal_checking(center, dat)
    res2d = np.copy(dat)
    
    mask_detect = True
    for i in range(xlength):
        roi = np.copy(dat[rmat==int(i+1)])
        if len(roi)==0:
            break
        if int(i+1)>=500:
            break
        # Check the area of mask so the azimuthal integration will ignore that.
        if mask_detect==True:
            if np.sum(np.isnan(roi)) < len(roi):
                mask_detect=False
                
        if mask_detect==False:
            # remove value that higher or lower than correct_factor*standard deviation
            roi = outlier_rev_algo(roi, std_factor=std_factor, fill_value=fill_value)
        
        res2d[rmat==int(i+1)] = np.copy(roi)
    return res2d


def outlier_rev_algo(dat1d, std_factor=None, fill_value = 'nan'):
    std_factor = settings.STD_FACTOR if std_factor is None else std_factor
    index = np.logical_or(dat1d>=np.nanmean(dat1d)+std_factor*np.nanstd(dat1d), dat1d<=np.nanmean(dat1d)-std_factor*np.nanstd(dat1d))
    if fill_value == 'nan':
        dat1d[index] = np.nan
    elif fill_value == 'average':
        dat1d[index] = np.nanmean(dat1d)
    return dat1d


def remove_radial_outliers_pool(data_array, centers, fill_value='nan', plot=False, return_pct=False):
    """
    Removes instances of outlier pixels based on the radial average of the image. Runs the hidden function _remove_radial_outliers in parallel. 
    Works by first converting an individual array to polar coordinates and remaps to create an average image. Then performs a logical check on 
    the original image compared to interpolated image. 
    
    ARGUMENTS: 
    
    data_array (3d array):
        Original data 
    center (list):
        Can either be an average center value of form [x, y] or a list of centers of form [[x1,y1], [x2, y2], ...]

    OPTIONAL ARGUMENTS: 

    plot (boolean):
        default set to False. When true, plots an example of original data, the interpolated average image, and the cleaned image
    return_pct (boolean):
        Default set to False. When true, returns the percentage of pixels removed per image. 

    RETURNS:

    clean_data (3d array):
        data with outliers removed

    """

    clean_data = []
    rmv_count = []
    
    if np.ndim(centers) == 2:
        print("Using all center values")
        print("Removing radial outliers from all data")
        
        # Use partial to include the optional parameter in the cleaning_2d_data function
        cleaning_with_optional_param = partial(cleaning_2d_data, fill_value=fill_value)
        
        with process_pool() as executor:
            # Pass the partially defined function to map
            results = list(executor.map(cleaning_with_optional_param, centers, data_array))
        
        for result in results:
            clean_image = result
            clean_data.append(clean_image)
            rmv = np.isnan(clean_image)
            rmv_count.append(np.sum(rmv) / (len(data_array[0][0]) * len(data_array[0][1])))

    elif np.ndim(centers) == 1 and len(centers) == 2:
        print("Using average center")
        print("Removing radial outliers from all data")
        
        cleaning_with_optional_param = partial(cleaning_2d_data, centers, fill_value=fill_value)
        
        with process_pool() as executor:
            futures = [executor.submit(cleaning_with_optional_param, data) for data in data_array]
            results = [future.result() for future in futures]
        
        for result in results:
            clean_image = result
            clean_data.append(clean_image)
            rmv = np.isnan(clean_image)
            rmv_count.append(np.sum(rmv) / (len(data_array[0][0]) * len(data_array[0][1])))

    else:
        raise ValueError("centers must be one [x, y] pair or one [x, y] per image (shape (N, 2))")

    clean_data = np.array(clean_data)
    rmv_count = np.array(rmv_count)*100

    if plot == True:
        plt.figure(figsize=settings.FIGSIZE)
        plt.subplot(1, 3, 1)
        plt.imshow(data_array[0])
        # plt.xlim(300, 600)
        # plt.ylim(300, 600)
        plt.title("Original Image")

        plt.subplot(1, 3, 2)
        plt.imshow(clean_data[0])
        # plt.xlim(300, 600)
        # plt.ylim(300, 600)
        plt.title("Cleaned Image")

        plt.subplot(1, 3, 3)
        plt.plot(rmv_count)
        plt.title("Percent of nan Values per Image")
        plt.tight_layout()
        plt.show()
    if return_pct == True:
        return clean_data, rmv_count
    else:
        return clean_data


def fill_missing(center, image):
    """
    ARGUMENTS:

    center (tuple):
        center value for the image
    image(2D array):
        image array

    NOTES
    Pchip interpolation: We use scipy.interpolate.PchipInterpolator to fill missing values for the first 200 elements (aziFill[1:200]). 
    We create a mask to identify NaN values and then interpolate only those missing points.
    Nearest interpolation: pandas.Series.fillna(method='nearest') is used for filling NaN values from index 400 onwards with the nearest 
    available values.
    """

    xlength, rmat = preprocess_for_azimuthal_checking(center, image)

    _, azi_fill, _ = azimuthal_integration_alg(center, image) # Azimuthal average with nan values

    # Part 1: Fill missing values in the first 200 elements using 'polynomial'  interpolation
    azi_fill[:200] = pd.Series(azi_fill[:200]).interpolate(method='polynomial', order=1).to_numpy()

    # Part 2: Fill missing values from index 400 onwards using 'nearest' interpolation
    azi_fill[400:] = pd.Series(azi_fill[400:]).interpolate(method='nearest').to_numpy()
    #print(azi_fill.shape)
    new_image = np.copy(image)

    for i in range(xlength):
        roi = np.copy(image[rmat==int(i+1)])
        if len(roi)==0:
            break
        if int(i+1)>=len(azi_fill):
            break
        index = np.isnan(roi)
        #print(index)
        roi[index] = azi_fill[i+1] #fill outliers with interpolated value
        
        new_image[rmat==int(i+1)] = np.copy(roi)
        
    return new_image


def _median_filter(image, kernel_size = 5):
    """
    Applies the scipy.ndimage.median_filter function to the image then returns the filtered image"""

    #corners = (np.median(data_array_1d[-50:, -50:]), np.median(data_array_1d[-50:, :50]), np.median(data_array_1d[:50, -50:]), 
                    #np.median(data_array_1d[:50, :50]))
    #floor = float(np.mean(corners))
    filt_data = median_filter(image, kernel_size)

    return filt_data


def median_filter_pool(data_array, centers, plot=True):
    """Takes in a large 3D array of data and applies the scipy.ndimage.median_filter on them in parallel processing using the hidden function
    _median_filter.

    ARGUMENTS: 

    data_array (3d array):
        array of all images
    
    OPTIONAL ARGUMENTS:

    plot(boolean): Default set to True
        When true, plots an example of the original and of the filtered image

    RETURNS: 
        
    filtered_data (3d array):
        filtered data array of the same size as the input array"""
    
    nan_idx = np.isnan(data_array) # get nan locations in order to replace later
    
    filled_data = []
    
    if np.ndim(centers) == 2:
        print("Using all center values ")
        with process_pool() as executor:
            results = list(executor.map(fill_missing, centers, data_array))
        for result in results:
            filled_data.append(result)

    elif np.ndim(centers) == 1 and len(centers) == 2:
        print("Using average center")
        with process_pool() as executor:
            futures = [executor.submit(partial(fill_missing, centers), data) for data in data_array]
            results = [future.result() for future in futures]

        for result in results:
            filled_data.append(result)

    else:
        raise ValueError("centers must be one [x, y] pair or one [x, y] per image (shape (N, 2))")

    filled_data = np.array(filled_data)
    print("Done filling nan values, starting median filter")
    
    filtered_data = []
    with process_pool() as executor:
        results = executor.map(_median_filter, filled_data)
        
    for result in results:
        filtered_data.append(result)
    
    filtered_data = np.array(filtered_data)

    filtered_data[nan_idx] = np.nan # replace bad pixels with nan after applying median filter

    if plot == True:
        plt.figure(figsize=settings.FIGSIZE)
        plt.subplot(1,3,1)
        plt.imshow(data_array[0])
        plt.title("Original Image")

        plt.subplot(1,3,2)
        plt.imshow(filled_data[0])
        plt.title("Interpolated Image")
        
        plt.subplot(1,3,3)
        plt.imshow(filtered_data[0])
        plt.title("Filtered Image")
        plt.show()

    return filtered_data


def azimuthal_integration_alg(center, image, max_azi=450):
    """
    Generate 1D data from 2D image using azimuthal integration.
    1D data must be clean before applying azimuthal integration.

    Parameters
    ----------
    dat : 2D array
        Diffration pattern (result after background subtraction and masking).
    center : list, 1D array, or tuple that containt only two values
        Center of the image.

    Returns
    -------
    Three 1D array: 
        1: s (length from the center corresponding to each value)
        2: azimuthal data
        3: standard deviation of azimuthal data

    """
    
    xlength, rmat = preprocess_for_azimuthal_checking(center, image)
    #azi_dat, azi_err, s0 = [], [], []

    azi_dat = np.full(max_azi, np.nan)
    azi_err = np.full(max_azi, np.nan)
    s0 = np.full(max_azi, np.nan)
    #dat[dat<-300] = np.nan
    
    mask_detect = True
    for i in range(xlength):
        roi = np.copy(image[rmat==int(i+1)])
        if len(roi)==0:
            break
        
        if int(i+1)>= max_azi:
            break
        # Check the area of mask so the azimuthal integration will ignore that.
        if mask_detect==True:
            if np.sum(np.isnan(roi)) < len(roi):
                mask_detect=False
                
        if mask_detect==False:
            #s0.append(i+1)
            s0[i+1] = i+1
            #azi_dat.append(np.nanmean(roi))
            azi_dat[i+1] = np.nanmean(roi)
            #azi_err.append(np.nanstd(roi)/np.sqrt(abs(np.nansum(roi))))
            azi_err[i+1]=np.nanstd(roi)/np.sqrt(abs(np.nansum(roi)))

    return np.array(s0), np.array(azi_dat), np.array(azi_err)


def get_azimuthal_average_pool(data_array, centers, normalize=False, plot=False, return_info=False):
    """
    Code for getting the azimuthal average of each image for a given center. 

    ARGUMENTS:

    data_array (3d array):
        array of images which will be integrated over. 
    centers (list):
        Can be either a list with length two of [cx, cy] or a list of lists i.e., [[cx1, cy1], [cx2, cy2]...] which define the center positions

    OPTIONAL ARGUMENTS:

    normalize (boolean):
        Default set to False. When true, runs the normalize_to_baseline function
    plot (boolean):
        Default set to False. When true, plots an example of the azimuthally averaged data

    RETURNS:

    average_data (2d array):
        Integrated averages for each image
    std_data (2d array):
        Standard deviations associated with integrated average. 
    """
    average_data = []
    std_data = []
    s_ranges = []

    if np.ndim(centers) == 2:
        print("Using all center values ")
        print("Calculating azimuthal average for all data")
        with process_pool() as executor:
            # Zip the arrays together and submit to the executor
            results = list(executor.map(azimuthal_integration_alg, centers, data_array))
        for result in results:
            s, ave, std = result
            average_data.append(ave)
            std_data.append(std)
            s_ranges.append(s)

    elif np.ndim(centers) == 1 and len(centers) == 2:
        print("Using average center")
        print("Calculating azimuthal average for all data")
        with process_pool() as executor:
            futures = [executor.submit(partial(azimuthal_integration_alg, centers), data) for data in data_array]
            results = [future.result() for future in futures]
        min_azi = 500
        for result in results:
            s, ave, std = result
            if len(ave) < min_azi:
                min_azi=len(ave)
                print(f"maximum value previously: {min_azi} -- length of array: {len(ave)}")
            average_data.append(ave)
            std_data.append(std)
            s_ranges.append(s)

    else:
        raise ValueError("centers must be one [x, y] pair or one [x, y] per image (shape (N, 2))")

    average_data = np.array(average_data)
    std_data = np.array(std_data)

    if normalize == True:
        norm_data, norm_factors = normalize_to_baseline(average_data, return_factor=True)
        average_data = norm_data


    if plot == True:
        plt.figure(figsize=settings.FIGSIZE)
        plt.subplot(1,3,1)
        plt.plot(average_data[0])
        plt.title("Example of Azimuthal Average")
        
        plt.subplot(1,3,2)
        fit_line = np.linspace(np.nanmax(np.log(average_data[0])), np.nanmin(np.log(average_data[0])), len(average_data[0]))
        #print(fit_line)
        plt.plot(np.log(average_data[0]))
        plt.plot(fit_line, color='k')
        plt.title("Example of log Azimuthal Average")

        plt.subplot(1,3,3)
        plt.plot(norm_factors)
        plt.title("Normalization Factors")
        plt.tight_layout()
        plt.show()
    
    if return_info == True:
        return average_data, std_data, norm_factors
    else:
        return average_data, std_data
