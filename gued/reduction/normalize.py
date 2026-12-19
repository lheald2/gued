"""Normalization of azimuthal averages."""

import numpy as np




def normalize_to_baseline(data_array2d, min_val=50, max_val=100, return_factor=False):
    """
    Normalizes a 2d data set based on the average of the data between the min_val and the max_val

    ARGUMENTS:

    data_array2d (2d array):
        azimuthally averaged 2d data with shape of length unique stage positons vs maximum s distance
    
    OPTIONAL ARGUMENTS:

    min_val (int): 
        Default set to 50. Defines the minimum point for normalization range
    max_val (int): 
        Default set to 100. Defines the maximum point for normalization range

    RESULTS:

    data_norm (2d array):
        normalized array of azimuthally averaged data with same shape as data_array2d
            
    """

    data_array2d = np.array(data_array2d, dtype=float)  # work on a copy; never write NaN into the caller's array
    data_array2d[:, :25] = np.nan
    data_mean = np.nanmean(data_array2d, axis=0)
    norm_factor = np.nansum(data_mean[min_val:max_val])
    data_norm = []
    norm_factors = []
    for i in range(len(data_array2d)):
        offset = np.nansum(data_array2d[i, min_val:max_val])
        norm = data_array2d[i] * (norm_factor / offset)
        data_norm.append(norm)
        norm_factors.append((norm_factor / offset))

    data_norm = np.array(data_norm)
    norm_factors = np.array(norm_factors)

    if return_factor == True:
        return data_norm, norm_factors
    else:
        return data_norm


def normalize_to_range(data_array, min_val = -1, max_val=1):
    """ Normalizes a 2d array so that it falls within the defined minimum value and maximum value. 
    
    ARGUMENTS:
    
    data_array (2d array):
        array of data such as the azimuthally averaged data with respect to stage position
        
    OPTIONAL ARGUMENTS:
    
    min_val (int):
        Default set to -1. Minimum value that the new data should be within
    max_val (int):
        Default set to 1. Maximum value that the new data should be within

    RETURNS:

    data_norm (2d array):
        new data that falls within minimum and maximum values with the same shape as the input array. 

    """

    data_norm = []

    for i in range(len(data_array)):
        norm = (max_val - min_val)*(data_array[i] - np.nanmin(data_array[i]))/(np.nanmax(data_array[i]) - np.nanmin(data_array[i])) + min_val
        data_norm.append(norm)
    
    return np.array(data_norm)
