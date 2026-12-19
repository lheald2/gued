"""Polynomial baseline and bandpass filter for dI/I."""

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

from .. import settings


def poly_fit(data_array, x_vals, degree = 2, plot=True, return_baseline=False):
    """
    Calculates a polynomial fit of the data_array with respect to the x_vals. 

    ARGUMENTS:

    data_array (1d or 2d array):
        1d or 2d data array to be fit, normally used on the dI/I or dI values after azimuthal averaging. Code checks the shape of the array
    x_vals (1d array):
        list of x values related to the data array (i.e., s values)

    OPTIONAL ARGUMENTS:

    degree (int):
        default set to True. Defines the degree of the polynomial used for fitting
    return_baseline (boolean):
        default set to False. When true, returns both the corrected data and the calculated baseline
    
    RESULTS:
    
    corrected_data (2d array):
        input 2d array - calculated baselines
    baselines (2d array):
        calculated baseline for each data set in the array. Only returned when return_baseline == True
    
    """

    if len(data_array.shape) == 2:
        baseline2d = []
        for i in range(len(data_array)):
            temp_data = np.copy(data_array[i])
            idx_nan = ~np.isnan(temp_data)
            coeff = np.polyfit(x_vals[idx_nan],temp_data[idx_nan], degree)
            baseline = np.polyval(coeff,x_vals)
            baseline2d.append(baseline)

        baseline2d = np.array(baseline2d)
        corrected_data = data_array - baseline2d
        
    elif len(data_array.shape) == 1:
        temp_data = data_array
        idx_nan = ~ np.isnan(temp_data)
        coeff = np.polyfit(x_vals[idx_nan], temp_data[idx_nan], degree)
        baseline2d = np.polyval(coeff, x_vals)
        
        corrected_data = data_array - baseline2d
    else:
        print("Data Array must be 1D or 2D array")

    if plot == True:
        plt.figure(figsize=settings.FIGSIZE)
        plt.subplot(1,2,1)
        plt.plot(data_array[1])
        plt.plot(baseline2d[1])
        plt.xlabel("pixel")
        plt.title("delta I/I original with fit line")

        plt.subplot(1,2,2)
        plt.plot(corrected_data[1])
        plt.xlabel("pixel")
        plt.title("delta I/I corrected")

        plt.tight_layout()
        plt.show()

    if return_baseline == True:
        return corrected_data, baseline2d
    else:
        return corrected_data


def bandpass_filter(data_array, ds, min_freq=0.001, max_freq=5, order = 4, plot=False):
    """
    Applies a bandpass filter to the input data to get rid of noise based on the minimum and maximum frequency using the scipy.signal.butter
    function. Min and Max frequencies can be estimated by the inverse of the bond lengths..?
    
    ARGUMENTS:

    data_array (array):
        1D or 2D array of data which will be bandpass filtered
    ds (float):
        s calibration value (or another value representing sampling rate)

    OPTIONAL ARGUMENTS:

    min_freq (float > 0):
        Default set to 0.001. Minimum value in the bandpass filter.
    max_freq (float > min_freq):
        Default set to 5. Maximum value for the bandpass filter.
    order (int):
        Default set to 4. Order of the butter bandpass filter. Higher-order filters will have a sharper cutoff but may introduce more 
        ripple or distortion in the passband. Lower-order filters will have a gentler transition and may be more stable.
    plot (boolean):
        Default set to False. When true, plots before and after filtering

    RETURNS:
    
    filtered_data (array):
        Array with the same shape as the input data_array with the bandpass filter applied. 
    """
    fs = 1 / ds
    nyquist = 0.5 * fs
    low = min_freq/nyquist
    high = max_freq/nyquist

    # Set up filter
    b, a = signal.butter(order, [low, high], btype='band')

    if len(data_array.shape)==2:
        filtered_data = []
        for i in range(len(data_array)):
            filtered_temp = signal.filtfilt(b, a, data_array[i][25:])
            filtered_data.append(filtered_temp)
        filtered_data = np.array(filtered_data)
        print(filtered_data)

        if plot == True:
            plt.figure(figsize=settings.FIGSIZE)
            plt.subplot(2,1,1)
            plt.plot(data_array[1])
            plt.title("Original Data")

            plt.subplot(2,1,2)
            plt.plot(filtered_data[1])
            plt.title("Bandpass Filtered Data")
            plt.tight_layout()
            plt.show()
            
    elif len(data_array.shape)==1:
        filtered_data = signal.filtfilt(b, a, data_array)

        if plot == True:
            plt.figure(figsize=settings.FIGSIZE)
            plt.subplot(2,1,1)
            plt.plot(data_array)
            plt.title("Original Data")

            plt.subplot(2,1,2)
            plt.plot(filtered_data)
            plt.title("Bandpass filtered Data")
            plt.tight_layout()
            plt.show()

    return filtered_data
