"""Experimental sM and PDF, baselines, zero-crossing background and s calibration."""

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import scipy.interpolate as interp
from scipy.ndimage import gaussian_filter
from scipy.optimize import curve_fit
import scipy.stats

from . import form_factors
from .iam import get_I_from_xyz, get_sM_and_PDF_from_I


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
        if plot == True:
            plt.figure()
            plt.subplot(1,2,1)
            plt.plot(data_array[0])
            plt.plot(baseline2d[0])
            plt.xlabel("pixel")
            plt.title("delta I/I original with fit line")

            plt.subplot(1,2,2)
            plt.plot(corrected_data[0])
            plt.xlabel("pixel")
            plt.title("delta I/I corrected")

            plt.tight_layout()
            plt.show()
        
    elif len(data_array.shape) == 1:
        temp_data = data_array
        idx_nan = ~ np.isnan(temp_data)
        coeff = np.polyfit(x_vals[idx_nan], temp_data[idx_nan], degree)
        baseline2d = np.polyval(coeff, x_vals)
        
        corrected_data = data_array - baseline2d

        if plot == True:
            plt.figure()
            plt.subplot(1,2,1)
            plt.plot(data_array)
            plt.plot(baseline2d)
            plt.xlabel("pixel")
            plt.title("delta I/I original with fit line")

            plt.subplot(1,2,2)
            plt.plot(corrected_data)
            plt.xlabel("pixel")
            plt.title("delta I/I corrected")

            plt.tight_layout()
            plt.show()
    else:
        print("Data Array must be 1D or 2D array")

    if return_baseline == True:
        return corrected_data, baseline2d
    else:
        return corrected_data


def fit_high_s(data_array, x_vals, s_range=300, return_baseline=False, plot=False):
    """ 
    Calculates a linear fit to the high s values and subtracts the high s data from that line based on the slope. 
    
    ARGUMENTS:
    
    data_array (array):
        1D or 2D array
    x_vals (1D array):
        x_vals relating to the data_array (i.e., s_exp)
    
    OPTIONAL ARGUMENTS:
    
    s_range (int):
        Default set to 300. Index of the lowest s value to fit. 
    return_baseline (boolean):
        Default set to False. When true, returns the calculated baseline along with the corrected array
    plot (boolean):
        Default set to False. When true, plots a figure showing the baseline with respect to the original data and the new data.
        
    RETURNS:
    
    corrected_data (array):
        array matching the size of the input data_array with the baseline subtracted
    baseline (array):
        calculated baselines. Only returned when return_baseline==True"""

    data_fix = data_array
    if len(data_array.shape) == 2:
        corrected_data = []
        baseline = []
        for i in range(len(data_array)):
            temp_data = data_array[i]
            coeff = np.polyfit(x_vals[s_range:], temp_data[s_range:], 1)
            line = np.polyval(coeff, x_vals[s_range:])
            baseline.append(line)
            data_fix[i, s_range:] = temp_data[s_range:] - line
            corrected_data.append(data_fix[i])
        
        if plot==True:
            plt.figure()
            plt.subplot(2,1,1)
            plt.plot(x_vals, data_array[0])
            plt.plot(x_vals[s_range:], baseline[0])
            plt.title("Original Data with calculated Baseline")
            
            plt.subplot(2,1,2)
            plt.plot(corrected_data[0])
            plt.title("Baseline Subtracted Data")
            plt.show()

            
    elif len(data_array.shape) == 1:
        coeff = np.polyfit(x_vals[s_range:], data_array[s_range:], 1)
        baseline = np.polyval(coeff, x_vals[s_range:])
        data_fix[s_range:] = data_array[s_range:] - baseline
        corrected_data = data_fix
    
        if plot==True:
            plt.figure()
            plt.subplot(2,1,1)
            plt.plot(x_vals, data_array)
            plt.plot(x_vals[s_range:], baseline)
            plt.title("Original Data with calculated Baseline")
            
            plt.subplot(2,1,2)
            plt.plot(corrected_data)
            plt.title("Baseline Subtracted Data")
            plt.show()
    else:
        print("Data Array must be 1D or 2D array")
    
    corrected_data= np.array(corrected_data)

    if return_baseline == True:
        return corrected_data, baseline
    else:
        return corrected_data


def power_fit(data_array, x_vals, return_baseline = False, plot=False):
    """
    Fits the input data to a power function and subracts off the baseline (fit) to flatten data along zero axis. 
    
    ARGUMENTS:

    data_array (array):
        A 1D or 2D data array to be used for finding the power fit
    x_vals (1D array):
        x values associated with the data_array
    
    OPTIONAL ARGUMENTS:
    
    return_baseline (boolean):
        Default set to False. When true, returns both the corrected data and the calculated baselines
    plot (boolean):
        Default set to False. When true, plots and example of the original data with the calculated baseline and the corrected data

    RETURNS:

    corrected_data (array):
        Array of the same shape as input data_array with the calculated baseline subtracted off
    baseline (array):
        Array of the same shape as input data_array containing the calculated baselines (fits) for each data set. Only returned if 
        return_baseline == True
    """
    # Define power function
    def power_function(x, a, b):
        return a * np.power(x, b)

    # Perform the curve fitting
    if len(data_array.shape)==2:
        baseline = []
        for i in range(len(data_array)):
            params, _ = curve_fit(power_function, x_vals, data_array[i])
            a, b = params
            fit = power_function(x_vals, a, b)
            baseline.append(fit)
        baseline = np.array(baseline)
        corrected_data = data_array-baseline

        if plot == True:
            plt.figure()
            plt.subplot(1,2,1)
            plt.plot(data_array[0])
            plt.plot(baseline[0])
            plt.xlabel("pixel")
            plt.title("delta I/I original with fit line")

            plt.subplot(1,2,2)
            plt.plot(corrected_data[0])
            plt.xlabel("pixel")
            plt.title("delta I/I corrected")

            plt.tight_layout()
            plt.show()

    elif len(data_array.shape) == 1:
        params, _ = curve_fit(power_function, x_vals, data_array)
        a, b = params
        baseline = power_function(x_vals, a, b)
        corrected_data = data_array-baseline

        if plot == True:
            plt.figure()
            plt.subplot(1,2,1)
            plt.plot(data_array)
            plt.plot(baseline)
            plt.xlabel("pixel")
            plt.title("delta I/I original with fit line")

            plt.subplot(1,2,2)
            plt.plot(corrected_data)
            plt.xlabel("pixel")
            plt.title("delta I/I corrected")

            plt.tight_layout()
            plt.show()

    else:
        print("Please provide an array of data with a max shape length of 2")

    if return_baseline == True:
        return corrected_data, baseline
    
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
            filtered_temp = signal.filtfilt(b, a, data_array[i])
            filtered_data.append(filtered_temp)
        filtered_data = np.array(filtered_data)

        if plot == True:
            plt.figure()
            plt.subplot(2,1,1)
            plt.plot(data_array[0])
            plt.title("Original Data")

            plt.subplot(2,1,2)
            plt.plot(filtered_data[0])
            plt.title("Bandpass Filtered Data")
            plt.tight_layout()
            plt.show()
            
    elif len(data_array.shape)==1:
        filtered_data = signal.filtfilt(b, a, data_array)

        if plot == True:
            plt.figure()
            plt.subplot(2,1,1)
            plt.plot(data_array)
            plt.title("Original Data")

            plt.subplot(2,1,2)
            plt.plot(filtered_data)
            plt.title("Bandpass filtered Data")
            plt.tight_layout()
            plt.show()

    return filtered_data


def get_exp_sM_PDF(coor, atom_sum, s_exp, dI, freq_filter=False, polyfit=False, degree=2, gauss_filter=False, sigma=1, 
                   powerfit = False, plot=False):
    """
    Calculates the sM and PDF for experimental dI. First, any zero offset at high s is corrected for then the I(atomic) is calculated for
    the appropriate s coordinates relating to the experiment. Then calculates sM and fills in nan values before calculating
    the PDF from the I(atomic). See papers for more details.
    
    ARGUMENTS:
    
    coor (array):
        array of xyz positions for each atom in the molecule 
    atom_sum (int): 
        number of atoms in the molecule
    s_exp (array):
        1D array of s values for the experimental data
    dI (array):
        2D array of dI for each time step in the experiment
    
    OPTIONAL ARGUMENTS:
    
    freq_filter (boolean):
        Default set to False. When true, applies a bandpass filter to the sM to eliminate high frequency noise.
    polyfit (boolean):
        default set to False. When true, applies a polynomial fit to the sM data and subtracts off the background using the poly_fit function
    degree (int):
        Default is set to 2. Degree of the polynomial function used to fit the data
    gauss_filter (boolean):
        Default is set to False. When true, applies a gaussian filter to the sM
    sigma (float):
        Default set to 1.0. Width of the gaussian filter.
    powerfit (boolean):
        Default set to False. When true, fits the sM to a power function of a*x**b and subtracts the baseline.
    plot (boolean):
        default set to False. When true, plots a 2d image (without axes) of the dPDF
    
    RETURNS:

    sM (2D array):
        Calculated delta sM of the input dI
    pdf_exp (2D array):
        Calculated delta pair distribution function
    r (1D array):
        radial distances associated with the PDF
    """

    I_at_all = []
    s_angstrom = form_factors.S_THEORY*1e-10
    ds= s_exp[1]-s_exp[0]  # step size of s 

    for i in range(atom_sum):
        I_atomic = []
        I_at = 0
        amps = form_factors.FORM_FACTORS[int(coor[i,4])]
        #print(amps)
        interp_amps = interp.interp1d(s_angstrom, amps)
        amps_new = interp_amps(s_exp)
        for k in range(len(amps_new)):
            f_new = amps_new[k]
            I_at = np.abs(f_new)**2
            I_atomic.append(float(I_at))
        I_at_all.append(I_atomic)
    I_at = sum(np.array(I_at_all))
    
    sM = s_exp*(dI/I_at)

    if freq_filter == True:
        sM = bandpass_filter(sM, ds)
    if polyfit == True:
        sM = poly_fit(sM, s_exp, degree=degree, plot=True)
    if gauss_filter == True:
        sM = gaussian_filter(sM, sigma=sigma)
    if powerfit == True:
        sM = power_fit(sM, s_exp, plot=True)
    
    sM_new = []   
    # add numbers for nan values           
    for i in range(len(dI)):
        nan_num = sum(np.isnan(dI[i]))+5 # added 5 to pass over low s noise
        sM_temp = sM[i]
        temp_mean = np.nanmean(sM_temp[nan_num:nan_num+5])
        slope = temp_mean/nan_num
        sM_temp[0:nan_num] = np.arange(0,nan_num)*slope
        sM_new.append(sM_temp)
    sM = np.array(sM_new)/np.nanmax(np.array(sM_new))  # Normalized?

    print(f"s calibration value is {ds}")
    rmax=10; # in angstroms
    r=np.linspace(0,rmax,np.round(500))
    damp_const = np.log(0.01)/(-1 * (np.max(s_exp)**2))
    print(f"1/alpha value for damping constant is {1/damp_const}")

    pdf_exp = []
    for i in range(len(sM)):
        # Gaussian damping exp(-alpha s^2) with alpha = damp_const, the same for every delay
        sM_new=sM[i]*np.exp(-damp_const*(s_exp**2))
        #print(len(sM_new))
        fr_temp = []
        for j in range(len(r)):
            fr=np.nansum(sM_new*np.sin(r[j]*s_exp))*ds
            fr_temp.append(fr)
        fr_temp = np.array(fr_temp)
        #print(len(fr_temp))
        pdf_exp.append(fr_temp)
        #     % Calculating fourier transform of theory
    
    pdf_exp = np.array(pdf_exp)

    if plot == True:
        plt.figure()
        plt.pcolor(pdf_exp)
        plt.colorbar()
        plt.show()


    return sM, pdf_exp, r


def remove_nan_from_data(s_exp,I_exp):
    #this function is to cut off nans in the experimental data
    start=0 #the parameter start reveals the end of nans
    for i in range(len(I_exp)):
        if np.isnan(I_exp[i]) or I_exp[i]==0:
            I_exp[i]=0
            start+=1
        else:
            break

    I_exp=I_exp/I_exp.max()
    #normalize experimental data
    #if start==0:
     #   I_exp1=I_exp
      #  s1=s_exp
    #else:
    if start<20:
        start=20
    I_exp1=I_exp[start:]
    s1=s_exp[start:]

    return I_exp1,s1,start


def low_freq_filter(cutoff_freq,s_interval,data):
    fs=1/s_interval
    nyq=0.5*fs
    low=cutoff_freq/nyq
    b,a=signal.butter(5,low,btype='low',analog=False)
    filted_data = signal.filtfilt(b,a,data)
    return filted_data


def find_zeros(I_mol,s):
    #this function is to find the s0 values at which the simulated I_mol equals 0
    zero_count=0
    zeros_max=30 #the total number of zero points should be no larger than this value
    s01=[0 for i in range(zeros_max)]
    for i in range(len(s)-1):
        if I_mol[i]*I_mol[i+1]<=0:
            #s01[zero_count]=s[i]
            s01[zero_count]=(I_mol[i]*s[i+1]-I_mol[i+1]*s[i])/(I_mol[i]-I_mol[i+1])
            zero_count+=1

    s0=s01[0:zero_count]

    return s0


def find_near_zeros(sM,s):
    #it is better to determine near zeros using sM instead of I_mol
    #because I_mol approaches zero at large angles
    zero_count=0
    zeros_max=50 
    s01=[0 for i in range(zeros_max)]
    for i in range(len(s)-1):
        if sM[i]*sM[i+1]<=0 and s[i]>1e-3 and s[i]-s01[zero_count-1]>0.1:
            s01[zero_count]=(sM[i]*s[i+1]-sM[i+1]*s[i])/(sM[i]-sM[i+1])
            zero_count+=1
        if sM[i]*sM[i+1]>0 and abs(sM[i]/sM.max())<0.000001 and s[i]-s01[zero_count-1]>0.1: 
            # abs(sM[i]/sM.max())<0.001 decides whether the point satisfies 'near zero'
            # set a number much smaller than 0.001 if three zeros are too close to each other
            # s[i]-s01[zero_count-1]>0.1 zeros too close to another are discarded
            s01[zero_count]=s[i]
            zero_count+=1

    s0=s01[0:zero_count]
    return s0


def get_I_exp_at_zeros(s_exp,I_exp,s0):
    m=0
    filted_I_exp=low_freq_filter(1.5,s_exp[1]-s_exp[0],I_exp)
    I_0=[0 for i in range(len(s0))]
    for i in range(len(s_exp)-1):
        if abs(s_exp[i]-s0[m])<3e-4:
            I_0[m]=filted_I_exp[i]
            m+=1
            if m==len(s0):
                break
        elif abs(s_exp[i+1]-s0[m])<3e-4:
            I_0[m]=filted_I_exp[i]
            m+=1
            if m==len(s0):
                break
        elif s_exp[i]<s0[m] and s_exp[i+1]>s0[m]:
            I_0[m]=(filted_I_exp[i+1]-filted_I_exp[i])/(s_exp[i+1]-s_exp[i])*(s0[m]-s_exp[i+1])+filted_I_exp[i+1]
            m+=1
            if m==len(s0):
                break
    return I_0


def fit_every_3_points(s0,I_0,s_exp):
    A=np.empty(len(s0)-2)
    B=np.empty(len(s0)-2)
    C=np.empty(len(s0)-2)
    I_frag=np.empty((len(s0)-2,len(s_exp)))
    for i in range(len(s0)-2):
        s1=s0[i]
        s2=s0[i+1]
        s3=s0[i+2]
        g1=np.log(I_0[i])
        g2=np.log(I_0[i+1])
        g3=np.log(I_0[i+2])
    
        alpha1=(g2-g1)/(g3-g1)
        alpha2=(g3-g1)/(g3-g2)
        c=np.linspace(-3,3,800)
        h=alpha1*(s3**c-s1**c)-s2**c+s1**c+alpha2*(s3**c-s2**c)-s3**c+s1**c
        
        c0=find_zeros(h,c)
        c_zero = 0.005 #temp for testing
        for j in c0:
            if abs(j)>0.001:
                c_zero=j

        b=((g2-g1)/(s2**c_zero-s1**c_zero)+(g3-g1)/(s3**c_zero-s1**c_zero))/2
        a=(g1-b*s1**c_zero+g2-b*s2**c_zero+g3-b*s3**c_zero)/3
        A[i]=a
        B[i]=b
        C[i]=c_zero
        I_frag[i]=np.exp(a+b*s_exp**c_zero)
        
    I_fit=[0 for i in range(len(s_exp))]
    m=0
    m_max=len(s0)-1
    for i in range(len(s_exp)):
        if s_exp[i]>=s0[m] and m<m_max:
            m+=1
        if m<=1:
            I_fit[i]=I_frag[0,i]
        if m>=len(s0)-1:
            I_fit[i]=I_frag[m_max-2,i]
        if m>1 and m<len(s0)-1:
            I_fit[i]=I_frag[m-2,i]*(s_exp[i]-s0[m-1])/(s0[m]-s0[m-1])+I_frag[m-1,i]*(s0[m]-s_exp[i])/(s0[m]-s0[m-1])

    return I_fit


def fit_background(s0,I_0,s1):
    def func(x,a,b,c,d):
        return c*np.exp(-a*x**b)+d
    xdata=np.array(s0)
    ydata=np.array(I_0)
    popt,pcov=curve_fit(func,xdata,ydata,p0=[1.3,0.7,1,1],maxfev = 10000,bounds=(0,[3,3,10,10]))
    a=popt[0]
    b=popt[1]
    c=popt[2]
    d=popt[3]
    I_fit=c*np.exp(-a*s1**b)+d
    return I_fit


def rescale_along_y_axis(fstandard,ftoscale):
    fstandard=np.array(fstandard)
    ftoscale=np.array(ftoscale)
    if len(fstandard)!=len(ftoscale):
        print('error! fstandard and ftoscale should have the same length!')
        return
    scale=sum(fstandard**2)/sum(fstandard*ftoscale)
    return ftoscale*scale,scale


def retrieve_PDF(left,right,s_interval1,s_max,coor,atom_sum,damp_const,r_max,I_exp):
    s_exp=np.linspace(0,(len(I_exp)-1)*s_interval1,len(I_exp))
    I,I_at,I_mol, _=get_I_from_xyz(coor,atom_sum, s_val=s_exp)
    I_exp1,s1,start=remove_nan_from_data(s_exp,I_exp)
    I_at1=I_at[start:]
    sM,PDF,r=get_sM_and_PDF_from_I(I_at,I_mol,s_exp,r_max,damp_const)
    s0=find_near_zeros(sM,s_exp)
    print('zeros:')
    print(s0)
    
    for i in range(len(s_exp)):
        if s_exp[i]>=s0[0]:
            start1=i
            break
    cut=start1-start
    I_0=get_I_exp_at_zeros(s1,I_exp1,s0)
    #I_fit=fit_background(s0,I_0,s1)
    I_fit=fit_every_3_points(s0,I_0,s1)

    I_mol_ret=I_exp1-I_fit
    I_mol_ret_filted=low_freq_filter(1.5,s_interval1,I_mol_ret)#filt high frequency noices
    sM_ret,PDF_awful,r=get_sM_and_PDF_from_I(I_at1,I_mol_ret_filted,s1,r_max,damp_const)
    sM_ret=sM_ret/sM_ret.max()
    
    I1,I_at1,I_mol1,s11=get_I_from_xyz(coor,atom_sum, s_val=s_max)
    sM1,PDF1,r=get_sM_and_PDF_from_I(I_at1,I_mol1,s11,r_max,damp_const)

    sM_combined=np.empty(len(s_exp))
    sM_combined[start1:]=sM_ret[cut:]
    
    j=0
    for i in range(len(s_exp)):
        if s_exp[i]>=left and j==0:
            st=i
            j=1
        if s_exp[i]>=right:
            en=i
            break

    st1=st-start
    en1=en-start
    #sM_ret1,sc1=rescale_along_y_axis(sM[st:en],sM_ret[st1:en1])
    #sMscale=1/sc1
    sMscale=1/(sum(abs(sM[st:en]))/sum(abs(sM_ret[st1:en1])))
    
    sM_combined[:start1]=sM[:start1]*sMscale

    PDF_ret=[0 for i in range(r_max)]
    for i in range(len(s_exp)-1): 
        PDF_ret+=sM_combined[i]*np.sin(s_exp[i]*1e10*np.array(r)*1e-12)*(s_exp[i+1]-s_exp[i])*np.exp(-s_exp[i]**2/damp_const)
    
    PDF_ret_scaled,sc3=rescale_along_y_axis(PDF1,PDF_ret)
    fig=plt.figure(figsize=(8,4))
    # fig.set_size_inches(10,5)
    plt.subplot(121)
    plt.plot(s1,I_exp1,label='experimental data')
    plt.scatter(s0,I_0)
    plt.plot(s1,I_fit,label='fitted background')
    plt.plot(s1,I_mol_ret,label='retrieved I_mol')
    plt.grid()
    plt.legend(loc="best")
    plt.xlabel('s/angs^-1')
    plt.title('fit scattering background')

    plt.subplot(122)
    plt.plot(s_exp,sM*sMscale,label='simulation',linestyle='--',linewidth='3')
    plt.plot(s1,sM_ret,label='experiment',linewidth='2')
    plt.axvline(x=s_exp[st],linestyle='--',color='firebrick',label='rescale begin')
    plt.axvline(x=s_exp[en],linestyle='--',color='firebrick',label='rescale end')
    plt.title('retrieved sM')
    plt.grid()
    plt.xlabel('s/angs^-1')
    #plt.legend(loc="best")
    plt.show()
    
    fig=plt.figure(figsize=(8,4))
    # fig.set_size_inches(10,5)
    plt.subplot(121)
    plt.plot(s11,sM1*np.exp(-s11**2/damp_const),label='simulation',linestyle='--',linewidth='3')
    plt.plot(s_exp,sM_combined/(sum(abs(sM_combined[st:en]))/sum(abs(sM1[st:en])))*np.exp(-s_exp**2/damp_const),label='experiment',linewidth='2')
    plt.legend()
    plt.title('damped sM')
    plt.axvline(x=s_exp[start1],linestyle='--',color='black',label='cut')
    plt.axvline(x=s_exp[st],linestyle='--',color='firebrick')
    plt.axvline(x=s_exp[en],linestyle='--',color='firebrick')
    plt.legend(loc="best")
    plt.grid()
    plt.xlabel('s/angs^-1')
    
    plt.subplot(122)
    plt.plot(r,PDF1,label='simulation',linestyle='--',linewidth='3')
    plt.plot(r,PDF_ret_scaled,label='experiment',linewidth='2.5')
    plt.title('retrieved ground state PDF')
    plt.legend(loc="best")
    plt.grid()
    plt.xlabel('r/pm')
    plt.tight_layout()
    plt.show()
    
    return


def sM_err(left,right,s_interval1,s_max,coor,atom_sum,damp_const,r_max,I_exp):
    s_exp = np.linspace(0,(len(I_exp)-1)*s_interval1,len(I_exp))
    I,I_at,I_mol, _ = get_I_from_xyz(coor,atom_sum, s_val = s_exp)
    I_exp1,s1,start = remove_nan_from_data(s_exp,I_exp)
    I_at1=I_at[start:]
    sM,PDF,r=get_sM_and_PDF_from_I(I_at,I_mol,s_exp,r_max,damp_const)
    s0=find_near_zeros(sM,s_exp)
    
    for i in range(len(s_exp)):
        if s_exp[i]>=s0[0]:
            start1=i
            break
    cut=start1-start
    I_0=get_I_exp_at_zeros(s1,I_exp1,s0)
    #I_fit=fit_background(s0,I_0,s1)
    I_fit=fit_every_3_points(s0,I_0,s1)

    I_mol_ret=I_exp1-I_fit
    I_mol_ret_filted=low_freq_filter(1.5,s_interval1,I_mol_ret)#filt high frequency noices
    sM_ret=s1*I_mol_ret_filted/I_at1

    j=0
    for i in range(len(s_exp)):
        if s_exp[i]>=left and j==0:
            st=i
            j=1
        if s_exp[i]>=right:
            en=i
            break
    st1=st-start
    en1=en-start

    s_good=s_exp[st:en]
    #sMscale=1/(sum(abs(sM[st:en]))/sum(abs(sM_ret[st1:en1])))
    
    sM_ret1,sc1=rescale_along_y_axis(sM[st:en],sM_ret[st1:en1])

    r=scipy.stats.mstats.pearsonr(sM_ret1*np.exp(-s_good**2/damp_const),sM[st:en]*np.exp(-s_good**2/damp_const))
    #r=mstats.pearsonr(sM_ret[st1:en1],sM_sim*sMscale)
    
    return r[0]


def scan_s_calibration(scmin,scmax,left,right,s_max,coor,atom_sum,damp_const,r_max,I_ground_state):
    #uses sM_err function
    interval1=0.0002
    interval2=0.00002
    R1=np.empty(int((scmax-scmin)/interval1))
    R2=np.empty(int(2*interval1/interval2))
    for i in range(int((scmax-scmin)/interval1)):
        R1[i]=sM_err(left,right,scmin+i*interval1,s_max,coor,atom_sum,damp_const,r_max,I_ground_state)

    a=np.where(R1==R1.max())
    s_calibration1=scmin+interval1*int(a[0])

    for i in range(int(2*interval1/interval2)):
        R2[i]=sM_err(left,right,s_calibration1-interval1+i*interval2,s_max,coor,atom_sum,damp_const,r_max,I_ground_state)

    x=np.linspace(-2,2,5)
    h=np.exp(-x**2/200)
    c=signal.convolve(R2,h,mode='same')
    c=c[2:-2]

    b=np.where(c==c.max())
    s_calibration2=s_calibration1-interval1+interval2*(int(b[0])+2)
    print('s_calibration:',s_calibration2,'angs^-1/pixel')
    #print('pearson_r:',R2[int(b[0])+2])
    return s_calibration2
