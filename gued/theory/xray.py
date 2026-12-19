"""X-ray scattering versions of the simulations."""

import os

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

from .arrays import get_2d_matrix
from .. import settings
from .iam import get_sM_and_PDF_from_I
from .simulate import apply_conv
from .structures import load_freq_xyz, load_molecular_structure, load_time_evolving_xyz

angs = '\u00C5'

# x-ray form factor coefficients by element symbol
form_factors = {}
with open(os.path.join(settings.DATA_DIR, 'x_ray_ff', 'atomic_FF_coeffs_clean.csv')) as f:
    for line in f:
        vals = line.split(',')
        form_factors[vals[0]] = [float(val) for val in vals[1:]]


def load_form_factor(element):
    """ 
    Loads in the x-ray form factor coefficients and calculates the form factor for a given element. 

    ARGUMENTS:

    element (str):
        ID of element of interest
    
    RETURNS: 

    ff (func): 
        function that takes 3D Q vectors and spits out f(Q)
    """
            
    coeffs = form_factors[element]
    
    t1 = lambda q: coeffs[0]*np.exp(-1*coeffs[1]*(q/(4*np.pi))**2)
    t2 = lambda q: coeffs[2]*np.exp(-1*coeffs[3]*(q/(4*np.pi))**2)
    t3 = lambda q: coeffs[4]*np.exp(-1*coeffs[5]*(q/(4*np.pi))**2)
    t4 = lambda q: coeffs[6]*np.exp(-1*coeffs[7]*(q/(4*np.pi))**2) + coeffs[8]
    
    ff = lambda q: t1(q)+t2(q)+t3(q)+t4(q)
    
    return ff


def get_I_atomic_xray(coor, atom_sum, s_max):
    """
    Calculates the I_atomic x-ray scattering pattern for the molecule of interest. 

    ARGUMENTS: 

    coor (array): 
        coordinates of molecule
    atom_sum (int):
        total number of atoms in molecule
    s_max (int):
        maximum s value for consideration
    
    RETURNS:

    I_at (array):
        values for I atomic
    s_new (array):
        s values related to I atomic
    """

    I_at_all = []
    s_new = np.linspace(0, s_max, 500)
    for i in range(atom_sum):
        I_atomic = []
        I_at = 0
        ff = load_form_factor((coor[i,0]))
        amps = ff(s_new)
        for k in range(len(amps)):
            f_new = amps[k]
            I_at = np.abs(f_new)**2
            I_atomic.append(float(I_at))
        I_at_all.append(I_atomic)
    I_at = sum(np.array(I_at_all))
    return I_at, s_new


def get_I_molecular_xray(coor, atom_sum, s_max=12):
    """
    Calculates the I_molecular x-ray scattering pattern for the molecule of interest. 

    ARGUMENTS: 

    coor (array): 
        coordinates of molecule
    atom_sum (int):
        total number of atoms in molecule
    
    OPTIONAL ARGUMENTS:

    s_val (int):
        Default set to 12. Maximum s value for consideration    

    RETURNS:

    I_mol (array):
        values for I molecular
    s_new (array):
        s values related to I molecular
    """
    x = np.array(coor[:, 1])
    y = np.array(coor[:, 2])
    z = np.array(coor[:, 3])
    
    s_new = np.linspace(0, s_max, 500)
    I_mol = np.zeros(len(s_new))
    for i in range(atom_sum):
        for j in range(atom_sum): # Does each atom pair calculation twice
            if i != j:
                r_ij = (float(x[i]) - float(x[j])) ** 2 + (float(y[i]) - float(y[j])) ** 2 + (float(z[i]) - float(z[j])) ** 2
                r_ij = r_ij ** 0.5
                #print(f"bond length between {coor[i, 0]} and {coor[j, 0]} = {r_ij}")
                ff_i = load_form_factor(coor[i,0])
                amps_i = ff_i(s_new)
                ff_j = load_form_factor(coor[j,0])
                amps_j = ff_j(s_new)
                #print(len(amps_new_j))
                I_mol[0]+=amps_i[0]*amps_j[0]
                I_mol[1:len(s_new)]+=amps_i[1:len(s_new)]*amps_j[1:len(s_new)]*np.sin(s_new[1:len(s_new)]*r_ij)/s_new[1:len(s_new)]/r_ij
    return I_mol, s_new


def get_I_xray(coor, atom_sum, s_max=12):
    """
    Calculates the total x-ray scattering of the molecule of interest by using the functions get_I_atomic and get_I_molecular. 
    
    ARGUMENTS: 

    coor (array): 
        coordinates of molecule
    atom_sum (int):
        total number of atoms in molecule

    OPTIONAL ARGUMENTS:

    s_val (int):
        Default set to 12. Maximum s value for consideration    

    RETURNS:

    I (array): 
        sum of I atomic and I molecular
    I_at (array):
        values for I atomic
    I_mol (array):
        values for I molecular
    s_new (array):
        s values related to I
    """
    
    I_at, s_new = get_I_atomic_xray(coor, atom_sum, s_max)
    I_mol, _ = get_I_molecular_xray(coor, atom_sum, s_max)
    I = I_at + I_mol
    return I, I_at, I_mol, s_new


def freq_sim_xray(path_mol, tra_mol_name, file_type, s_max=12, evolutions=10, r_max=800, plot=True):
    """
    Calculates the x-ray delta I/I and PDF for a frequency simulation done by ORCA and saved as a .hess file. Plots a set mumber of evolutions 
    of the vibrational mode. Uses functions load_freq_xyz, get_I_xray, and get_sM_and_PDF_from_I
    
    ARGUMENTS:

    path_mol (str):
        path to the folder with the trajectory simulation
    mol_name (str):
        name of trajectory file
    file_type (str):
        '.xyz' or '.csv' but I think it only works with xyz currently 

    OPTIONAL ARGUMENTS:

    s_max (int):
        Default set to 12 inverse angstroms. Defines the maximum scattering range for consideration
    evolutions (int):
        Default set to 10. Defines the number of frequency iterations to calculate and plot
    r_max (int):
        Default set to 800 (picometers). Defines the maximum r distance for consideration
    damp_const (int):
        Default set to 33. Defines the size of the damping constant used in the Fourier transform
    plot (boolean):
        Default set to True. When true, plots the dI/I and PDF with respect to time and distance

    RETURNS:
    
    dI_I (3d array):
        calculated delta I/I for the frequency motion 
    new_time (1d array):
        time steps within the frequency calculation
    s (1d array):
        corresponding s values for the dI/I
    PDF (3d array):
        calculated pair distribution function for the frequency motion
    r (1d array):
        corresponding pair distances
    """
    coor_txyz,atom_sum,time=load_freq_xyz(path_mol,tra_mol_name,file_type) #load xyz data
    nt=len(time)*evolutions
    max_time = max(time)*evolutions
    t_interval=float(time[1])-float(time[0])
    new_time = np.linspace(0, max_time, nt)
    # col=int(160/t_interval)
    # space_for_convol=int(200/t_interval)
    #[coor0,atom_sum0]  = load_static_mol_coor(path_mol,"CHBr3_opt",file_type); 
    I0,I0_at,I0_mol,s = get_I_xray(coor_txyz[0],atom_sum, s_max)
    #I0, I0_at, I0_mol, s = get_I_xray(coor0, atom_sum0, s_max)
    dI_I= []
    PDF = []
    for i in range(nt):
        j = i%20
        I,I_at,I_mol,s = get_I_xray(coor_txyz[j],atom_sum, s_max)
        dI_temp = (I-I0)/I
        dI_I.append(dI_temp)
        sM,pdf,r = get_sM_and_PDF_from_I(I_at,I_mol,s,r_max, 53)
        PDF.append(pdf)
    dI_I=np.array(dI_I)
    PDF = np.array(PDF)
    
    if plot == True:
        plt.figure(figsize=(15,10))

        plt.subplot(2,1,1)
        plt.pcolor(new_time, s, dI_I.T, cmap='bwr')
        plt.colorbar()
        plt.xlabel("time (fs)")
        plt.ylabel("s")
        plt.title("dI/I")

        plt.subplot(2,1,2)
        plt.pcolor(new_time, r, PDF.T, cmap='bwr')
        plt.colorbar()
        plt.xlabel("time (fs)")
        plt.ylabel("r (pm)")
        plt.ylim(50, 500)
        plt.title("PDF")
        plt.show()

    return dI_I, new_time, s, PDF, r


def dissoc_sim_xray(path_mol, reactant, products, file_type, s_max=12, r_max=800, plot=True):
    """
    Calculates the x-ray diffraction pattern of a dissociation reaction (or just any kind of structural change) from 2 or more structure files.
    Uses funcitons load_molecular_structure, get_I_xray, and get_sM_and_PDF_from_I
    
    ARGUMENTS:

    path_mol (str):
        path to the folder with the trajectory simulation
    reactant (str):
        name of reactant xyz file
    products (list):
        list of product xyz files
    file_type (str):
        '.xyz' or '.csv' but I think it only works with xyz currently 

    OPTIONAL ARGUMENTS:

    s_max (int):
        Default set to 12 inverse angstroms. Defines the maximum scattering range for consideration
    evolutions (int):
        Default set to 10. Defines the number of frequency iterations to calculate and plot
    r_max (int):
        Default set to 800 (picometers). Defines the maximum r distance for consideration
    damp_const (int):
        Default set to 33. Defines the size of the damping constant used in the Fourier transform
    plot (boolean):
        Default set to True. When true, plots the dI/I and PDF with respect to time and distance

    RETURNS:

    dsM (2d array):
        delta sM of products/reactant
    s (1d array):
        s values for dsM
    dPDF (2d array):
        delta PDF with products/reactant
    r (1d array):
        corresponding pair distances
    """

    coor0, atom_sum0 = load_molecular_structure(path_mol, reactant, file_type)
    I0,I0_at,I0_mol,s = get_I_xray(coor0,atom_sum0)

    damp_const = np.log(0.01)/(-1 * (np.max(s))**2)
    sM0,pdf0,r = get_sM_and_PDF_from_I(I0_at,I0_mol,s,r_max, damp_const=1/damp_const)
    
    I_prods = []
    sM_prods = []
    pdf_prods = []
    for i in range(len(products)):
        frag_name = str(products[i])
        coor, atom_sum = load_molecular_structure(path_mol,frag_name,file_type)
        I,I_at,I_mol,s = get_I_xray(coor,atom_sum)
        I_prods.append(I)
        sM,pdf,r = get_sM_and_PDF_from_I(I0_at,I_mol,s,r_max, damp_const=1/damp_const)
        pdf_prods.append(pdf)
        sM_prods.append(sM)
    
    I_prods = np.sum(I_prods, axis=0)
    sM_prods = np.sum(sM_prods, axis=0)
    pdf_prods = np.sum(pdf_prods, axis=0)
    dsM = s*(I_prods-I0)/I0_at
        
    r_max = r_max * 1; # convert to picometer
    r = np.arange(0, r_max, 1)    
    #print(r)
    dPDF=[0 for i in range(len(r))]

    ds = s[1]-s[0]
    
    for i in range(len(s)-1): 
        dPDF+=dsM[i]*np.sin(s[i]*1e10*np.array(r)*1e-12)*ds*np.exp(-s[i]**2*damp_const)
    
    if plot==True:
        plt.figure(figsize=(12,6))
    
        plt.subplot(1,3,1)
        plt.plot(s, sM0, label = "reactant")
        plt.plot(s, sM_prods, label="products")
        plt.xlabel(r'S, ['+angs+'$^{-1}$]');plt.ylabel('sM(s)');
        plt.legend()
        plt.title("sM")
        
        plt.subplot(1,3,2)
        plt.plot(r, pdf0, label="reactant")
        plt.plot(r, pdf_prods, label="products")
        plt.xlabel(r'R, [pm]');
        plt.legend()
        plt.title("PDF")

        plt.subplot(1,3,3)
        plt.plot(r, dPDF, label="delta PDF")
        plt.xlabel(r'R, [pm]')
        plt.title("delta PDF")
        plt.tight_layout()
        plt.show()
    
    return dsM, s, dPDF, r


def dissoc_freq_sim_xray(path_mol, reactant, freq_xyz, file_type, other_xyz=None, r_max=800, conv=False, plot=True):
    """
    Simulates an x-ray scattering pattern following dissociation with a frequency simulation. Uses functions load_molecular_structure,
    get_I_xray, get_sM_and_PDF_from_I, and load_freq_xyz. The dissociation aspect is optional and can be specified with the other_xyz argument.

    ARGUMENTS:
    
    path_mol (str):
        path to the folder with the trajectory simulation
    reactant (str):
        name of reactant xyz file
    freq_xyz (str):
        name of frequency xyz file
    file_type (str):
        '.xyz' or '.csv' but I think it only works with xyz currently
    
    OPTIONAL ARGUMENTS:

    other_xyz (str):
        Default set to None. Name of other xyz file for dissociation
    r_max (int):
        Default set to 800 (picometers). Defines the maximum r distance for consideration
    conv (boolean):
        Default set to False. When true, applies a gaussian filter to the PDF.
    plot (boolean):
        Default set to True. When true, plots the dI/I and PDF with respect to time and distance.
    
    RETURNS:

    dsM (2d array):
        delta sM of products/reactant for the simulation
    pdf (2d array):
        delta PDF with products/reactant for the simulation
    r (1d array):
        corresponding pair distances for the PDF
    new_time (1d array):
        time steps within the frequency calculation
    """
    coor0, atom_sum0 = load_molecular_structure(path_mol, reactant, file_type)
    I0,I0_at,I0_mol,s = get_I_xray(coor0,atom_sum0)
    
    coor_txyz,atom_sum,time = load_freq_xyz(path_mol,freq_xyz,file_type) #load xyz data


    evolutions=10
    nt=len(time)*evolutions
    max_time = max(time)*evolutions
    t_interval=float(time[1])-float(time[0])
    new_time = np.linspace(0, max_time, nt)

    I_prods = []

    if other_xyz == None:
        for i in range(nt):
            j = i%20
            I,_,_,_ = get_I_xray(coor_txyz[j],atom_sum)
            I_prods.append(I)
    else:
        frag_xyz, frag_sum = load_molecular_structure(path_mol, other_xyz, file_type)
        I_frag, I_at_frag, _, s = get_I_xray(frag_xyz, frag_sum)    
        for i in range(nt):
            j = i%20
            I,_,_,_ = get_I_xray(coor_txyz[j],atom_sum)
            I_temp = I + I_frag
            I_prods.append(I_temp)
        
    dsM = s*(I_prods-I0)/I0_at

    ds = s[1]-s[0]
    r=np.linspace(0,r_max/100,np.round(500))
    damp_const = np.log(0.01)/(-1 * (np.max(s))**2)
    damp_line = np.exp(-1*s**2*damp_const)
    pdf = []
    
    for i in range(len(dsM)):
        dsM_new=dsM[i]*np.exp(-ds*(s**2))
        #sM_new = sM[i]
        fr_temp = []
        #print(i)
        for j in range(len(r)):
            fr=np.nansum(dsM_new*damp_line*np.sin(r[j]*s))*ds
            #fr=np.nansum(sM_new*np.sin(r[j]*x_new))*ds
            fr_temp.append(fr)
        fr_temp = np.array(fr_temp)
        #print(len(fr_temp))
        pdf.append(fr_temp)

    pdf = np.array(pdf)

    if conv == True:
        pdf = gaussian_filter1d(pdf, sigma=50)
    if plot == True:
        plt.figure(figsize=(15,10))

        plt.subplot(2,1,1)
        plt.pcolor(new_time, s, dsM.T, cmap='bwr')
        plt.colorbar()
        plt.clim(-0.75, 0.75)
        plt.xlabel("time (fs)")
        plt.ylabel("s")
        plt.title("dsM")

        plt.subplot(2,1,2)
        plt.pcolor(new_time, r, pdf.T, cmap='bwr')
        plt.colorbar()
        plt.clim(-0.5,0.5)
        plt.xlabel("time (fs)")
        plt.ylabel("r (A)")
        #plt.ylim(50, 500)
        plt.title("PDF")
        plt.show()
    
    return dsM, pdf, np.array(r), new_time


def trajectory_sim_xray(path_mol, mol_name, file_type, s_max=12, tstep = 0.5, plot=False, return_data=False):
    """ 
    Calculates the xray scattering and plots results of a trajectory simulation with a series of xyz coordinates and corresponding time steps.
    Uses the functions load_time_evolving_xyz, get_I_xray, get_2d_matrix, and plot_delay_simulation_with_conv. 
    
    ARGUMENTS:
    
    path_mol (str):
        path to the folder with the trajectory simulation
    mol_name (str):
        name of trajectory file
    file_type (str):
        '.xyz' or '.csv' but I think it only works with xyz currently 
        
    OPTIONAL ARGUMENTS:
    
    s_max (int):
        Default set to 12 inverse angstroms. Defines the maximum scattering range for consideration
    plot (boolean):
        Default set to False. When true, shows a plot of data with a convolution applied
    return_data (boolean):
        Default set to False. When true, returns dI/I, s, and time arrays
        
    RETURNS: 
        see above
    """

    coor_txyz, atom_sum, time=load_time_evolving_xyz(path_mol,mol_name,file_type) #load xyz data
    #options: load_time_evolving_xyz, or load_time_evolving_xyz1

    time_steps = len(time)
    if float(time[1])-float(time[0])!=0:
        t_interval = float(time[1])-float(time[0])
        #print(t_interval)
    elif float(time[1])-float(time[0]) == 0:
        t_interval = tstep
        #print(t_interval)

    col = int(160/t_interval)
    space_for_convol = int(200/t_interval)

        
    I0,I0_at,I0_mol,s_new = get_I_xray(coor_txyz[0],atom_sum, s_max)
    delta_I_over_I_t = get_2d_matrix(time_steps+space_for_convol*2,len(s_new))

    for i in range(time_steps):
        I,I_at,I_mol,s = get_I_xray(coor_txyz[i],atom_sum, s_max)
        delta_I_over_I_t[i+space_for_convol]=(I-I0)/I
    
    for i in range(space_for_convol):
        delta_I_over_I_t[i+time_steps+space_for_convol]=delta_I_over_I_t[time_steps+space_for_convol-1]
    
    delta_I_over_I_t=np.array(delta_I_over_I_t)
    t_fs = np.linspace(-space_for_convol, 1000+space_for_convol, len(delta_I_over_I_t))
    if plot == True:
        dI_I_conv = apply_conv(delta_I_over_I_t*100,len(s),col,t_interval,time_steps,space_for_convol, plot=True)

        plt.ylabel('s/angs^-1')
        plt.yticks(np.arange(0,len(s),len(s)/s.max()),np.arange(0,s.max(),1))
        plt.axvline(x=space_for_convol,linestyle='--')
        plt.title('delta_I/I')
        plt.show()
    else:
        dI_I_conv = apply_conv(delta_I_over_I_t*100, len(s), col, t_interval, time_steps, space_for_convol, plot=False)
    if return_data == True:
        return delta_I_over_I_t, dI_I_conv.T, s, t_fs
    else:
        return
