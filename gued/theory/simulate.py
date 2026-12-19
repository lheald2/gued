"""Static, vibrational, dissociation and trajectory electron diffraction simulations."""

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from matplotlib.colors import TwoSlopeNorm

from .. import settings
from .arrays import get_2d_matrix
from .iam import get_I_from_xyz, get_sM_and_PDF_from_I
from .structures import load_freq_xyz, load_molecular_structure, load_time_evolving_xyz

angs = '\u00C5'


def apply_conv(matrix_before_conv,x_range,col,t_interval,nt,space_for_convol, plot=False):
    """ ADD DOC STRING"""

    x0 = np.linspace(-col,col,int(255/t_interval))
    h = np.exp(-x0**2*t_interval**2/8000)/(np.pi*8000/t_interval**2)**0.5 #normalize the gaussian
    M1 = get_2d_matrix(x_range,nt+space_for_convol*2)
    for i in range(x_range):
        M1[i]=signal.convolve(matrix_before_conv[:,i],h,mode='same')

    #M1=np.transpose(M1)
    M1 = np.array(M1)
    print(M1.shape)
    
    if plot == True:
        norm = TwoSlopeNorm(vmin=M1.min(),vcenter=0,vmax=M1.max())
        plt.figure(figsize=(15,5))
        pc=plt.imshow(M1[:, 0:nt+space_for_convol-1],norm=norm,cmap=plt.get_cmap('seismic'),alpha=0.65)
        plt.colorbar(pc)
        ax=plt.gca()
        ax.invert_yaxis()
        ax.xaxis.set_ticks_position('bottom')
        plt.xlabel('time/fs')
        #plt.xticks(np.arange(0,nt+space_for_convol,100),np.arange(-space_for_convol*t_interval,nt*t_interval,100*t_interval))
        #plt.axhline(y=space_for_convol,linestyle='--')
        plt.grid()
    return M1


def static_sim(path_mol, mol_name, file_type, s_max = 12, r_max = 800, damp_const = 33, plot=True, return_data = False):
    """
    Calculates the static scattering of a molecule based on the structure. First, reads in the molecular structure using 
    load_molecular_structure then calculates the I atomic and I molecular using get_I_from_xyz. Then, using the I atomic and I molecular,
    calculated the sM and PDF using the get_sM_and_PDF_from_I function.
    
    ARGUMENTS:

    path_mol (str):
        path to the folder with the trajectory simulation
    mol_name (str):
        name of the xyz file
    file_type (str):
        '.xyz' or '.csv' but I think it only works with xyz currently 

    OPTIONAL ARGUMENTS:

    s_max (int):
        Default set to 12 inverse angstroms. Defines the maximum scattering range for consideration
    r_max (int):
        Default set to 800 (picometers). Defines the maximum r distance for consideration
    damp_const (int):
        Default set to 33. Defines the size of the damping constant used in the Fourier transform
    plot (boolean):
        Default set to True. When true, plots the dI/I and PDF with respect to time and distance
    return_data (boolean):
        Default set to False. When true, returns I atomic, I molecular, s, sM, PDF, and r.
        
    """

    coor, atom_sum  = load_molecular_structure(path_mol,mol_name,file_type)
    _, I_at, I_mol, s_new = get_I_from_xyz(coor, atom_sum, s_max)
    sM, PDF, r_new = get_sM_and_PDF_from_I(I_at, I_mol, s_new, r_max, damp_const)

    if plot == True:
        plt.figure(figsize=(8,4))
            
        plt.subplot(1,2,1)    
        plt.plot(s_new,sM)
        plt.xlabel(r'S, ['+angs+'$^{-1}$]')
        plt.ylabel('sM(s)')
        plt.title('Modified Scattering Intensity')
        plt.grid()
            
        plt.subplot(1,2,2)    
        plt.plot(r_new, PDF)
        plt.xlabel(r'R, [pm]')
        plt.ylabel('PDF')
        plt.title('Pair Distribution Function')
        plt.grid()
            
        plt.tight_layout()
        plt.show()
    
    if return_data == True:
        return I_at, I_mol, s_new, sM, PDF, r_new
    else:
        return


def dI_I_from_trajectory(path_mol, mol_name, file_type, s_max=12, tstep = 0.5, plot=False):
    """ 
    Calculates the scattering and plots results of a trajectory simulation with a series of xyz coordinates and corresponding time steps.
    Uses the functions load_time_evolving_xyz, get_I_from_xyz, get_2d_matrix, and plot_delay_simulation_with_conv. 
    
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
        
    RETURNS: 
    
    nothing right now lol
    """
    coor_txyz, atom_sum, time=load_time_evolving_xyz(path_mol,mol_name,file_type) #load xyz data
    #options: load_time_evolving_xyz, or load_time_evolving_xyz1

    time_steps = len(time)
    if float(time[1])-float(time[0])!=0:
        t_interval = float(time[1])-float(time[0])
        print(t_interval)
    elif float(time[1])-float(time[0]) == 0:
        t_interval = tstep
        print(t_interval)

    I0,I0_at,I0_mol,s_new = get_I_from_xyz(coor_txyz[0],atom_sum, s_max)
    dI_I_t = []
    neg_time = 100/t_interval

    for i in range(0, int(neg_time)):
        dI_I = np.zeros(I0.shape)
        dI_I_t.append(dI_I)
    for i in range(time_steps):
        I,I_at,I_mol,s = get_I_from_xyz(coor_txyz[i],atom_sum, s_max)
        dI_I_t.append((I-I0)/I)

    dI_I_t=np.array(dI_I_t)
    t_fs = np.linspace(-100, 1000, len(dI_I_t))

    if plot == True:
        norm = TwoSlopeNorm(vmin=dI_I_t.min(),vcenter=0,vmax=dI_I_t.max())
        plt.figure(figsize=settings.FIGSIZE)
        plt.pcolor(t_fs, s, dI_I_t.T, norm=norm, cmap="bwr")
        plt.xlabel("time (fs)")
        plt.ylabel("s (A^-1)")
        plt.colorbar()
        plt.show()
    
    return dI_I_t, s, t_fs


def trajectory_sim(path_mol, mol_name, file_type, s_max=12, tstep = 0.5, plot=False, return_data=False):
    """ 
    Calculates the scattering and plots results of a trajectory simulation with a series of xyz coordinates and corresponding time steps.
    Uses the functions load_time_evolving_xyz, get_I_from_xyz, get_2d_matrix, and plot_delay_simulation_with_conv. 
    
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
        print(t_interval)
    elif float(time[1])-float(time[0]) == 0:
        t_interval = tstep
        print(t_interval)

    col = int(160/t_interval)
    space_for_convol = int(200/t_interval)

        
    I0,I0_at,I0_mol,s_new = get_I_from_xyz(coor_txyz[0],atom_sum, s_max)
    delta_I_over_I_t = get_2d_matrix(time_steps+space_for_convol*2,len(s_new))

    for i in range(time_steps):
        I,I_at,I_mol,s = get_I_from_xyz(coor_txyz[i],atom_sum, s_max)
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


def freq_sim(path_mol, tra_mol_name, file_type, s_max=12, evolutions=10, r_max=800, damp_const=33, plot=True):
    """
    Calculates the delta I/I and PDF for a frequency simulation done by ORCA and saved as a .hess file. Plots a set mumber of evolutions 
    of the vibrational mode. Uses functions load_freq_xyz, get_I_from_xyz, and get_sM_and_PDF_from_I
    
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
        
    I0,I0_at,I0_mol,s = get_I_from_xyz(coor_txyz[0],atom_sum, s_max)
    dI_I= []
    PDF = []
    k = 0
    for i in range(nt):
        j = i%20
        I,I_at,I_mol,s = get_I_from_xyz(coor_txyz[j],atom_sum, s_max)
        dI_temp = (I-I0)/I
        dI_I.append(dI_temp)
        sM,pdf,r = get_sM_and_PDF_from_I(I_at,I_mol,s,r_max,damp_const)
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


def dissoc_sim(path_mol, reactant, products, file_type, s_max=12, r_max=800, damp_const=33, plot=False):
    """
    Calculates the diffraction pattern of a dissociation reaction (or just any kind of structural change) from 2 or more structure files.
    Uses funcitons load_molecular_structure, get_I_from_xyz, and get_sM_and_PDF_from_I
    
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
    I0, I0_at,I0_mol,s = get_I_from_xyz(coor0,atom_sum0, s_max)
    sM0, pdf0, r = get_sM_and_PDF_from_I(I0_at,I0_mol,s,r_max,damp_const)
    

    I_prods = []
    sM_prods = []
    pdf_prods = []
    for i in range(len(products)):
        frag_name = str(products[i])
        coor, atom_sum = load_molecular_structure(path_mol, frag_name, file_type)
        I,I_at,I_mol,s = get_I_from_xyz(coor, atom_sum, s_max)
        I_prods.append(I)
        sM,pdf,r = get_sM_and_PDF_from_I(I0_at,I_mol,s,r_max,damp_const)
        pdf_prods.append(pdf)
        sM_prods.append(sM)
    
    I_prods = np.sum(I_prods, axis=0)
    sM_prods = np.sum(sM_prods, axis=0)
    pdf_prods = np.sum(pdf_prods, axis=0)
    dsM = s*(I_prods-I0)/I0_at
    
    if plot == True:
        angs = '\u00C5' # Angstrom sign
        plt.figure(figsize=(8,4))
        
        plt.subplot(1,2,1)
        plt.plot(s, sM0, label = "reactant")
        plt.plot(s, sM_prods, label="products")
        plt.xlabel(r'S, ['+angs+'$^{-1}$]');plt.ylabel('sM(s)');
        plt.legend()
        plt.title("sM")
        
        plt.subplot(1,2,2)
        plt.plot(r, pdf0, label="reactant")
        plt.plot(r, pdf_prods, label="products")
        plt.xlabel(r'R, [pm]');
        plt.legend()
        plt.title("PDF")

    dPDF=[0 for i in range(r_max)]
    for i in range(len(s)-1): 
        dPDF+=dsM[i]*np.sin(s[i]*1e10*np.array(r)*1e-12)*(s[i+1]-s[i])*np.exp(-s[i]**2/damp_const)
    
    return dsM, s, dPDF, r
