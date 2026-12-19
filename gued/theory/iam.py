"""Independent atom model: atomic and molecular scattering, sM and PDF."""

import numpy as np
import scipy.interpolate as interp

from . import form_factors


def get_I_atomic(coor, atom_sum, s_val=12):
    """
    Calculates the I_atomic scattering pattern for the molecule of interest. 

    ARGUMENTS: 

    coor (array): 
        coordinates of molecule
    atom_sum (int):
        total number of atoms in molecule
    
    OPTIONAL ARGUMENTS:

    s_val (int): 
        Default set to 12. Maximum s value for consideration    

    RETURNS:

    I_at (array):
        values for I atomic
    s_new (array):
        s values related to I atomic
    """

    I_at_all = []
    s_angstrom = form_factors.S_THEORY*1e-10 #in angstroms

    
    if isinstance(s_val, int):
        s_new = np.linspace(0, s_val, 500)
    elif isinstance(s_val, np.ndarray):
        s_new = s_val
    elif isinstance(s_val, list):
        s_new = np.array(s_val)


    for i in range(atom_sum):
        I_atomic = []
        I_at = 0
        amps = form_factors.FORM_FACTORS[int(coor[i,4])]
        #print(amps)
        interp_amps = interp.interp1d(s_angstrom, amps)
        amps_new = interp_amps(s_new)
        for k in range(len(amps_new)):
            f_new = amps_new[k]
            I_at = np.abs(f_new)**2
            I_atomic.append(float(I_at))
        I_at_all.append(I_atomic)
    I_at = sum(np.array(I_at_all))

    return I_at, s_new


def get_I_molecular(coor, atom_sum, s_val=12):
    """
    Calculates the I_molecular scattering pattern for the molecule of interest. 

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




    s_angstrom = form_factors.S_THEORY * 1e-10 #convert to angstroms
    
    if isinstance(s_val, int):
        s_new = np.linspace(0, s_val, 500)
    elif isinstance(s_val, np.ndarray):
        s_new = s_val
    elif isinstance(s_val, list):
        s_new = np.array(s_val)

    I_mol = np.zeros(len(s_new))
    for i in range(atom_sum):
        for j in range(atom_sum): # Does each atom pair calculation twice
            if i != j:
                r_ij = (float(x[i]) - float(x[j])) ** 2 + (float(y[i]) - float(y[j])) ** 2 + (float(z[i]) - float(z[j])) ** 2
                r_ij = r_ij ** 0.5
                #print(f"bond length between {coor[i, 0]} and {coor[j, 0]} = {r_ij}")
                amps_i = form_factors.FORM_FACTORS[int(coor[i,4])]
                amps_j = form_factors.FORM_FACTORS[int(coor[j,4])]
                interp_amps_i = interp.interp1d(s_angstrom, amps_i)
                interp_amps_j = interp.interp1d(s_angstrom, amps_j)
                amps_new_i = interp_amps_i(s_new)
                amps_new_j = interp_amps_j(s_new)
                #print(len(amps_new_j))
                I_mol[0]+=form_factors.FORM_FACTORS[int(coor[i,4]),0]*form_factors.FORM_FACTORS[int(coor[j,4]),0]
                I_mol[1:len(s_new)]+=amps_new_i[1:len(s_new)]*amps_new_j[1:len(s_new)]*np.sin(
                    s_new[1:len(s_new)]*r_ij)/s_new[1:len(s_new)]/r_ij
                
    
    return I_mol, s_new


def get_I_from_xyz(coor, atom_sum, s_val=12):
    """
    Calculates the total scattering of the molecule of interest by using the functions get_I_atomic and get_I_molecular. 
    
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
    I_at, s_new = get_I_atomic(coor, atom_sum, s_val)
    I_mol, _ = get_I_molecular(coor, atom_sum, s_val)
    I = I_at + I_mol

    return I, I_at, I_mol, s_new


def get_sM_and_PDF_from_I(I_at,I_mol,s,r_max,damp_const):
    """ 
    Calculates the sM and PDF from the simulated I atomic and I molecular for the molecule of interest. 
    
    ARGUMENTS: 
    
    I_at (array):
        values for I atomic
    I_mol (array):
        values for I molecular
    s (array):
        scattering range of interest
    r_max (int):
        maximum radius for consideration
    damp_const (int):
        damping constant for the fourier transform 
    
    RETURNS:

    sM (array): 
        modified scattering intensity
    PDF (array):
        pair distribution function
    r (array):
        radial values corresponding to the PDF
    """

    sM=I_mol/I_at*s #calculate sM from I
    r_max = r_max * 1; # convert to picometer
    r=range(r_max)
    #print(r)
    PDF=[0 for i in range(r_max)]

    for i in range(len(s)-1): 
        PDF+=sM[i]*np.sin(s[i]*1e10*np.array(r)*1e-12)*(s[i+1]-s[i])*np.exp(-s[i]**2/damp_const)
    #for i in range(r_max):
     #   PDF[i]+=sum(sM*np.sin(s*1e10*np.array(r[i])*1e-12)*(s[1]-s[0])*np.exp(-s**2/damp_const))

    return sM,PDF,np.array(r)
