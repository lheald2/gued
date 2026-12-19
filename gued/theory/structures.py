"""Load molecular structures, normal modes and trajectories."""

import numpy as np
import pandas as pd
import h5py
import re
from collections import defaultdict
from mendeleev import element
from colour import Color

from .arrays import get_3d_matrix
from .form_factors import sym_to_no


def load_molecular_structure(path_mol, mol_name, file_type = [], mol2_str = None):
    """ Reads in either a .csv or .xyz file containing moleculear coordinates and adds a column containing the atomic number using the 
    hidden function _get_modified_coor for each atom in the molecule. When reading in an .xyz file runs the hidden function _load_xyz. 
    Errors are thrown if an improper file type is chosen or if the .xyz or .csv file needs further formatting.
    
    ARGUMENTS:
    
    path_mol (string):
        path to the directory of the molecular structure
    mol_name (string):
        file name of the structural file used for the simulation
    file_type (string):
        either xyz or csv depending on what the file being used is. Determines treatment
    
    RETURNS:
    
    coor (array): 
        N x 5 array where N = # of atoms. Column 0 contains the atomic symbol, columns 1, 2, and 3 contain x, y, and z coordinates
        and column 4 contains the atomic number. 
    atom_sum (int):
        total number of atoms in the molecule
    """
    
    filename=path_mol + mol_name + file_type

    if file_type=='.xyz':
        coor_xyz, atom_sum = _load_xyz(filename)
        coor = _get_modified_coor(coor_xyz, atom_sum)
        
    if file_type =='.csv':
        mol_filename = mol_name+'.csv'
        coor_M = pd.read_csv(path_mol+mol_filename)
        coor = np.array(coor_M)
        num = np.array(coor[:,3])
        atom_sum = int(len(num))
        coor = _get_modified_coor(coor, atom_sum)
    if file_type == None and type(mol2_str) == str:
        coor, atom_sum = mol2_to_xyz(mol2_str)
        coor = _get_modified_coor(coor, atom_sum)
    elif file_type!='.csv' and file_type!='.xyz':
        print('error! Please type in the right molecular coordinate file type, .xyz or .csv')

        
    return coor,atom_sum


def mol2_to_xyz(mol2_str):
    """Function for converting a mol2 string taken from an online source such as pubchem or chemspider and converts to xyz coordinates."""
    atoms_section = False
    coor = []

    mol2_str = mol2_str.split('\n')
    start = 4 
    max_line = len(mol2_str)
    for i in range(start, max_line):
        string = mol2_str[i].split()
        #print(string)
        if len(string) > 10:
            atom_name = string[3]
            x = np.float64(string[0])
            y = np.float64(string[1])
            z = np.float64(string[2])
            coor.append([atom_name, x, y, z])
    coor = np.array(coor)
    atom_sum = len(coor)
    return coor, atom_sum


def _load_xyz(xyz_file):
    """
    Reads in an .xyz generated from programs such as Gaussian or ORCA.
    
    ARGUMENTS: 

    xyz_file (string):
        full path to the .xyz file of interest.
    
    RETURNS: 

    coordinates (array):
        coordinate array of N (# of atoms) x 4 shape with column 0 containing atomic symbol, and columns 1, 2, and 3 containing x, y, z 
        coordinates
    atom_sum (int):
        total number of atoms in the molecule
    """

    file = open(xyz_file, 'r')
    text = file.readlines()
    file.close()
    count = len(text)
    coordinates = []
    for j in range(0, count):
        try:
            string = list(map(str, text[j].split()))
            coordinates.append(string)
        except Exception:
            pass    
    atom_sum = int(coordinates[0][0])  # first line holds the atom count; int() of a 1-element array fails under NumPy 2
    coordinates = np.array(coordinates[2:])

    return coordinates, atom_sum


def get_bonds(xyz_file):

    coordinates, atom_sum = _load_xyz(xyz_file)
    atom_ids = coordinates[:,0]
    x = coordinates[:,1].astype(float)
    y = coordinates[:,2].astype(float)
    z = coordinates[:,3].astype(float)


    atomic_num = []
    radii = []
    colors = []

    for ident in atom_ids:
        elem = element(ident)
        num = elem.atomic_number
        atomic_num.append(num)
        rad = elem.atomic_radius
        radii.append(rad / 75)
        color = elem.cpk_color
        new = Color(color).rgb
        colors.append(new)

    connections = []
    lengths = []
    for i in range(0, len(atomic_num)):
        for j in range(i+1, len(atomic_num)):
            if i == j:
                pass
            bond_length = (x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2 + (z[i] - z[j]) ** 2
            bond_length = bond_length ** 0.5
            max_bond_length = 1.1 * (radii[i] + radii[j])

            if bond_length < max_bond_length:
                #connections.append((atom_ids[i], atom_ids[j]))
                print(atom_ids[i], atom_ids[j])
                print(bond_length, max_bond_length)


def load_freq_xyz(path_mol, mol_name, file_type):
    """
    Reads in a frequency trajectory .xyz file containing many structures which evolve over time generated from programs such as Gaussian or
    ORCA. The file also contains information on the time points for each structural evolution.

    ARGUMENTS:

    path_mol (string):
        path to the directory of the molecular structure
    mol_name (string):
        file name of the structural file used for the simulation
    file_type (string):
        either xyz or csv depending on what the file being used is.

    RETURNS:

    coor (array):
        array of atom symbol, x, y, z, and atom number for each time step
    atom_sum (int):
        total number of atoms in the molecule
    time (array):
        time points corresponding to the simulation in fs
    """

    filename = path_mol + mol_name + file_type
    xyz_file = filename
    file = open(xyz_file, 'r')
    text = file.readlines()
    file.close()
    count = len(text)
    coor = []

    atom_sum = list(map(int, text[0].split()))
    atom_sum = atom_sum[0]
    iteration = atom_sum + 2

    groups = np.arange(0, count, (iteration))

    temp = (list(map(str, text[atom_sum + 3].split())))
    inv_cm = float(temp[2])
    print(inv_cm)
    fs = (1 / (inv_cm * 2.99e10)) * 1e15
    print("fs=", fs)
    fs_step = fs / len(groups)
    time = np.arange(0, fs, fs_step)

    for j in range(len(groups)):
        temp = []
        lines = np.arange(groups[j] + 2, groups[j] + iteration)
        for line in lines:
            string = list(map(str, text[line].split()))
            atom_num = sym_to_no(string[0])
            info = string[0:4] + [str(atom_num)]
            temp.append(info)
            # print(string)
        coor.append(temp)

    coor = np.array(coor)

    return coor, atom_sum, time


def load_traj_xyz(path_mol, mol_name, file_type):
    """
    Reads in a simulated trajectory .xyz file containing many structures which evolve over time generated from programs such as Gaussian or
    ORCA. The file also sometimes contains information on the time points for each structural evolution.

    ARGUMENTS:

    path_mol (string):
        path to the directory of the molecular structure
    mol_name (string):
        file name of the structural file used for the simulation
    file_type (string):
        either xyz or csv depending on what the file being used is.

    RETURNS:

    coordinates (array):
        array of atom symbol, x, y, z, and atom number for each time step
    atom_sum (int):
        total number of atoms in the molecule
    time (array):
        time points corresponding to the simulation in fs
    """

    filename = path_mol + mol_name + file_type
    xyz_file = filename
    file = open(xyz_file, 'r')
    text = file.readlines()
    file.close()
    count = len(text)
    coordinates = []

    atom_sum = list(map(int, text[0].split()))
    atom_sum = atom_sum[0]
    iteration = atom_sum + 2

    groups = np.arange(0, count, (iteration))

    for j in range(len(groups)):
        temp = []
        lines = np.arange(groups[j] + 2, groups[j] + iteration)
        for line in lines:
            string = list(map(str, text[line].split()))
            atom_num = sym_to_no(string[0])
            info = string[0:4] + [str(atom_num)]
            temp.append(info)
            # print(string)
        coordinates.append(temp)

    coordinates = np.array(coordinates)
    return coordinates


def load_hot_xyz(path_mol, mol_name, file_type):
    """
    Reads in a frequency trajectory .xyz file containing many structures which evolve over time generated from programs such as Gaussian or
    ORCA. The file also contains information on the time points for each structural evolution.

    ARGUMENTS:

    path_mol (string):
        path to the directory of the molecular structure
    mol_name (string):
        file name of the structural file used for the simulation
    file_type (string):
        either xyz or csv depending on what the file being used is.

    RETURNS:

    coor (array):
        array of atom symbol, x, y, z, and atom number for each time step
    atom_sum (int):
        total number of atoms in the molecule
    time (array):
        time points corresponding to the simulation in fs
    """

    filename = path_mol + mol_name + file_type
    xyz_file = filename
    file = open(xyz_file, 'r')
    text = file.readlines()
    file.close()
    count = len(text)
    coor = []

    atom_sum = list(map(int, text[0].split()))
    atom_sum = atom_sum[0]
    iteration = atom_sum + 2

    groups = np.arange(0, count, (iteration))
    #print(len(groups))
    for j in range(len(groups)):
        temp = []
        lines = np.arange(groups[j] + 2, groups[j] + iteration)
        for line in lines:
            string = list(map(str, text[line].split()))
            atom_num = sym_to_no(string[0])
            info = string[0:4] + [str(atom_num)]
            temp.append(info)
        coor.append(temp)

    coor = np.array(coor)

    return coor, atom_sum


def _get_modified_coor(coor, atom_sum):
    """ 
    Appends a column of atomic numbers to the coordinate array read from the .xyz file
    
    ARGUMENTS: 

    re (array):
        coordinate array of N (# of atoms) x 4 shape with column 0 containing atomic symbol, and columns 1, 2, and 3 containing x, y, z 
        coordinates
    atom_sum (int):
        total number of atoms in the molecule
    
    RETURNS: 

    coor (array): 
        N x 5 array where N = # of atoms. Column 0 contains the atomic symbol, columns 1, 2, and 3 contain x, y, and z coordinates
        and column 4 contains the atomic number. 
    """
    atom_num=[0 for i in range(atom_sum)]
    for i in range(atom_sum):
        atom_num[i]=sym_to_no(coor[i][0])
            
    atom_num=np.array(atom_num)
    atom_num=atom_num[:,np.newaxis]
    coor=np.hstack((coor, atom_num))

    return coor


def load_time_evolving_xyz(path_mol, mol_name, file_type):
    """
    Reads in a trajectory .xyz file containing many structures which evolve over time generated from programs such as Gaussian or ORCA. The
        file also contains information on the time points for each structural evolution.

    ARGUMENTS:

    path_mol (string):
        path to the directory of the molecular structure
    mol_name (string):
        file name of the structural file used for the simulation
    file_type (string):
        either xyz or csv depending on what the file being used is.

    RETURNS:

    coor_txyz (array):
        array of atom symbol, x, y, z, and atom number for each time step
    atom_sum (int):
        total number of atoms in the molecule
    time (array):
        time points corresponding to the simulation in fs (??)
    """

    mol_filename = mol_name + file_type
    with open(path_mol + mol_filename, 'r') as f:
        a = f.read()

    a0 = a.split('\n')
    atom_sum = int(a0[0])  # get the total atom number in the molecule, this does great help

    time_count = int((len(a0) - 1) / (atom_sum + 2))  # find how many time points are there in the time evolution file
    time = [0 for i in range(time_count)]
    #print("count = ", time_count)

    coor_txyz = get_3d_matrix(time_count, atom_sum, 4)
    # coor_txyz[time order number][atom type][coordinate xyz]

    m = 0
    n = 0
    o = 0
    # just little tricks to move the data into right place, from the file to array
    # don't be confused by these parameters
    for i in range(time_count):
        m = 0
        a1 = str(a0[(atom_sum + 2) * i + 1]).split(' ')
        for j in a1:
            if j == 't=':
                m = 1
            if j != '' and j != 't=' and m == 1:
                time[i] = j
                break
        for j in range(atom_sum):
            a1 = str(a0[(atom_sum + 2) * i + 2 + j]).split(' ')
            for k in a1:
                if k != '':
                    coor_txyz[i][n][o] = k
                    o += 1
            o = 0
            n += 1
        n = 0
    #print(len(coor_txyz[0][0]))
    for i in range(time_count):
        coor1 = _get_modified_coor(coor_txyz[i][:][:], atom_sum)
        coor_txyz[i] = coor1

    return np.array(coor_txyz), atom_sum, time


def load_trajectory_h5(file_name, group_name):
    """
    Reads an HDF5 file and groups datasets by their numeric run ID (e.g., '0014').
    
    ARGUMENTS:
    
    file_name (str):
        Name and path to the HDF5 file to read from.
    group_name (str):
        The name of the group to search in the HDF5 file.
    
    RETURNS:
    
    A dictionary where the keys are run IDs (e.g., '0014') and the values 
    are dictionaries with dataset names as keys and the dataset values as NumPy arrays.
    """
    run_dict = defaultdict(dict)  # Dictionary to group datasets by run ID
    
    # Open the HDF5 file
    with h5py.File(file_name, 'r') as f:
        if group_name not in f:
            print(f"Group '{group_name}' not found in the file.")
            return run_dict
        
        group = f[group_name]
        
        # Regex pattern to extract the numeric run ID (e.g., '0014')
        pattern = re.compile(r'run_(\d{4})')
        
        # Loop through the datasets in the group
        for dataset_name in group.keys():
            match = pattern.search(dataset_name)
            if match:
                run_id = match.group(1)  # Extract the numeric run ID (e.g., '0014')
                variable_name = dataset_name.split(f'_run_{run_id}')[0]  # Extract the variable name
                run_dict[run_id][variable_name] = group[dataset_name][:]
            else:
                print(f"Warning: Could not extract run ID from '{dataset_name}'")
    
    return dict(run_dict)  # Convert defaultdict to regular dict
