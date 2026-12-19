"""Read and write the .h5 result files."""

import numpy as np
import h5py




def save_data(file_name, group_name, run_number, data_dict, group_note=None):
    """
    Saves the azimuthal average and stage positions after processing to an h5 file with the specified file_name. The group name specifies the 
    group subset the data relates to and the run number tags the number. For example, when running large data sets, each run will be a subset
    of data that was processed. If you have multiple experiments that can be grouped, you can save them with different group names to the same 
    h5 file. The saved data is used for further analysis. 

    ARGUMENTS:

    file_name (str):
        unique file name for the data to be saved. Can specify a full path. 
    group_name (str):
        label for the group of data that is being processed
    run_number (int):
        specifies ths subset of data being processed
    data_dict (dictionary):
        dictionary containing variable labels and data sets to be saved. Can contain any number of data_sets
        i.e., data_dict = {'I' : norm_data, 'stage_positions' : stage_positions, 'centers' : centers}

    OPTIONAL ARGUMENTS:

    group_note (str):
        Note to attach to each group to explain any relevant details about the data processing (i.e., Used average center)
    
    RETURNS:

    Doesn't return anything but creates an h5 file with the stored data or appends already existing file.
    """

    with h5py.File(file_name, 'a') as f:
        # Create or access the group
        if group_name in f:
            group = f[group_name]
        else:
            group = f.create_group(group_name)
        
        # Add a description of the data (if provided)
        if group_note:
            group.attrs['note'] = group_note
        
        for dataset_name, data in data_dict.items():
            # Append run number to the dataset name
            run_dataset_name = f"{dataset_name}_run_{run_number}"
            
            # Create or overwrite the dataset within the group
            if run_dataset_name in group:
                del group[run_dataset_name]
            group.create_dataset(run_dataset_name, data=data)

        f.close()         
    print(f"Data for run {run_number} saved to group '{group_name}' in {file_name} successfully.")
    return


def add_to_h5(file_name, group_name, var_data_dict, run_number=None):
    """
    Appends multiple datasets to a specified group in an h5 file with a specific run number.
    
    ARGUMENTS:
    
    file_name (str):
        Name and path to h5 file you wish to append data to.
    group_name (str):
        Subgroup within the h5 dataset that you wish to append data to.
    var_data_dict (dict):
        Dictionary where keys are variable names and values are arrays of data to add to the h5 file.
    run_number (int):
        Run number to specify which run the data belongs to.
    """

    # Open the HDF5 file in append mode
    with h5py.File(file_name, 'a') as f:
        # Check if the group exists, create if not
        if group_name in f:
            group = f[group_name]
        else:
            group = f.create_group(group_name)

        if run_number == None:
            for var_name, var_data in var_data_dict.items():
                group.create_dataset(var_name, data=var_data)
                print(f"Varriable '{var_name}' added to group '{group_name}' successfully.")
            f.close()
            return
        else:
            for var_name, var_data in var_data_dict.items():
                # Create the run-specific variable name
                run_var_name = f"{var_name}_run_{run_number}"
                
                # Delete the existing dataset if it exists
                if run_var_name in group:
                    print(f"Warning: Dataset '{run_var_name}' already exists in group '{group_name}'. It will be overwritten.")
                    del group[run_var_name]
                
                # Create the dataset within the group
                group.create_dataset(run_var_name, data=var_data)
                print(f"Variable '{run_var_name}' added to group '{group_name}' successfully.")
            f.close()
            return


def read_combined_data(file_name, group_name, variable_names, run_numbers = 'all'):
    """Reads in and concatenates all the data within a group from an h5 file.
    
    ARGUMENTS:
    
    file_name (str):
        file name or path that holds the data of interest
    group_name (str):
        group subset within the file
    variable_names (list of strings):
        list of the variable names you're interested in. 

    OPTIONAL ARGUMENTS:

    run_numbers (list):
        default set to 'all' which reads in all runs in the group of interest. If you want to only read in particular run numbers, set 
        run_numbers = list like [1,2,3]
        
    RETURNS:
    
    combined_data (dict):
        dictionary containing the data concatenated along run number containing the variables specified in variable names.
        Runs are concatenated in numerical order (1, 2, ..., 10, 11), not h5 name order. A variable with no matching runs is None.

    """
    if run_numbers != 'all' and type(run_numbers) != list:
        raise ValueError("run_numbers must be 'all' or a list of run numbers")
    concatenated_data = {name: None for name in variable_names}
    with h5py.File(file_name, 'r') as f:
        if group_name not in f:
            raise ValueError(f"Group '{group_name}' not found in the HDF5 file.")
        group = f[group_name]
        for variable_name in variable_names:
            # Datasets are named f"{variable}_run_{n}". Match the variable name exactly (so "I" does not
            # pick up "I_std") and read runs in numerical order, not h5 name order (1, 10, 11, 2).
            runs = []
            for dataset_name in group.keys():
                name, sep, run = dataset_name.rpartition('_run_')
                if sep and name == variable_name and run.isdigit():
                    runs.append((int(run), dataset_name))
            runs.sort()
            if run_numbers != 'all':
                runs = [(n, d) for n, d in runs if n in run_numbers]
            if runs:
                concatenated_data[variable_name] = np.concatenate([group[d][:] for _, d in runs], axis=0)
    return concatenated_data


def _print_h5_structure(group_name, run_number):
    if isinstance(run_number, h5py.Group):
        print(f"Group: {group_name}")
    elif isinstance(run_number, h5py.Dataset):
        print(f"Dataset: {group_name}")


def inspect_h5(file_name):
    """ Inspects and prints structure of the h5 file of interest"""
    with h5py.File(file_name, 'r') as f:
        f.visititems(_print_h5_structure)
        f.close()


def clean_h5(file_name, group_name, key_to_delete):
    """Removes variables from an h5 file based on a string keyword
    
    ARGUMENTS:
    
    file_name (str):
        file name or path that holds the data of interest
    group_name (str):
        group subset within the file
    key_to_delete(str):
        key related to variable being removed

    """
    
    with h5py.File(file_name, "a") as h5_file:

        if group_name in h5_file:
            group = h5_file[group_name]

            # Collect dataset names that contain "clean_images"
            datasets_to_remove = [key for key in group.keys() if key_to_delete in key]

            # Remove the matching datasets
            for dataset in datasets_to_remove:
                del group[dataset]
                print(f"Deleted dataset: {group_name}/{dataset}")

        else:
            print(f"Group '{group_name}' not found in the file.")
