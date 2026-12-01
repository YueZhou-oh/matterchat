import os
import torch
import random
import torch.nn as nn
from accelerate import Accelerator
import re
import numpy as np
import matplotlib.pyplot as plt
import torch
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter


def create_directory(directory_name):
    current_directory = os.getcwd()
    directory_path = os.path.join(current_directory, directory_name)

    if not os.path.exists(directory_path):
        os.makedirs(directory_path)
        print(f"Directory '{directory_path}' created successfully.")
    else:
        print(f"Directory '{directory_path}' already exists.")




def custom_send_to_device(batch, device):
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    elif isinstance(batch, dict):
        return {k: custom_send_to_device(v, device) for k, v in batch.items()}
    elif isinstance(batch, list):
        return [custom_send_to_device(item, device) for item in batch]
    elif isinstance(batch, tuple):
        return tuple(custom_send_to_device(item, device) for item in batch)
    else:
        return batch  # Return as is if not a tensor or a container of tensors



#def pad_tensors(tensors, max_length):
#    padded_tensors = []
#    for tensor in tensors:
#        tensor_shape = tensor.shape
#        if tensor_shape[0] < max_length:
#            padding_shape = (max_length - tensor_shape[0], *tensor_shape[1:])
#            padding = torch.zeros(padding_shape)
#            padded_tensor = torch.cat((tensor, padding), dim=0)
#        else:
#            padded_tensor = tensor[:max_length]
#        padded_tensors.append(padded_tensor)
#    return padded_tensors

def pad_tensors(tensors, max_length, device):
    padded_tensors = []
    for tensor in tensors:
        tensor = tensor.to(device)  # Move tensor to CUDA device
        tensor_shape = tensor.shape
        if tensor_shape[0] < max_length:
            padding_shape = (max_length - tensor_shape[0], *tensor_shape[1:])
            padding = torch.zeros(padding_shape, device=device)  # Create padding tensor on CUDA device
            padded_tensor = torch.cat((tensor, padding), dim=0)
        else:
            padded_tensor = tensor[:max_length]
        padded_tensors.append(padded_tensor)
    return padded_tensors


def random_string_split(input_string):
    # Find all indices of spaces in the string
    space_indices = [i for i, char in enumerate(input_string) if char == ' ']

    if space_indices:
        # Choose a random space index
        random_space_index = random.choice(space_indices)

        # Split the string at the chosen space index
        first_part = input_string[:random_space_index]
        second_part = input_string[random_space_index + 1:]  # Skip the space itself

        return first_part, second_part

def process_input_strings(list_of_strings):
    input_text = []
    output_text = []

    for string in list_of_strings:
        # Split each string using the function
        split_result = random_string_split(string)
        if split_result:
            first_part, second_part = split_result
            input_text.append(first_part)
            output_text.append(second_part)

    return input_text, output_text

# # Example usage
# directory = "my_directory"
#
# create_directory(directory)

def get_first_floating_number(string):
    # Regular expression to find floating point numbers
    match = re.search(r'-?\d+\.\d+', string)
    if match:
        return float(match.group(0))
    return 0.0


def mse_loss_cal(y_true, y_pred):
    return (y_true - y_pred) ** 2

def cos_sim1(sample1, sample2):
    similarities = cosine_similarity(sample1, sample2)
    mean_similarity = np.mean(similarities)

    return mean_similarity

def cos_sim2(sample1, sample2):
    similarities = torch.nn.functional.cosine_similarity(sample1, sample2)
    mean_similarity = np.mean(similarities)

    return mean_similarity

def mag_label_mapping_text(text):
    # Define the label mapping
    label_mapping = {
        'FM': 0,
        'NM': 1,
        'AFM': 2,
        'FiM': 3,
        None: 4  # Assigns the 'None' category if no label is found
    }
    
    # Check if any specific label exists in the text
    for label in label_mapping:
        if label and label in text:
            return label_mapping[label]
    
    # Return 'None' category if no specific label is found
    return label_mapping[None]



def mag_label_to_number(label):
    # Define the label-to-number mapping
    label_mapping = {
        'FM': 0,
        'NM': 1,
        'AFM': 2,
        'FiM': 3,
        None: 4  # Maps to 'None' category if the input label is None
    }
    
    # Return the corresponding number for the given label, defaulting to 'None' if not found
    return label_mapping.get(label, label_mapping[None])


def remap_state_dict_keys(source_state_dict, target_state_dict, name_mapping):
    """
    Remaps keys in a source state dict to match the keys in a target state dict.

    Args:
        source_state_dict (dict): The state dict of the source model.
        target_state_dict (dict): The state dict of the target model (used to verify matching keys).
        name_mapping (dict): A dictionary where keys are substrings in the source state dict,
                             and values are their corresponding substrings in the target state dict.

    Returns:
        dict: A new state dict with remapped keys.
    """
    remapped_state_dict = {}

    for key, value in source_state_dict.items():
        # Apply all mappings in the name_mapping dictionary
        new_key = key
        for source_name, target_name in name_mapping.items():
            new_key = new_key.replace(source_name, target_name)

        # Add to remapped dict only if the new key exists in the target state dict
        if new_key in target_state_dict:
            remapped_state_dict[new_key] = value

    return remapped_state_dict




def plot_and_save_average_attention(data, output_file='matrix.png'):
    """
    Averages attention matrices stored in a tuple of tensors, plots the average matrix,
    and saves it as a PNG file.

    Parameters:
    - data (tuple of torch.Tensor): Tuple containing attention matrices with dimensions [1, 32, 42, 42].
    - output_file (str): Path where the PNG file will be saved.
    """

    # Convert the tuple of tensors to a numpy array and remove extra dimensions
    seq_len = data[0].shape[-1]
    data_array = np.array([item.squeeze().detach().cpu().numpy() for item in data])


    # Reshape to collapse all layer and head dimensions
    data_array = data_array.reshape(-1, seq_len, seq_len)  # Combine all attention heads and layers

    # Average across the first dimension (all combined layers and heads)
    average_attention_np = data_array.mean(axis=0)

    # Plot the average attention matrix
    plt.imshow(average_attention_np[1:,1:], cmap='viridis', interpolation='nearest')
    plt.colorbar()  # Add a color bar to show the scale
    plt.savefig(output_file)  # Save the plot to a file
    plt.close()  # Close the plot to free up memory
    return average_attention_np



def cif_string_input_process(structures, input_text_list):

    cif_texts = []
    for structure, extra_text in zip(structures, input_text_list):
        cif_writer = CifWriter(structure)
        cif_text = cif_writer.__str__()  # Get CIF text representation
        cif_texts.append(cif_text + extra_text)  # Append extra text

    return cif_texts


def cif_string_input_process_sample(structure, input_text):


    cif_writer = CifWriter(structure)
    cif_text = cif_writer.__str__()  # Get CIF text representation
    cif_out = cif_text + input_text
    # cif_text.append(cif_text + input_text)  # Append extra text

    return cif_out
