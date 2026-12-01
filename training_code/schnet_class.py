from Model.schnet import SchNetWrap as SchNet
import pdb
import pickle
from atom_to_graphs import AtomsToGraphs
import ase.io
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from ase.io import Trajectory
from ase.calculators.emt import EMT
from torch_geometric.data import Data
from torch_geometric.data import Data, DataLoader
import torch
import torch.nn as nn
import torch.optim as optim
from timeit import default_timer
from torch_geo_ds import *
from tqdm import tqdm
import wandb
from sklearn.metrics import accuracy_score




model = SchNet(
    num_atoms=10,  # Number of atoms (can be any integer, not used in the model)
    bond_feat_dim=0,  # Bond feature dimension (not used in the model)
    num_targets=1,  # Number of target properties to predict
    otf_graph = True,
    regress_forces = False,
    readout='mean',
    classification_task=True #!wx
)
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"Trainable parameters: {count_parameters(model):,}")

