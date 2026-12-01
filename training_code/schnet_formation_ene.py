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

##parameter
learning_rate = 1e-5
step_size = 20
gamma = 0.5
epochs = 50
exp_name = 'schnet_test_form_ene'
batch_size = 15

####dataset processing
train_data_dir= '/pscratch/sd/w/wenxu/jobs/LMM/code_for_wenbin/dataset_dir/Material_data_postprocess1_out_correct_train_process_class1.pkl'


val_data_dir = '/pscratch/sd/w/wenxu/jobs/LMM/code_for_wenbin/dataset_dir/Material_data_postprocess1_out_correct_val_process_class1.pkl'

with open(train_data_dir, 'rb') as file:
    data = pickle.load(file)


task_name = "formation_energy"

structures = []
task_labels = []
for key in data:
    structures.append(data[key]["structure"])
    task_labels.append(data[key][task_name])


a2g = AtomsToGraphs(
    max_neigh=50,
    radius=6,
    r_energy=False,
    r_forces=False,
    r_distances=False,
    r_fixed=True,
)

train_ase_atoms_list = [AseAtomsAdaptor.get_atoms(structure) for structure in structures]
train_data_objects = a2g.convert_all(train_ase_atoms_list, disable_tqdm=True)
train_set = CustomGraphDataset(train_data_objects, task_labels)
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)


with open(val_data_dir, 'rb') as file:
    val_data = pickle.load(file)

val_structures = []
val_task_labels = []
for key in val_data:
    val_structures.append(val_data[key]["structure"])
    val_task_labels.append(val_data[key][task_name])

val_ase_atoms_list = [AseAtomsAdaptor.get_atoms(structure) for structure in val_structures]
val_data_objects = a2g.convert_all(val_ase_atoms_list, disable_tqdm=True)

test_set = CustomGraphDataset(val_data_objects, val_task_labels)
test_loader = DataLoader(test_set, batch_size=31, shuffle=True)



device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
criterion = nn.MSELoss()

model = SchNet(
    num_atoms=10,  # Number of atoms (can be any integer, not used in the model)
    bond_feat_dim=0,  # Bond feature dimension (not used in the model)
    num_targets=1,  # Number of target properties to predict
    otf_graph = True,
    regress_forces = False,
    readout='mean',
    classification_task=False
)


optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

##initialize wandb
wandb.init(
    # set the wandb project where this run will be logged
    project=exp_name,
    name = task_name

)

# pdb.set_trace()
model.to(device)
for ep in range(epochs):
    model.train()
    t1 = default_timer()
    train_l2 = 0
    train_iter = 0
    test_iter = 0
    for x, y in tqdm(train_loader):
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        # out = model(x).reshape(batch_size, s, s)
        out = model(x)

        out = out.squeeze()
        loss = criterion(out,y)
        loss.backward()

        optimizer.step()
        train_l2 += loss.item()
        train_iter += 1


    scheduler.step()

    model.eval()
    test_l2 = 0.0

    y_true = [] #!
    y_pred = [] #!

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.cuda(), y.cuda()

            # out = model(x).reshape(batch_size, s, s)
            out = model(x)
            out = out.squeeze()
            loss = criterion(out,y)

            y_true.extend(y.detach().cpu().numpy()) #!
            y_pred.extend(out.detach().cpu().numpy()) #!

            test_l2 += loss.item()
            test_iter += 1

    train_l2 /= train_iter
    test_l2 /= test_iter

    t2 = default_timer()

    #breakpoint()
    y_true = torch.tensor(y_true, dtype=torch.float32) 
    y_pred = torch.tensor(y_pred, dtype=torch.float32) 
    MAE_val = nn.L1Loss()(y_true, y_pred)

    print(ep, t2 - t1, train_l2, test_l2)
    wandb.log({"train_Loss": train_l2, "test_Loss": test_l2, "MAE_val": MAE_val})