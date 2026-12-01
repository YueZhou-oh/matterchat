from chgnet.model.model_downstream_task import CHGNet
from chgnet.trainer import Trainer
from chgnet.data.dataset_modi import StructureData_new, get_train_val_test_loader, get_test_loader
import pickle
import pdb
import wandb

chgnet = CHGNet.load()
chgnet.mlp_first = False

#! # Optionally fix the weights of some layers
for layer in [
    chgnet.atom_embedding,
    chgnet.bond_embedding,
    chgnet.angle_embedding,
    chgnet.bond_basis_expansion,
    chgnet.angle_basis_expansion,
    chgnet.atom_conv_layers[:-1],
    chgnet.bond_conv_layers,
    chgnet.angle_layers,
]:
    for param in layer.parameters():
        param.requires_grad = False

####dataset processing
train_data_dir= '/pscratch/sd/w/wenxu/jobs/LMM/code_for_wenbin/dataset_dir/Material_data_postprocess1_out_correct_train_process_class1.pkl'


val_data_dir = '/pscratch/sd/w/wenxu/jobs/LMM/code_for_wenbin/dataset_dir/Material_data_postprocess1_out_correct_val_process_class1.pkl'


batch_size = 31


task_name = "formation_energy"

print(f"##########TASK: {task_name} ###############")


exp_name = "chgnet_pretrain_1007"

##initialize wandb
wandb.init(
    # set the wandb project where this run will be logged
    project=exp_name,
    name = task_name + "_newdata"

)

#! val data
with open(val_data_dir, 'rb') as file:
    val_data = pickle.load(file)

#test loader:
val_structures = []
val_task_labels = []
for key in val_data:
    if task_name in val_data[key]:
        val_task_labels.append(val_data[key][task_name])
        val_structures.append(val_data[key]["structure"])


val_dataset = StructureData_new(
    structures=val_structures,
    energies=val_task_labels,
)
test_loader = get_test_loader(
    val_dataset, batch_size=batch_size
)

###train_data_process
with open(train_data_dir, 'rb') as file:
    data = pickle.load(file)

#!wx 72 None in training.
structures = []
task_labels = []
for key in data:
    if task_name in data[key]:
            task_labels.append(data[key][task_name])
            structures.append(data[key]["structure"])


dataset = StructureData_new(
    structures=structures,
    energies=task_labels,
)

train_loader, val_loader = get_train_val_test_loader(
    dataset, batch_size=batch_size, train_ratio=1, val_ratio=0, return_test=False
)


trainer = Trainer(
    model=chgnet,
    targets="e",
    optimizer="schnet",
    scheduler="schnet",
    criterion="MSE",
    epochs=50,
    learning_rate=1e-3,
    use_device="cuda",
    print_freq=10,
    wandb_project_name = task_name
)

trainer.train(train_loader, val_loader, test_loader, save_dir = 'test_dir_chgnet_energy_above_hull')