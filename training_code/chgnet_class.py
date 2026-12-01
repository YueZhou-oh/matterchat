from chgnet.model.model_downstream_task_class import CHGNet
from chgnet.trainer import Trainer,ClassTrainer
from chgnet.data.dataset_modi import StructureData_new, get_train_val_test_loader, get_test_loader
import pickle
import pdb
import torch
import wandb

chgnet = CHGNet(classification_task=True, is_intensive=False)


chgnet.mlp_first = False
exp_name = "chgnet_scratch_1007"


####dataset processing
train_data_dir= '/pscratch/sd/w/wenxu/jobs/LMM/code_for_wenbin/dataset_dir/Material_data_postprocess1_out_correct_train_process_class1.pkl'


val_data_dir = '/pscratch/sd/w/wenxu/jobs/LMM/code_for_wenbin/dataset_dir/Material_data_postprocess1_out_correct_val_process_class1.pkl'


task_name = "exp_observe_processed"
loss_fn = "CE" #"BCE" #"MSE" #"BCE" #"MSE" #BCE

print(f"##########TASK: {task_name} ###############")

##initialize wandb
wandb.init(
    # set the wandb project where this run will be logged
    project=exp_name,
    name = task_name

)



with open(val_data_dir, 'rb') as file:
    val_data = pickle.load(file)


#!wx
val_structures = []
val_task_labels = []
for key in val_data:
    val_structures.append(val_data[key]["structure"])
    val_task_labels.append(val_data[key][task_name])

# structures = data['structure_list']
# energy_above_hull_list = data['energy_above_hull_list']

val_dataset = StructureData_new(
    structures=val_structures,
    energies=val_task_labels,
)

test_loader = get_test_loader(
    val_dataset, 
    batch_size=31
)

###train_data_process
with open(train_data_dir, 'rb') as file:
    data = pickle.load(file)

#!wx
structures = []
task_labels = []
for key in data:
    structures.append(data[key]["structure"])
    task_labels.append(data[key][task_name])

dataset = StructureData_new(
    structures=structures,
    energies=task_labels,
)

train_loader, val_loader = get_train_val_test_loader(
    dataset, batch_size=15, train_ratio=1, val_ratio=0, return_test=False
)


trainer = ClassTrainer(
    model=chgnet,
    targets="e",
    optimizer="schnet", #"Adam",
    scheduler="schnet", #"CosLR",
    criterion= loss_fn,#"MSE",
    epochs=50,
    learning_rate= 1e-5, #1e-3,
    use_device="cuda",
    print_freq=10000, #10,
    wandb_project_name = task_name
)

trainer.train(train_loader, val_loader, test_loader, save_dir = "test_dir_chgnet_energy_above_hull")