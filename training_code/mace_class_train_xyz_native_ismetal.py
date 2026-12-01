"""
MACE Classification Training using MACE's native data loading infrastructure
This uses MACE's built-in XYZ loading and DataLoader, which should be much more stable

Model Selection:
- Set classifier_style = "schnet" for SchNet-style aggregation (recommended for stability)
- Set classifier_style = "chgnet" for CHGNet-style pooling (alternative approach)
"""

import os
import random
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import wandb
from sklearn.metrics import accuracy_score

# MACE imports
from mace.data import AtomicData, load_from_xyz, config_from_atoms_list, KeySpecification
from mace.data.atomic_data import get_data_loader
from mace.tools import AtomicNumberTable
import torch_geometric.data

# Our MACE classifiers
from mace_class_schnet_style import create_schnet_style_mace_classifier
from mace_class_chgnet_style import create_chgnet_style_mace_classifier

# Model selection - choose classifier style
classifier_style = "chgnet"  # Options: "schnet" or "chgnet"

# Parameters - matching your YAML config
learning_rate = 1e-4  # Match SchNet learning rate
step_size = 20
gamma = 0.5
epochs = 200
exp_name = 'mace_class_xyz_native_1007_chgnet'
batch_size = 256
# seed = 123

# Checkpoint settings
model_dir = "MACE_models"
checkpoint_dir = os.path.join(model_dir, exp_name)
os.makedirs(checkpoint_dir, exist_ok=True)
#task_class = "exp_observe"
task_class = "is_metal"
classification_classes = 2

# Set random seeds
# torch.manual_seed(seed)
# np.random.seed(seed)
# random.seed(seed)
# if torch.cuda.is_available():
#     torch.cuda.manual_seed(seed)
#     torch.cuda.manual_seed_all(seed)

# Setup logging
logging.basicConfig(level=logging.INFO)

print("🚀 Using MACE's native data loading infrastructure")

# Data paths
# train_data_path = '/pscratch/sd/w/wenxu/jobs/mace/Tutorials/data/train_small.xyz'
# val_data_path = '/pscratch/sd/w/wenxu/jobs/mace/Tutorials/data/val_small.xyz'

train_data_path = '/pscratch/sd/w/wenxu/jobs/mace/Tutorials/data/train_9tasks.xyz'
val_data_path = '/pscratch/sd/w/wenxu/jobs/mace/Tutorials/data/val_9tasks.xyz'
# MACE's data loading setup
r_max = 5.0
z_table = AtomicNumberTable([i for i in range(1, 119)])  # H to Og

# Create key specification for our classification task
key_specification = KeySpecification.from_defaults()
# We'll use the task_class (e.g., "exp_observe") as our energy key for classification
key_specification.info_keys["energy"] = task_class

print("📂 Loading data using MACE's infrastructure...")

# Load training data
print("Loading training data...")
_, train_configs = load_from_xyz(
    file_path=train_data_path,
    key_specification=key_specification,
    head_name="Default",
    no_data_ok=True,
)

# Load validation data
print("Loading validation data...")
_, val_configs = load_from_xyz(
    file_path=val_data_path,
    key_specification=key_specification,
    head_name="Default",
    no_data_ok=True,
)

print(f"✅ Loaded datasets:")
print(f"  Training: {len(train_configs)} configurations")
print(f"  Validation: {len(val_configs)} configurations")

# Convert to AtomicData objects
print("🔧 Converting to AtomicData objects...")
train_atomic_data = [
    AtomicData.from_config(
        config=config,
        z_table=z_table,
        cutoff=r_max,
        heads=["Default"]
    )
    for config in train_configs
]

val_atomic_data = [
    AtomicData.from_config(
        config=config,
        z_table=z_table,
        cutoff=r_max,
        heads=["Default"]
    )
    for config in val_configs
]

print(f"✅ Created AtomicData objects:")
print(f"  Training: {len(train_atomic_data)} samples")
print(f"  Validation: {len(val_atomic_data)} samples")


#!small dataset
# train_atomic_data = train_atomic_data[:1000]
# val_atomic_data = val_atomic_data[:500]


# Check the data structure
sample = train_atomic_data[0]
print(f"🔍 Sample data structure:")
print(f"  Keys: {list(sample.keys)}")
print(f"  Node attrs shape: {sample.node_attrs.shape}")
print(f"  Positions shape: {sample.positions.shape}")
print(f"  Edge index shape: {sample.edge_index.shape}")
print(f"  Energy: {sample.energy}")

# Extract labels for classification
print("🏷️ Extracting classification labels...")
train_labels = []
val_labels = []

for data in train_atomic_data:
    # The energy field should contain our classification label
    label = int(data.energy.item()) if data.energy is not None else 0
    train_labels.append(label)

for data in val_atomic_data:
    label = int(data.energy.item()) if data.energy is not None else 0
    val_labels.append(label)

print(f"📊 Label distribution:")
print(f"  Training: {np.bincount(train_labels)}")
print(f"  Validation: {np.bincount(val_labels)}")

# Create MACE DataLoaders
print("📦 Creating DataLoaders...")
train_loader = get_data_loader(
    train_atomic_data,
    batch_size=batch_size,
    shuffle=True,
    drop_last=True,
)

val_loader = get_data_loader(
    val_atomic_data,
    batch_size=batch_size,
    shuffle=False,
    drop_last=False,
)

# Device setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥️ Using device: {device}")

# Create MACE classifier based on selected style
print(f"🏗️ Creating {classifier_style.upper()}-style MACE classifier...")

if classifier_style == "schnet":
    model = create_schnet_style_mace_classifier(
        num_elements=118,
        classification_classes=classification_classes,
        r_max=r_max,
        num_interactions=2,  # MACE architecture parameter
        hidden_irreps="128x0e + 128x1o",  # Match YAML config
        max_ell=3,  # Match YAML config  
        correlation=3,  # Match YAML config
        reduce="mean",  # SchNet-style feature aggregation
        classification_hidden_dim=64,  # Classification MLP size
    ).to(device)
elif classifier_style == "chgnet":
    model = create_chgnet_style_mace_classifier(
        num_elements=118,
        classification_classes=classification_classes,
        r_max=r_max,
        num_interactions=2,  # MACE architecture parameter
        hidden_irreps="128x0e + 128x1o",  # Match YAML config
        max_ell=3,  # Match YAML config  
        correlation=3,  # Match YAML config
        readout="mean",  # CHGNet-style pooling
        mlp_first=False,  # Pool first, then MLP (CHGNet style)
    ).to(device)
else:
    raise ValueError(f"Unknown classifier_style: {classifier_style}. Choose 'schnet' or 'chgnet'")

print(f"✅ Model created with {model.num_params:,} parameters")

# Setup training components with class balancing
train_class_counts = np.bincount(train_labels)
class_weights = len(train_labels) / (len(train_class_counts) * train_class_counts)
class_weights_tensor = torch.FloatTensor(class_weights).to(device)

print(f"📊 Class distribution: {train_class_counts}")
print(f"⚖️  Using class weights: {class_weights}")

criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

# Initialize wandb
wandb.init(
    project=exp_name,
    name=f"{task_class}_{classifier_style}_style_classification",
    config={
        "learning_rate": learning_rate,
        "epochs": epochs,
        "batch_size": batch_size,
        "task": task_class,
        "classifier_style": classifier_style,
        "model": f"MACE_{classifier_style.upper()}_style",
        "r_max": r_max,
    }
)

# Model ready for training
print("🚀 Model initialized successfully")

# Training loop
print("🚀 Starting full training...")
best_val_acc = 0.0
patience = 50
patience_counter = 0

for epoch in range(epochs):
    # Training
    model.train()
    train_loss = 0.0
    train_preds = []
    train_targets = []
    
    for batch in tqdm(train_loader, desc=f"Epoch {epoch} Training"):
        # The batch is already an AtomicData object from MACE's DataLoader
        batch = batch.to(device)
        

        # Extract labels (stored in energy field)
        labels = batch.energy.long()  # Convert to long for CrossEntropyLoss
        
        optimizer.zero_grad()
        
        # Convert AtomicData to our expected format
        data_dict = {
            'node_attrs': batch.node_attrs,
            'positions': batch.positions,
            'edge_index': batch.edge_index,
            'shifts': batch.shifts,
            'cell': batch.cell,
            'batch': batch.batch,
        }
        
        #breakpoint()
        # Forward pass
        logits = model(data_dict)  # [batch_size, num_classes] - raw logits

        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        
        # Store predictions for accuracy calculation
        preds = logits.argmax(dim=1)
        train_preds.extend(preds.cpu().numpy())
        train_targets.extend(labels.cpu().numpy())
    
    # Validation
    model.eval()
    val_loss = 0.0
    val_preds = []
    val_targets = []
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc=f"Epoch {epoch} Validation"):
            batch = batch.to(device)
            labels = batch.energy.long()
            
            data_dict = {
                'node_attrs': batch.node_attrs,
                'positions': batch.positions,
                'edge_index': batch.edge_index,
                'shifts': batch.shifts,
                'cell': batch.cell,
                'batch': batch.batch,
            }
            
            logits = model(data_dict)
            
            loss = criterion(logits, labels)
            val_loss += loss.item()
            
            preds = logits.argmax(dim=1)
            val_preds.extend(preds.cpu().numpy())
            val_targets.extend(labels.cpu().numpy())
    
    # Calculate metrics
    train_acc = accuracy_score(train_targets, train_preds)
    val_acc = accuracy_score(val_targets, val_preds)
    
    avg_train_loss = train_loss / len(train_loader)
    avg_val_loss = val_loss / len(val_loader)
    
    print(f"Epoch {epoch}:")
    print(f"  Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f}")
    print(f"  Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.4f}")
    
    # Debug: Check prediction distribution every 10 epochs
    if epoch % 10 == 0:
        print(f"  📊 Train predictions: {np.bincount(train_preds, minlength=classification_classes)}")
        print(f"  📊 Val predictions: {np.bincount(val_preds, minlength=classification_classes)}")
        
        unique_val_preds = len(np.unique(val_preds))
        if unique_val_preds == 1:
            print(f"  ⚠️  WARNING: Model predicting only class {val_preds[0]}")
    
    # Log to wandb
    wandb.log({
        "epoch": epoch,
        "train_loss": avg_train_loss,
        "train_acc": train_acc,
        "val_loss": avg_val_loss,
        "val_acc": val_acc,
        "lr": optimizer.param_groups[0]['lr']
    })
    
    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        patience_counter = 0
        
        # Save checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_acc,
            'train_acc': train_acc,
            'classifier_style': classifier_style,
        }
        torch.save(checkpoint, os.path.join(checkpoint_dir, f'best_model_{task_class}_{classifier_style}.pt'))
        print(f"🎯 New best validation accuracy: {val_acc:.4f}")
        
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"⏰ Early stopping after {patience} epochs without improvement")
            break
    
    scheduler.step()

print(f"🎉 Training completed! Best validation accuracy: {best_val_acc:.4f}")
wandb.finish()
