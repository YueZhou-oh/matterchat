"""
MACE Regression Training using MACE's native data loading infrastructure
Supports regression tasks: energy_above_hull, bandgap, formation_energy

Based on CHGNet-style MACE architecture for stable regression training.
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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.optimize import lsq_linear

# MACE imports
from mace.data import AtomicData, load_from_xyz, config_from_atoms_list, KeySpecification
from mace.data.atomic_data import get_data_loader
from mace.tools import AtomicNumberTable
import torch_geometric.data

# Our MACE regressor
from mace_regressor_chgnet_style import create_chgnet_style_mace_regressor

# Parameters - matching your YAML config
learning_rate = 1e-4
step_size = 20
gamma = 0.5
epochs = 100
exp_name = 'mace_regression_xyz_native'
batch_size = 256
seed = 123

# Checkpoint settings
model_dir = "MACE_models"
checkpoint_dir = os.path.join(model_dir, exp_name)
os.makedirs(checkpoint_dir, exist_ok=True)

# Regression task selection with units
#task_name = "energy_above_hull"  # Regression: eV/atom
#task_name = "bandgap"           # Regression: eV
task_name = "formation_energy"   # Regression: eV/atom

# Task-specific unit information
task_units = {
    "formation_energy": "eV/atom",
    "energy_above_hull": "eV/atom", 
    "bandgap": "eV"
}
current_unit = task_units[task_name]

# Set random seeds for reproducibility
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# Setup logging
logging.basicConfig(level=logging.INFO)

print("🚀 Using MACE's native data loading infrastructure for regression")
print(f"🎯 Regression Task: {task_name} (units: {current_unit})")

# Data paths
# train_data_path = '/pscratch/sd/w/wenxu/jobs/mace/Tutorials/data/train_small.xyz'
# val_data_path = '/pscratch/sd/w/wenxu/jobs/mace/Tutorials/data/val_small.xyz'

train_data_path = '/pscratch/sd/w/wenxu/jobs/mace/Tutorials/data/train_9tasks.xyz'
val_data_path = '/pscratch/sd/w/wenxu/jobs/mace/Tutorials/data/val_9tasks.xyz'

# MACE's data loading setup
r_max = 5.0
z_table = AtomicNumberTable([i for i in range(1, 119)])  # H to Og

# Create key specification for our regression task
key_specification = KeySpecification.from_defaults()
# We'll use the task_name (e.g., "formation_energy") as our energy key for regression
key_specification.info_keys["energy"] = task_name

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

def extract_regression_statistics(configs, task_name, current_unit):
    """
    Extract regression target statistics for normalization and analysis.
    
    Args:
        configs: List of Configuration objects
        task_name: Name of the regression task
        current_unit: Unit of the task (eV/atom or eV)
    
    Returns:
        values: List of target values (properly normalized)
        stats: Dictionary with statistics (mean, std, min, max)
    """
    values = []
    
    for config in configs:
        # Get the target value from the config properties
        raw_value = config.properties.get('energy')
        
        if raw_value is not None:
            # Convert to float if it's not already
            float_value = float(raw_value)
            
            # For eV/atom tasks, divide by number of atoms
            if current_unit == "eV/atom":
                num_atoms = len(config.atomic_numbers)
                float_value = float_value / num_atoms
                
            values.append(float_value)
        else:
            print(f"⚠️  Warning: No {task_name} value found for a configuration")
            values.append(0.0)  # Default value
    
    # Calculate statistics
    values_array = np.array(values)
    stats = {
        'mean': np.mean(values_array),
        'std': np.std(values_array),
        'min': np.min(values_array),
        'max': np.max(values_array),
        'count': len(values_array)
    }
    
    return values, stats

# Extract regression targets and statistics
print(f"📊 Extracting {task_name} targets and statistics...")
train_values, train_stats = extract_regression_statistics(train_configs, task_name, current_unit)
val_values, val_stats = extract_regression_statistics(val_configs, task_name, current_unit)

print(f"📊 Training {task_name} statistics ({current_unit}):")
print(f"  Mean: {train_stats['mean']:.4f}, Std: {train_stats['std']:.4f}")
print(f"  Min: {train_stats['min']:.4f}, Max: {train_stats['max']:.4f}")
print(f"  Count: {train_stats['count']}")

print(f"📊 Validation {task_name} statistics ({current_unit}):")
print(f"  Mean: {val_stats['mean']:.4f}, Std: {val_stats['std']:.4f}")
print(f"  Min: {val_stats['min']:.4f}, Max: {val_stats['max']:.4f}")
print(f"  Count: {val_stats['count']}")

def compute_average_E0s(configs, z_table, task_name, current_unit):
    """
    Compute average atomic energies (E0s) from training data.
    This follows MACE's "average" E0s approach for proper energy baselines.
    
    Args:
        configs: List of Configuration objects
        z_table: AtomicNumberTable
        task_name: Name of the regression task
        current_unit: Unit of the task (eV/atom or eV)
    
    Returns:
        atomic_energies: Array of average atomic energies indexed by atomic number
    """
    print(f"🧮 Computing average E0s for {task_name}...")
    
    # Collect all configurations and their compositions
    compositions = []  # List of composition vectors
    energies = []      # List of total energies
    all_elements = set()
    
    # First pass: collect all unique elements
    for config in configs:
        atomic_numbers = config.atomic_numbers
        all_elements.update(atomic_numbers)
    
    all_elements = sorted(list(all_elements))
    n_elements = len(all_elements)
    element_to_idx = {element: i for i, element in enumerate(all_elements)}
    
    # Second pass: build design matrix
    for config in configs:
        # Get total energy for this configuration
        total_energy = float(config.properties.get('energy', 0.0))
        
        # For eV/atom tasks, convert to total energy for E0s computation
        # (E0s are per-atom, but we need total energies for the linear system)
        if current_unit == "eV/atom":
            num_atoms = len(config.atomic_numbers)
            # total_energy is already total energy, not per-atom
            # So we don't need to multiply here
            pass
        
        # Get atomic numbers and their counts
        atomic_numbers = config.atomic_numbers
        unique_elements, counts = np.unique(atomic_numbers, return_counts=True)
        
        # Create composition vector for this configuration
        composition = np.zeros(n_elements)
        for element, count in zip(unique_elements, counts):
            idx = element_to_idx[element]
            composition[idx] = count
        
        compositions.append(composition)
        energies.append(total_energy)
    
    # Solve for average atomic energies using least squares
    # A @ x = b, where A is composition matrix, x are atomic energies, b are total energies
    
    A = np.array(compositions)  # [n_configs, n_elements]
    b = np.array(energies)      # [n_configs]
    
    # Solve least squares
    result = lsq_linear(A, b)
    fitted_E0s = result.x
    
    # Create full atomic energies array (118 elements)
    atomic_energies = np.zeros(118)
    for i, element in enumerate(all_elements):
        atomic_energies[element - 1] = fitted_E0s[i]  # -1 because atomic numbers start from 1
    
    print(f"✅ Computed E0s for {len(all_elements)} elements:")
    for i, element in enumerate(all_elements):
        print(f"  Element {element}: {fitted_E0s[i]:.6f} {current_unit}")
    
    return atomic_energies

# Compute E0s from training data (like original MACE)
if task_name in ["formation_energy", "energy_above_hull"]:
    print(f"📊 Computing average E0s for {task_name} (following MACE's approach)...")
    atomic_energies = compute_average_E0s(train_configs, z_table, task_name, current_unit)
else:
    print(f"📊 Using zero E0s for {task_name} (not an energy-based task)")
    atomic_energies = np.zeros(118)

# Update configs with per-atom energies for eV/atom tasks
print("🔧 Updating configs with proper energy units...")
if current_unit == "eV/atom":
    for config in train_configs:
        total_energy = float(config.properties.get('energy', 0.0))
        num_atoms = len(config.atomic_numbers)
        per_atom_energy = total_energy / num_atoms
        config.properties['energy'] = per_atom_energy
    
    for config in val_configs:
        total_energy = float(config.properties.get('energy', 0.0))
        num_atoms = len(config.atomic_numbers)
        per_atom_energy = total_energy / num_atoms
        config.properties['energy'] = per_atom_energy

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

# Extract targets for training (now they're already floats)
train_targets = [float(data.energy.item()) for data in train_atomic_data]
val_targets = [float(data.energy.item()) for data in val_atomic_data]

# Check the data structure
sample = train_atomic_data[0]
print(f"🔍 Sample data structure:")
print(f"  Node attrs shape: {sample.node_attrs.shape}")
print(f"  Positions shape: {sample.positions.shape}")
print(f"  Edge index shape: {sample.edge_index.shape}")
print(f"  Energy (target): {sample.energy.item():.4f}")

# Create MACE DataLoaders
print("📦 Creating DataLoaders...")
train_loader = get_data_loader(
    train_atomic_data,
    batch_size=batch_size,
    shuffle=True,
    drop_last=False,
)

val_loader = get_data_loader(
    val_atomic_data,
    batch_size=batch_size,
    shuffle=False,
    drop_last=False,
)

print(f"✅ DataLoaders created:")
print(f"  Training batches: {len(train_loader)}")
print(f"  Validation batches: {len(val_loader)}")

# Device setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥️ Using device: {device}")

# Create MACE regressor with CHGNet-style architecture and computed E0s
print("🏗️ Creating CHGNet-style MACE regressor...")
model = create_chgnet_style_mace_regressor(
    num_elements=118,
    r_max=r_max,
    num_interactions=2,  # MACE architecture parameter
    hidden_irreps="128x0e + 128x1o",  # Match YAML config
    max_ell=3,  # Match YAML config  
    correlation=3,  # Match YAML config
    readout="mean",  # CHGNet-style pooling
    mlp_first=False,  # Pool first, then MLP (CHGNet style)
    regression_hidden_dim=64,  # Regression MLP size
    atomic_energies=atomic_energies,  # Use computed E0s like original MACE
).to(device)

print(f"✅ Model created with {model.num_params:,} parameters")

# Setup training components for regression
criterion = nn.MSELoss()  # Mean Squared Error for regression
optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

# Initialize wandb
wandb.init(
    project=exp_name,
    name=f"{task_name}_chgnet_regression",
    config={
        "learning_rate": learning_rate,
        "epochs": epochs,
        "batch_size": batch_size,
        "task": task_name,
        "task_units": current_unit,
        "model": "MACE_CHGNet_regression",
        "r_max": r_max,
        "target_mean": train_stats['mean'],
        "target_std": train_stats['std'],
    }
)

# Model ready for training
print("🚀 Model initialized successfully")

# Training loop
print("🚀 Starting regression training...")
best_val_mae = float('inf')
patience = 50
patience_counter = 0

for epoch in range(epochs):
    # Training phase
    model.train()
    train_losses = []
    train_preds = []
    train_true = []
    
    for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} - Training"):
        optimizer.zero_grad()
        
        # The batch is already an AtomicData object from MACE's DataLoader
        batch = batch.to(device)

        # Extract targets (stored in energy field)
        targets = batch.energy.float()  # [batch_size] - regression targets
        
        # Prepare data dictionary for model
        data_dict = {
            'node_attrs': batch.node_attrs,
            'positions': batch.positions,
            'edge_index': batch.edge_index,
            'shifts': batch.shifts,
            'cell': batch.cell,
            'batch': batch.batch,
        }
        
        # Forward pass
        predictions = model(data_dict)  # [batch_size] - regression predictions
        
        loss = criterion(predictions, targets)
        loss.backward()
        optimizer.step()
        
        train_losses.append(loss.item())
        train_preds.extend(predictions.detach().cpu().numpy())
        train_true.extend(targets.detach().cpu().numpy())
    
    # Validation phase
    model.eval()
    val_losses = []
    val_preds = []
    val_true = []
    
    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            targets = batch.energy.float()
            
            data_dict = {
                'node_attrs': batch.node_attrs,
                'positions': batch.positions,
                'edge_index': batch.edge_index,
                'shifts': batch.shifts,
                'cell': batch.cell,
                'batch': batch.batch,
            }
            
            predictions = model(data_dict)
            loss = criterion(predictions, targets)
            
            val_losses.append(loss.item())
            val_preds.extend(predictions.cpu().numpy())
            val_true.extend(targets.cpu().numpy())
    
    # Calculate metrics
    avg_train_loss = np.mean(train_losses)
    avg_val_loss = np.mean(val_losses)
    
    # Regression metrics
    train_mae = mean_absolute_error(train_true, train_preds)
    train_rmse = np.sqrt(mean_squared_error(train_true, train_preds))
    train_r2 = r2_score(train_true, train_preds)
    
    val_mae = mean_absolute_error(val_true, val_preds)
    val_rmse = np.sqrt(mean_squared_error(val_true, val_preds))
    val_r2 = r2_score(val_true, val_preds)
    
    # Update learning rate
    scheduler.step()
    
    print(f"Epoch {epoch+1}:")
    print(f"  Train Loss: {avg_train_loss:.6f}, Train MAE: {train_mae:.4f} {current_unit}, Train RMSE: {train_rmse:.4f} {current_unit}, Train R²: {train_r2:.4f}")
    print(f"  Val Loss: {avg_val_loss:.6f}, Val MAE: {val_mae:.4f} {current_unit}, Val RMSE: {val_rmse:.4f} {current_unit}, Val R²: {val_r2:.4f}")
    
    # Debug: Check prediction distribution every 10 epochs
    if epoch % 10 == 0:
        print(f"  📊 Train predictions: min={np.min(train_preds):.4f}, max={np.max(train_preds):.4f}, mean={np.mean(train_preds):.4f}")
        print(f"  📊 Val predictions: min={np.min(val_preds):.4f}, max={np.max(val_preds):.4f}, mean={np.mean(val_preds):.4f}")
        print(f"  📊 Train targets: min={np.min(train_true):.4f}, max={np.max(train_true):.4f}, mean={np.mean(train_true):.4f}")
        print(f"  📊 Val targets: min={np.min(val_true):.4f}, max={np.max(val_true):.4f}, mean={np.mean(val_true):.4f}")
    
    # Log to wandb
    wandb.log({
        "epoch": epoch,
        "train_loss": avg_train_loss,
        "val_loss": avg_val_loss,
        "train_mae": train_mae,
        "train_rmse": train_rmse,
        "train_r2": train_r2,
        "val_mae": val_mae,
        "val_rmse": val_rmse,
        "val_r2": val_r2,
        "learning_rate": scheduler.get_last_lr()[0],
    })
    
    # Save best model based on validation MAE
    if val_mae < best_val_mae:
        best_val_mae = val_mae
        patience_counter = 0
        
        # Save checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_mae': val_mae,
            'val_rmse': val_rmse,
            'val_r2': val_r2,
            'train_stats': train_stats,
        }
        torch.save(checkpoint, os.path.join(checkpoint_dir, f'best_model_{task_name}_regression.pt'))
        print(f"🎯 New best validation MAE: {val_mae:.4f} {current_unit}")
        
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"⏰ Early stopping triggered after {patience} epochs without improvement")
            break

print("✅ Training completed!")
print(f"🏆 Best validation MAE: {best_val_mae:.4f} {current_unit}")

# Final evaluation
print("\n📊 Final Model Evaluation:")
print(f"Task: {task_name} (units: {current_unit})")
print(f"Best Validation MAE: {best_val_mae:.4f} {current_unit}")
print(f"Training Data Range: [{train_stats['min']:.4f}, {train_stats['max']:.4f}] {current_unit}")
print(f"Training Data Mean ± Std: {train_stats['mean']:.4f} ± {train_stats['std']:.4f} {current_unit}")

wandb.finish()
