"""
MACE Regression using CHGNet-style Pooling
Uses MACE node embeddings with CHGNet's pooling pattern for regression tasks.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Type, Callable, Any, Union

from mace.modules.models import MACE
from mace.modules.blocks import (
    InteractionBlock,
    RealAgnosticInteractionBlock,
)
from mace.tools.scatter import scatter_sum, scatter_mean
from e3nn import o3


class CHGNetStyleRegressionMLP(nn.Module):
    """Simple MLP for regression exactly like CHGNet's MLP."""

    def __init__(self, input_dim: int, output_dim: int = 1, hidden_dim: int = 64):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),  # CHGNet uses ReLU by default
            nn.Linear(hidden_dim, output_dim)  # Output single value for regression
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class MACERegressorCHGNetStyle(MACE):
    """MACE regressor using CHGNet-style pooling with stable node embeddings."""
    
    def __init__(
        self,
        regression_hidden_dim: int = 64,
        readout: str = "mean",
        mlp_first: bool = False,  # CHGNet style: pool first, then MLP
        **mace_kwargs
    ):
        # Set atomic energies - use "average" like original MACE for proper regression
        if 'atomic_energies' not in mace_kwargs:
            # For regression tasks, we should use proper E0s, not zeros
            # This will be computed from the training data (average atomic energies)
            num_elements = mace_kwargs.get('num_elements', 118)
            # Initialize to zeros for now - will be updated with computed averages
            mace_kwargs['atomic_energies'] = np.zeros(num_elements)
        
        # Initialize parent MACE model
        super().__init__(**mace_kwargs)
        
        # Regression parameters
        self.regression_task = True
        self.readout = readout
        self.mlp_first = mlp_first
        
        # Get the hidden dimension from MACE
        hidden_irreps = mace_kwargs.get('hidden_irreps', o3.Irreps("128x0e + 128x1o"))
        if isinstance(hidden_irreps, str):
            hidden_irreps = o3.Irreps(hidden_irreps)
        
        # Use the scalar part dimension (like CHGNet's atom_fea_dim)
        scalar_dim = hidden_irreps.count(o3.Irrep(0, 1))
        
        # CHGNet-style regression MLP
        self.regression_mlp = CHGNetStyleRegressionMLP(
            input_dim=scalar_dim,
            output_dim=1,  # Single output for regression
            hidden_dim=regression_hidden_dim
        )
        
        print(f"MACE regressor initialized with {self.num_params:,} parameters")
        
    def forward(self, data: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Forward pass using CHGNet-style approach for regression."""
        
        # Add required fields if missing
        if "shifts" not in data or data["shifts"] is None:
            num_edges = data["edge_index"].shape[1]
            data["shifts"] = torch.zeros((num_edges, 3), device=data["edge_index"].device)
        
        if "cell" not in data or data["cell"] is None:
            num_graphs = data["batch"].max().item() + 1
            data["cell"] = torch.eye(3, device=data["batch"].device).unsqueeze(0).repeat(num_graphs, 1, 1)
        
        # CHGNet-style approach: Use MACE node embeddings with CHGNet's pooling pattern
        # Skip MACE interactions to avoid feature collapse (same fix as classification)
        
        try:
            # 1. Node embedding (like CHGNet's atom_embedding)
            atom_feas = self.node_embedding(data["node_attrs"])  # [num_nodes, hidden_dim]
            
            # 2. Get edge features (needed for potential future message passing)
            from mace.modules.utils import get_edge_vectors_and_lengths
            vectors, lengths = get_edge_vectors_and_lengths(
                positions=data["positions"],
                edge_index=data["edge_index"],
                shifts=data["shifts"]
            )
            
            edge_attrs = self.spherical_harmonics(vectors)
            edge_feats, cutoff = self.radial_embedding(
                lengths, data["node_attrs"], data["edge_index"], self.atomic_numbers
            )
            
            # 3. Skip MACE interaction layers - they cause feature collapse
            # Use initial node embeddings directly (like working classification version)
            # This preserves feature diversity needed for regression
            
            # Fix cutoff issue if needed (same as classification)
            if cutoff is None:
                cutoff = self.radial_embedding.cutoff_fn(lengths)
            
            # 4. Extract scalar features from initial node embeddings (like CHGNet extracts from atom_feas)
            scalar_features = atom_feas[:, :self.regression_mlp.layers[0].in_features]
            
            # 5. CHGNet-style pooling and regression
            # Key difference from classification: output is continuous value, not discrete classes
            batch_indices = data["batch"]
            num_graphs = batch_indices.max().item() + 1
            
            if self.mlp_first:
                # CHGNet style 1: MLP first, then pool
                node_outputs = self.regression_mlp(scalar_features)  # [num_nodes, 1]
                if self.readout == "mean":
                    graph_outputs = scatter_mean(node_outputs, batch_indices, dim=0, dim_size=num_graphs)
                else:
                    graph_outputs = scatter_sum(node_outputs, batch_indices, dim=0, dim_size=num_graphs)
            else:
                # CHGNet style 2: Pool first, then MLP (more common and stable)
                if self.readout == "mean":
                    crystal_feas = scatter_mean(scalar_features, batch_indices, dim=0, dim_size=num_graphs)
                else:
                    crystal_feas = scatter_sum(scalar_features, batch_indices, dim=0, dim_size=num_graphs)
                
                graph_outputs = self.regression_mlp(crystal_feas)  # [num_graphs, 1]
            
            # 6. Return regression values (no activation needed for regression)
            return graph_outputs.squeeze(-1)  # [num_graphs] - remove last dimension
            
        except Exception as e:
            print(f"❌ Error in CHGNet-style MACE regression forward: {e}")
            print(f"Data shapes: {[(k, v.shape if isinstance(v, torch.Tensor) else type(v)) for k, v in data.items()]}")
            raise e

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def create_chgnet_style_mace_regressor(
    num_elements: int = 118,
    r_max: float = 5.0,
    num_interactions: int = 2,
    hidden_irreps: str = "128x0e + 128x1o",
    max_ell: int = 3,
    correlation: int = 3,
    readout: str = "mean",
    mlp_first: bool = False,
    regression_hidden_dim: int = 64,
    **kwargs
):
    """Create a CHGNet-style MACE regressor."""
    
    return MACERegressorCHGNetStyle(
        r_max=r_max,
        num_bessel=8,
        num_polynomial_cutoff=5,
        max_ell=max_ell,
        interaction_cls=RealAgnosticInteractionBlock,
        interaction_cls_first=RealAgnosticInteractionBlock,
        num_interactions=num_interactions,
        num_elements=num_elements,
        hidden_irreps=o3.Irreps(hidden_irreps),
        MLP_irreps=o3.Irreps("16x0e"),
        avg_num_neighbors=1.0,
        atomic_numbers=list(range(1, num_elements + 1)),
        correlation=correlation,
        gate=torch.nn.functional.silu,
        readout=readout,
        mlp_first=mlp_first,
        regression_hidden_dim=regression_hidden_dim,
        **kwargs
    )
