from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Sequence

import torch
from pymatgen.core import Structure
from torch import Tensor, nn


from Model.chgnet_lib.graph import CrystalGraph, CrystalGraphConverter
from Model.chgnet_lib.graph.crystalgraph import datatype
from Model.chgnet_lib.model.composition_model import AtomRef
from Model.chgnet_lib.model.encoders import AngleEncoder, AtomEmbedding, BondEncoder
from Model.chgnet_lib.model.functions import MLP, GatedMLP, find_normalization
from Model.chgnet_lib.model.layers import (
    AngleUpdate,
    AtomConv,
    BondConv,
    GraphAttentionReadOut,
    GraphPooling,
)
## MACE
torch.serialization.add_safe_globals([slice])
from e3nn import o3
from pymatgen.io.ase import AseAtomsAdaptor

from mace import data as mace_data
from mace.calculators import mace_mp
from mace.tools import AtomicNumberTable, torch_geometric



if TYPE_CHECKING:
    from Model.chgnet_lib import PredTask


class CHGNet(nn.Module):
    """Crystal Hamiltonian Graph neural Network
    A model that takes in a crystal graph and output energy, force, magmom, stress.
    """

    def __init__(
        self,
        atom_fea_dim: int = 64,
        bond_fea_dim: int = 64,
        angle_fea_dim: int = 64,
        composition_model: str | nn.Module = "MPtrj",
        num_radial: int = 9,
        num_angular: int = 9,
        n_conv: int = 4,
        atom_conv_hidden_dim: Sequence[int] | int = 64,
        update_bond: bool = True,
        bond_conv_hidden_dim: Sequence[int] | int = 64,
        update_angle: bool = True,
        angle_layer_hidden_dim: Sequence[int] | int = 0,
        conv_dropout: float = 0,
        read_out: str = "ave",
        mlp_hidden_dims: Sequence[int] | int = (64, 64),
        mlp_dropout: float = 0,
        mlp_first: bool = True,
        is_intensive: bool = True,
        non_linearity: Literal["silu", "relu", "tanh", "gelu"] = "relu",
        atom_graph_cutoff: int = 5,
        bond_graph_cutoff: int = 3,
        cutoff_coeff: int = 5,
        learnable_rbf: bool = True,
        **kwargs,
    ) -> None:
        """Initialize the CHGNet.

        Args:
            atom_fea_dim (int): atom feature vector embedding dimension.
                Default = 64
            bond_fea_dim (int): bond feature vector embedding dimension.
                Default = 64
            angle_fea_dim (int): angle feature vector embedding dimension.
                Default = 64
            bond_fea_dim (int): angle feature vector embedding dimension.
                Default = 64
            composition_model (nn.Module, optional): attach a composition model to
                predict energy or initialize a pretrained linear regression (AtomRef).
                Default = None
            num_radial (int): number of radial basis used in bond basis expansion.
                Default = 9
            num_angular (int): number of angular basis used in angle basis expansion.
                Default = 9
            n_conv (int): number of interaction blocks.
                Default = 4
                Note: last interaction block contain only an atom_conv layer
            atom_conv_hidden_dim (List or int): hidden dimensions of
                atom convolution layers.
                Default = 64
            update_bond (bool): whether to use bond_conv_layer in bond graph to
                update bond embeddings
                Default = True.
            bond_conv_hidden_dim (List or int): hidden dimensions of
                bond convolution layers.
                Default = 64
            update_angle (bool): whether to use angle_update_layer to
                update angle embeddings.
                Default = True
            angle_layer_hidden_dim (List or int): hidden dimensions of angle layers.
                Default = 0
            conv_dropout (float): dropout rate in all conv_layers.
                Default = 0
            read_out (str): method for pooling layer, 'ave' for standard
                average pooling, 'attn' for multi-head attention.
                Default = "ave"
            mlp_hidden_dims (int or list): readout multilayer perceptron
                hidden dimensions.
                Default = [64, 64]
            mlp_dropout (float): dropout rate in readout MLP.
                Default = 0.
            is_intensive (bool): whether the energy training label is intensive
                i.e. energy per atom.
                Default = True
            non_linearity ('silu' | 'relu' | 'tanh' | 'gelu'): The name of the
                activation function to use in the gated MLP.
                Default = "silu".
            mlp_first (bool): whether to apply mlp fist then pooling.
                Default = True
            atom_graph_cutoff (float): cutoff radius (A) in creating atom_graph,
                this need to be consistent with the value in training dataloader
                Default = 5
            bond_graph_cutoff (float): cutoff radius (A) in creating bond_graph,
                this need to be consistent with value in training dataloader
                Default = 3
            cutoff_coeff (float): cutoff strength used in graph smooth cutoff function.
                the smaller this coeff is, the smoother the basis is
                Default = 5
            learnable_rbf (bool): whether to set the frequencies in rbf and Fourier
                basis functions learnable.
                Default = True
            **kwargs: Additional keyword arguments
        """
        # Store model args for reconstruction
        self.model_args = {
            k: v
            for k, v in locals().items()
            if k not in ["self", "__class__", "kwargs"]
        }
        self.model_args.update(kwargs)

        super().__init__()
        self.atom_fea_dim = atom_fea_dim
        self.bond_fea_dim = bond_fea_dim
        self.is_intensive = is_intensive
        self.n_conv = n_conv

        # Optionally, define composition model
        if isinstance(composition_model, nn.Module):
            self.composition_model = composition_model
        elif isinstance(composition_model, str):
            self.composition_model = AtomRef(is_intensive=is_intensive)
            self.composition_model.initialize_from(composition_model)
        else:
            self.composition_model = None

        if self.composition_model is not None:
            # fixed composition_model weights
            for param in self.composition_model.parameters():
                param.requires_grad = False

        # Define Crystal Graph Converter
        self.graph_converter = CrystalGraphConverter(
            atom_graph_cutoff=atom_graph_cutoff, bond_graph_cutoff=bond_graph_cutoff
        )

        # Define embedding layers
        self.atom_embedding = AtomEmbedding(atom_feature_dim=atom_fea_dim)
        self.bond_basis_expansion = BondEncoder(
            atom_graph_cutoff=atom_graph_cutoff,
            bond_graph_cutoff=bond_graph_cutoff,
            num_radial=num_radial,
            cutoff_coeff=cutoff_coeff,
            learnable=learnable_rbf,
        )
        self.bond_embedding = nn.Linear(
            in_features=num_radial, out_features=bond_fea_dim, bias=False
        )
        self.bond_weights_ag = nn.Linear(
            in_features=num_radial, out_features=atom_fea_dim, bias=False
        )
        self.bond_weights_bg = nn.Linear(
            in_features=num_radial, out_features=bond_fea_dim, bias=False
        )
        self.angle_basis_expansion = AngleEncoder(
            num_angular=num_angular, learnable=learnable_rbf
        )
        self.angle_embedding = nn.Linear(
            in_features=num_angular, out_features=angle_fea_dim, bias=False
        )

        # Define convolutional layers
        conv_norm = kwargs.pop("conv_norm", None)
        gMLP_norm = kwargs.pop("gMLP_norm", None)
        atom_graph_layers = []
        for _i in range(n_conv):
            atom_graph_layers.append(
                AtomConv(
                    atom_fea_dim=atom_fea_dim,
                    bond_fea_dim=bond_fea_dim,
                    hidden_dim=atom_conv_hidden_dim,
                    dropout=conv_dropout,
                    activation=non_linearity,
                    norm=conv_norm,
                    gMLP_norm=gMLP_norm,
                    use_mlp_out=True,
                    resnet=True,
                )
            )
        self.atom_conv_layers = nn.ModuleList(atom_graph_layers)

        if update_bond is True:
            bond_graph_layers = [
                BondConv(
                    atom_fea_dim=atom_fea_dim,
                    bond_fea_dim=bond_fea_dim,
                    angle_fea_dim=angle_fea_dim,
                    hidden_dim=bond_conv_hidden_dim,
                    dropout=conv_dropout,
                    activation=non_linearity,
                    norm=conv_norm,
                    gMLP_norm=gMLP_norm,
                    use_mlp_out=True,
                    resnet=True,
                )
                for _ in range(n_conv - 1)
            ]
            self.bond_conv_layers = nn.ModuleList(bond_graph_layers)
        else:
            self.bond_conv_layers = [None for _ in range(n_conv - 1)]

        if update_angle is True:
            angle_layers = [
                AngleUpdate(
                    atom_fea_dim=atom_fea_dim,
                    bond_fea_dim=bond_fea_dim,
                    angle_fea_dim=angle_fea_dim,
                    hidden_dim=angle_layer_hidden_dim,
                    dropout=conv_dropout,
                    activation=non_linearity,
                    norm=conv_norm,
                    gMLP_norm=gMLP_norm,
                    resnet=True,
                )
                for _ in range(n_conv - 1)
            ]
            self.angle_layers = nn.ModuleList(angle_layers)
        else:
            self.angle_layers = [None for _ in range(n_conv - 1)]

        # Define readout layer
        self.site_wise = nn.Linear(atom_fea_dim, 1)
        self.readout_norm = find_normalization(
            name=kwargs.pop("readout_norm", None), dim=atom_fea_dim
        )
        self.mlp_first = mlp_first
        if mlp_first:
            self.read_out_type = "sum"
            input_dim = atom_fea_dim
            self.pooling = GraphPooling(average=False)
        elif read_out in ["attn", "weighted"]:
            self.read_out_type = "attn"
            num_heads = kwargs.pop("num_heads", 3)
            self.pooling = GraphAttentionReadOut(
                atom_fea_dim, num_head=num_heads, average=True
            )
            input_dim = atom_fea_dim * num_heads
        else:
            self.read_out_type = "ave"
            input_dim = atom_fea_dim
            self.pooling = GraphPooling(average=True)
        if kwargs.pop("final_mlp", "MLP") in ["normal", "MLP"]:
            self.mlp = MLP(
                input_dim=input_dim,
                hidden_dim=mlp_hidden_dims,
                output_dim=1,
                dropout=mlp_dropout,
                activation=non_linearity,
            )
        else:
            self.mlp = nn.Sequential(
                GatedMLP(
                    input_dim=input_dim,
                    hidden_dim=mlp_hidden_dims,
                    output_dim=mlp_hidden_dims[-1],
                    dropout=mlp_dropout,
                    activation=non_linearity,
                ),
                nn.Linear(in_features=mlp_hidden_dims[-1], out_features=1),
            )
        self.feature_dim = atom_fea_dim
        print(
            f"CHGNet initialized with {sum(p.numel() for p in self.parameters()):,} "
            f"parameters"
        )

    def forward(
        self,
        graphs: Sequence[CrystalGraph],
        task: PredTask = "e",
        return_atom_feas: bool = False,
        return_crystal_feas: bool = False,
    ) -> dict:
        """Get prediction associated with input graphs
        Args:
            graphs (List): a list of CrystalGraphs
            task (str): the prediction task
                        eg: 'e', 'em', 'ef', 'efs', 'efsm'
                Default = 'e'
            return_atom_feas (bool): whether to return the atom features before last
                conv layer
                Default = False
            return_crystal_feas (bool): whether to return crystal feature
                Default = False
        Returns:
            model output (dict).
        """
        compute_force = "f" in task
        compute_stress = "s" in task
        site_wise = "m" in task

        # Optionally, make composition model prediction
        comp_energy = (
            0 if self.composition_model is None else self.composition_model(graphs)
        )

        # Make batched graph
        batched_graph = BatchedGraph.from_graphs_batch(
            graphs,
            bond_basis_expansion=self.bond_basis_expansion,
            angle_basis_expansion=self.angle_basis_expansion,
            compute_stress=compute_stress,
        )

        # Pass to model
        feas_embedding = self._compute_embedding(
            batched_graph,
            site_wise=site_wise,
            compute_force=compute_force,
            compute_stress=compute_stress,
            return_atom_feas=return_atom_feas,
            return_crystal_feas=return_crystal_feas,
        )
        # prediction["e"] += comp_energy
        return feas_embedding

    def _compute_embedding(
        self,
        g,
        site_wise: bool = False,
        compute_force: bool = False,
        compute_stress: bool = False,
        return_atom_feas: bool = False,
        return_crystal_feas: bool = False,
    ) -> dict:
        """Get Energy, Force, Stress, Magmom associated with input graphs
        force = - d(Energy)/d(atom_positions)
        stress = 1/V * d(Energy)/d(strain).

        Args:
            g (BatchedGraph): batched graph
            site_wise (bool): whether to compute magmom.
                Default = False
            compute_force (bool): whether to compute force.
                Default = False
            compute_stress (bool): whether to compute stress.
                Default = False
            return_atom_feas (bool): whether to return atom features
                Default = False
            return_crystal_feas (bool): whether to return crystal features,
                only available if self.mlp_first is False
                Default = False

        Returns:
            prediction (dict): containing the fields:
                e (Tensor) : energy of structures [batch_size, 1]
                f (Tensor) : force on atoms [num_batch_atoms, 3]
                s (Tensor) : stress of structure [3 * batch_size, 3]
                m (Tensor) : magnetic moments of sites [num_batch_atoms, 3]
        """
        prediction = {}
        atoms_per_graph = torch.bincount(g.atom_owners)
        prediction["atoms_per_graph"] = atoms_per_graph

        # Embed Atoms, Bonds and Angles
        atom_feas = self.atom_embedding(
            g.atomic_numbers - 1
        )  # let H be the first embedding column
        bond_feas = self.bond_embedding(g.bond_bases_ag)
        bond_weights_ag = self.bond_weights_ag(g.bond_bases_ag)
        bond_weights_bg = self.bond_weights_bg(g.bond_bases_bg)
        if len(g.angle_bases) != 0:
            angle_feas = self.angle_embedding(g.angle_bases)

        # Message Passing
        for idx, (atom_layer, bond_layer, angle_layer) in enumerate(
            zip(self.atom_conv_layers[:-1], self.bond_conv_layers, self.angle_layers)
        ):
            # Atom Conv
            atom_feas = atom_layer(
                atom_feas=atom_feas,
                bond_feas=bond_feas,
                bond_weights=bond_weights_ag,
                atom_graph=g.batched_atom_graph,
                directed2undirected=g.directed2undirected,
            )

            # Bond Conv
            if len(g.angle_bases) != 0 and bond_layer is not None:
                bond_feas = bond_layer(
                    atom_feas=atom_feas,
                    bond_feas=bond_feas,
                    bond_weights=bond_weights_bg,
                    angle_feas=angle_feas,
                    bond_graph=g.batched_bond_graph,
                )

                # Angle Update
                if angle_layer is not None:
                    angle_feas = angle_layer(
                        atom_feas=atom_feas,
                        bond_feas=bond_feas,
                        angle_feas=angle_feas,
                        bond_graph=g.batched_bond_graph,
                    )
            if idx == self.n_conv - 2:
                if return_atom_feas is True:
                    prediction["atom_fea"] = torch.split(
                        atom_feas, atoms_per_graph.tolist()
                    )
                # Compute site-wise magnetic moments
                if site_wise:
                    magmom = torch.abs(self.site_wise(atom_feas))
                    prediction["m"] = list(
                        torch.split(magmom.view(-1), atoms_per_graph.tolist())
                    )

        # Last conv layer
        atom_feas = self.atom_conv_layers[-1](
            atom_feas=atom_feas,
            bond_feas=bond_feas,
            bond_weights=bond_weights_ag,
            atom_graph=g.batched_atom_graph,
            directed2undirected=g.directed2undirected,
        )
        if self.readout_norm is not None:
            atom_feas = self.readout_norm(atom_feas)

        return atom_feas


    def predict_structure_embedding(
        self,
        structure: Structure | Sequence[Structure],
        task: PredTask = "efsm",
        return_atom_feas: bool = False,
        return_crystal_feas: bool = False,
        batch_size: int = 100,
    ) -> dict[str, Tensor]:
        """Predict from pymatgen.core.Structure.

        Args:
            structure (Structure, List(Structure)): structure or a list of structures
                to predict.
            task (str): can be 'e' 'ef', 'em', 'efs', 'efsm'
                Default = "efsm"
            return_atom_feas (bool): whether to return atom features.
                Default = False
            return_crystal_feas (bool): whether to return crystal features.
                only available if self.mlp_first is False
                Default = False
            batch_size (int): batch_size for predict structures.
                Default = 100

        Returns:
            prediction (dict[str, Tensor]): containing the keys:
                e: energy of structures [batch_size, 1] in eV/atom
                f: force on atoms [num_batch_atoms, 3] in eV/A
                s: stress of structure [3 * batch_size, 3] in GPa
                m: magnetic moments of sites [num_batch_atoms, 3] in Bohr magneton mu_B
        """
        assert (
            self.graph_converter is not None
        ), "self.graph_converter needs to be initialized first!"
        if type(structure) == Structure:
            graph = self.graph_converter(structure)
            return self.predict_graph(
                graph,
                task=task,
                return_atom_feas=return_atom_feas,
                return_crystal_feas=return_crystal_feas,
                batch_size=batch_size,
            )
        if type(structure) == list:
            return self.predict_structure_embedding_batch(
                structure,
                task=task,
                return_atom_feas=return_atom_feas,
                return_crystal_feas=return_crystal_feas,
            )
        raise Exception("input should either be a structure or list of structures!")
    @torch.no_grad()
    def predict_structure_embedding_batch(
        self,
        structures,
        task: PredTask = "efsm",
        return_atom_feas: bool = False,
        return_crystal_feas: bool = False,
    ):
        """
        Batched version of predict_structure_embedding.

        Input:
            List[pymatgen.core.Structure]

        Returns:
            List[Tensor[num_atoms_i, atom_fea_dim]]

        The returned features have exactly the same semantic position as the
        original MatterChat model_embedding.py:
            after the final atom_conv layer.
        """

        assert (
            self.graph_converter is not None
        ), "self.graph_converter needs to be initialized first!"

        if isinstance(structures, Structure):
            structures = [structures]

        elif isinstance(structures, (list, tuple)):
            structures = list(structures)

        else:
            raise TypeError(
                "predict_structure_embedding_batch expects "
                "Structure or List[Structure], "
                f"got {type(structures)}"
            )

        if len(structures) == 0:
            raise ValueError("Empty structure batch")

        for i, structure in enumerate(structures):
            if not isinstance(structure, Structure):
                raise TypeError(
                    f"structures[{i}] must be Structure, "
                    f"got {type(structure)}"
                )

        # 记录每个晶体的原子数，后面将 batched atom features 拆回来
        atom_counts = [
            len(structure)
            for structure in structures
        ]

        # Structure -> CrystalGraph
        graphs = [
            self.graph_converter(structure)
            for structure in structures
        ]

        model_device = next(self.parameters()).device
        self.eval()

        # 真正的 CHGNet batch
        graphs = [
            graph.to(model_device)
            for graph in graphs
        ]

        # model_embedding.py 的 forward() 返回：
        # Tensor[sum(num_atoms_i), atom_fea_dim]
        atom_feas = self.forward(
            graphs,
            task=task,
            return_atom_feas=return_atom_feas,
            return_crystal_feas=return_crystal_feas,
        )

        # 按每个晶体的原子数拆开
        embeds = torch.split(
            atom_feas,
            atom_counts,
            dim=0,
        )

        return list(embeds)
    def predict_graph(
        self,
        graph: CrystalGraph | Sequence[CrystalGraph],
        task: PredTask = "efsm",
        return_atom_feas: bool = False,
        return_crystal_feas: bool = False,
        batch_size: int = 100,
    ) -> dict[str, Tensor]:
        """Args:
            graph (CrystalGraph): Crystal_Graph or a list of CrystalGraphs to predict.
            task (str): can be 'e' 'ef', 'em', 'efs', 'efsm'
                Default = "efsm"
            return_atom_feas (bool): whether to return atom features.
                Default = False
            return_crystal_feas (bool): whether to return crystal features.
                only available if self.mlp_first is False
                Default = False
            batch_size (int): batch_size for predict structures.
                Default = 100.

        Returns:
            prediction (dict): containing the fields:
                e (Tensor) : energy of structures [batch_size, 1]
                f (Tensor) : force on atoms [num_batch_atoms, 3]
                s (Tensor) : stress of structure [3 * batch_size, 3]
                m (Tensor) : magnetic moments of sites [num_batch_atoms, 3]
        """
        model_device = next(self.parameters()).device
        self.eval()
        output = self.forward(
            [graph.to(model_device)],
            task=task,
            return_atom_feas=return_atom_feas,
            return_crystal_feas=return_crystal_feas,
        )

        return output

    def encode_graphs( self,
        graphs: CrystalGraph | Sequence[CrystalGraph],
        task: PredTask = "e",
        return_atom_feas: bool = True,
        return_crystal_feas: bool = False,
    ) -> dict[str, Tensor]:
        """Args:
            graph (CrystalGraph): Crystal_Graph or a list of CrystalGraphs to predict.
            task (str): can be 'e' 'ef', 'em', 'efs', 'efsm'
                Default = "efsm"
            return_atom_feas (bool): whether to return atom features.
                Default = False
            return_crystal_feas (bool): whether to return crystal features.
                only available if self.mlp_first is False
                Default = False
            batch_size (int): batch_size for predict structures.
                Default = 100.

        Returns:
            prediction (dict):  Atom features
        """
        model_device = next(self.parameters()).device
        self.eval()
        atom_counts = [
            g.atomic_number.shape[0]
            for g in graphs
        ]
        if isinstance(graphs,list):
            graphs = [graph.to(model_device) for graph in graphs]
        else:
            graphs = [graphs.to(model_device)]
        
        
        atom_feas = self.forward(
            graphs,
            task=task,
            return_atom_feas=return_atom_feas,
            return_crystal_feas=return_crystal_feas,
        )
         # 按每个晶体的原子数拆开
        embeds = torch.split(
            atom_feas,
            atom_counts,
            dim=0,
        )
        return embeds

    @staticmethod
    def split(x: Tensor, n: Tensor) -> Sequence[Tensor]:
        """Split a batched result Tensor into a list of Tensors."""
        print(x, n)
        start = 0
        result = []
        for i in n:
            result.append(x[start : start + i])
            start += i
        assert start == len(x), "Error: source tensor not correctly split!"
        return result

    def as_dict(self):
        """Return the CHGNet weights and args in a dictionary."""
        return {"state_dict": self.state_dict(), "model_args": self.model_args}

    @classmethod
    def from_dict(cls, dict, **kwargs):
        """Build a CHGNet from a saved dictionary."""
        chgnet = CHGNet(**dict["model_args"])
        chgnet.load_state_dict(dict["state_dict"], **kwargs)
        return chgnet

    @classmethod
    def from_file(cls, path, **kwargs):
        """Build a CHGNet from a saved file."""
        state = torch.load(path, map_location=torch.device("cpu"))
        return CHGNet.from_dict(state["model"], **kwargs)

    @classmethod
    def load(cls, model_path, model_name="MPtrj-efsm"):
        """Load pretrained CHGNet."""
        current_dir = os.path.dirname(os.path.abspath(__file__))
        if model_name == "MPtrj-efsm":
            return cls.from_file(
                model_path
            )
        raise Exception("model_name not supported")


@dataclass
class BatchedGraph:
    """Batched crystal graph for parallel computing.

    Attributes:
        atomic_numbers (Tensor): atomic numbers vector
            [num_batch_atoms]
        bond_bases_ag (Tensor): bond bases vector for atom_graph
            [num_batch_bonds, num_radial]
        bond_bases_bg (Tensor): bond bases vector for atom_graph
            [num_batch_bonds, num_radial]
        angle_bases (Tensor): angle bases vector
            [num_batch_angles, num_angular]
        batched_atom_graph (Tensor) : batched atom graph adjacency list
            [num_batch_bonds, 2]
        batched_bond_graph (Tensor) : bond graph adjacency list
            [num_batch_angles, 2]
        atom_owners (Tensor): graph indices for each atom, used aggregate batched
            graph back to single graph
            [num_batch_atoms]
        directed2undirected (Tensor): the utility tensor used to quickly
            map directed edges to undirected edges in graph
            [num_directed]
        atom_positions (list[Tensor]): cartesian coordinates of the atoms
            from structures
            [num_batch_atoms]
        strains (list[Tensor]): a list of strains that's initialized to be zeros
            [batch_size]
        volumes (Tensor): the volume of each structure in the batch
            [batch_size]
    """

    atomic_numbers: Tensor
    bond_bases_ag: Tensor
    bond_bases_bg: Tensor
    angle_bases: Tensor
    batched_atom_graph: Tensor
    batched_bond_graph: Tensor
    atom_owners: Tensor
    directed2undirected: Tensor
    atom_positions: Sequence[Tensor]
    strains: Sequence[Tensor]
    volumes: Sequence[Tensor]

    @classmethod
    def from_graphs(
        cls,
        graphs: Sequence[CrystalGraph],
        bond_basis_expansion: nn.Module,
        angle_basis_expansion: nn.Module,
        compute_stress: bool = False,
    ) -> BatchedGraph:
        """Featurize and assemble a list of graphs.

        Args:
            graphs (list[Tensor]): a list of CrystalGraphs
            bond_basis_expansion (nn.Module): bond basis expansion layer in CHGNet
            angle_basis_expansion (nn.Module): angle basis expansion layer in CHGNet
            compute_stress (bool): whether to compute stress

        Returns:
            assembled batch_graph that is ready for batched forward pass in CHGNet
        """
        atomic_numbers, atom_positions = [], []
        strains, volumes = [], []
        bond_bases_ag, bond_bases_bg, angle_bases = [], [], []
        batched_atom_graph, batched_bond_graph = [], []
        directed2undirected = []
        atom_owners = []
        atom_offset_idx = 0
        n_undirected = 0

        for graph_idx, graph in enumerate(graphs):
            # Atoms
            n_atom = graph.atomic_number.shape[0]
            atomic_numbers.append(graph.atomic_number)

            # Lattice
            if compute_stress:
                strain = graph.lattice.new_zeros([3, 3], requires_grad=True)
                lattice = graph.lattice @ (torch.eye(3).to(strain.device) + strain)
            else:
                strain = None
                lattice = graph.lattice
            # volumes.append(torch.det(lattice))
            # npu modify  
            lattice_fp32 = lattice.float()

            volume = (
                lattice_fp32[0, 0]
                * (
                    lattice_fp32[1, 1] * lattice_fp32[2, 2]
                    - lattice_fp32[1, 2] * lattice_fp32[2, 1]
                )
                - lattice_fp32[0, 1]
                * (
                    lattice_fp32[1, 0] * lattice_fp32[2, 2]
                    - lattice_fp32[1, 2] * lattice_fp32[2, 0]
                )
                + lattice_fp32[0, 2]
                * (
                    lattice_fp32[1, 0] * lattice_fp32[2, 1]
                    - lattice_fp32[1, 1] * lattice_fp32[2, 0]
                )
            )

            volumes.append(volume)
            strains.append(strain)

            # Bonds
            atom_cart_coords = graph.atom_frac_coord @ lattice
            bond_basis_ag, bond_basis_bg, bond_vectors = bond_basis_expansion(
                center=atom_cart_coords[graph.atom_graph[:, 0]],
                neighbor=atom_cart_coords[graph.atom_graph[:, 1]],
                undirected2directed=graph.undirected2directed,
                image=graph.neighbor_image,
                lattice=lattice,
            )
            atom_positions.append(atom_cart_coords)
            bond_bases_ag.append(bond_basis_ag)
            bond_bases_bg.append(bond_basis_bg)

            # Indexes
            batched_atom_graph.append(graph.atom_graph + atom_offset_idx)
            directed2undirected.append(graph.directed2undirected + n_undirected)

            # Angles
            if len(graph.bond_graph) != 0:
                bond_vecs_i = torch.index_select(
                    bond_vectors, 0, graph.bond_graph[:, 2]
                )
                bond_vecs_j = torch.index_select(
                    bond_vectors, 0, graph.bond_graph[:, 4]
                )
                angle_basis = angle_basis_expansion(bond_vecs_i, bond_vecs_j)
                angle_bases.append(angle_basis)

                bond_graph = graph.bond_graph.new_zeros([graph.bond_graph.shape[0], 3])
                bond_graph[:, 0] = graph.bond_graph[:, 0] + atom_offset_idx
                bond_graph[:, 1] = graph.bond_graph[:, 1] + n_undirected
                bond_graph[:, 2] = graph.bond_graph[:, 3] + n_undirected
                batched_bond_graph.append(bond_graph)

            atom_owners.append(torch.ones(n_atom, requires_grad=False) * graph_idx)
            atom_offset_idx += n_atom
            n_undirected += len(bond_basis_ag)

        # Make Torch Tensors
        atomic_numbers = torch.cat(atomic_numbers, dim=0)
        bond_bases_ag = torch.cat(bond_bases_ag, dim=0)
        bond_bases_bg = torch.cat(bond_bases_bg, dim=0)
        angle_bases = (
            torch.cat(angle_bases, dim=0) if len(angle_bases) != 0 else torch.tensor([])
        )
        batched_atom_graph = torch.cat(batched_atom_graph, dim=0)
        if batched_bond_graph != []:
            batched_bond_graph = torch.cat(batched_bond_graph, dim=0)
        else:  # when bond graph is empty or disabled
            batched_bond_graph = torch.tensor([])
        atom_owners = (
            torch.cat(atom_owners, dim=0).type(torch.int).to(atomic_numbers.device)
        )
        directed2undirected = torch.cat(directed2undirected, dim=0)
        volumes = torch.tensor(volumes, dtype=datatype, device=atomic_numbers.device)

        return cls(
            atomic_numbers=atomic_numbers,
            bond_bases_ag=bond_bases_ag,
            bond_bases_bg=bond_bases_bg,
            angle_bases=angle_bases,
            batched_atom_graph=batched_atom_graph,
            batched_bond_graph=batched_bond_graph,
            atom_owners=atom_owners,
            directed2undirected=directed2undirected,
            atom_positions=atom_positions,
            strains=strains,
            volumes=volumes,
        )


    @classmethod
    def from_graphs_batch(
        cls,
        graphs: Sequence[CrystalGraph],
        bond_basis_expansion: nn.Module,
        angle_basis_expansion: nn.Module,
        compute_stress: bool = False,
    ) -> "BatchedGraph":
        """
        Vectorized BatchedGraph construction.

        Main optimization:
            old:
                for graph:
                    BondEncoder(...)
                    AngleEncoder(...)

            new:
                concatenate all graphs
                    -> one batched BondEncoder-equivalent calculation
                    -> one batched AngleEncoder calculation

        The ordering of atoms / bonds / angles is kept identical to the
        original implementation.
        """
        if len(graphs) == 0:
            raise ValueError("graphs must not be empty")

        batch_size = len(graphs)

        device = graphs[0].atomic_number.device

        # ================================================================
        # 1. Collect graph sizes
        # ================================================================

        atom_counts = [
            int(g.atomic_number.shape[0])
            for g in graphs
        ]

        # directed bonds
        directed_counts = [
            int(g.atom_graph.shape[0])
            for g in graphs
        ]

        # undirected bonds
        undirected_counts = [
            int(g.undirected2directed.shape[0])
            for g in graphs
        ]

        angle_counts = [
            int(g.bond_graph.shape[0])
            for g in graphs
        ]

        atom_counts_t = torch.tensor(
            atom_counts,
            dtype=torch.long,
            device=device,
        )

        directed_counts_t = torch.tensor(
            directed_counts,
            dtype=torch.long,
            device=device,
        )

        undirected_counts_t = torch.tensor(
            undirected_counts,
            dtype=torch.long,
            device=device,
        )

        angle_counts_t = torch.tensor(
            angle_counts,
            dtype=torch.long,
            device=device,
        )

        # ================================================================
        # 2. Prefix offsets
        #
        # graph 0:
        # atoms [0, n0)
        #
        # graph 1:
        # atoms [n0, n0+n1)
        # ================================================================

        zero = torch.zeros(
            1,
            dtype=torch.long,
            device=device,
        )

        atom_offsets = torch.cat(
            [
                zero,
                torch.cumsum(
                    atom_counts_t[:-1],
                    dim=0,
                ),
            ]
        )

        directed_offsets = torch.cat(
            [
                zero,
                torch.cumsum(
                    directed_counts_t[:-1],
                    dim=0,
                ),
            ]
        )

        undirected_offsets = torch.cat(
            [
                zero,
                torch.cumsum(
                    undirected_counts_t[:-1],
                    dim=0,
                ),
            ]
        )

        graph_ids = torch.arange(
            batch_size,
            dtype=torch.long,
            device=device,
        )

        # ================================================================
        # 3. Atoms / lattice
        #
        # Keep per-graph atom_position tensors.
        #
        # This preserves compatibility with CHGNet force/stress paths.
        # The expensive bond/angle work below is fully vectorized.
        # ================================================================

        atomic_numbers_list = []
        atom_positions = []
        lattices = []
        strains = []
        volumes_list = []

        for graph in graphs:
            atomic_numbers_list.append(
                graph.atomic_number
            )

            if compute_stress:
                strain = graph.lattice.new_zeros(
                    (3, 3),
                    requires_grad=True,
                )

                eye = torch.eye(
                    3,
                    dtype=graph.lattice.dtype,
                    device=device,
                )

                lattice = (
                    graph.lattice
                    @ (eye + strain)
                )
            else:
                strain = None
                lattice = graph.lattice

            strains.append(strain)
            lattices.append(lattice)

            atom_cart_coords = (
                graph.atom_frac_coord
                @ lattice
            )

            atom_positions.append(
                atom_cart_coords
            )

            # Keep the NPU-friendly manual determinant
            lattice_fp32 = lattice.float()

            volume = (
                lattice_fp32[0, 0]
                * (
                    lattice_fp32[1, 1]
                    * lattice_fp32[2, 2]
                    - lattice_fp32[1, 2]
                    * lattice_fp32[2, 1]
                )
                - lattice_fp32[0, 1]
                * (
                    lattice_fp32[1, 0]
                    * lattice_fp32[2, 2]
                    - lattice_fp32[1, 2]
                    * lattice_fp32[2, 0]
                )
                + lattice_fp32[0, 2]
                * (
                    lattice_fp32[1, 0]
                    * lattice_fp32[2, 1]
                    - lattice_fp32[1, 1]
                    * lattice_fp32[2, 0]
                )
            )

            volumes_list.append(volume)

        atomic_numbers = torch.cat(
            atomic_numbers_list,
            dim=0,
        )

        all_atom_positions = torch.cat(
            atom_positions,
            dim=0,
        )

        lattice_batch = torch.stack(
            lattices,
            dim=0,
        )
        # [B, 3, 3]

        # ================================================================
        # 4. atom_owners
        #
        # old:
        # for graph_idx:
        #     ones(n_atom) * graph_idx
        #
        # new: one kernel
        # ================================================================

        atom_owners = torch.repeat_interleave(
            graph_ids,
            atom_counts_t,
        ).to(torch.int32)

        # ================================================================
        # 5. Merge atom graph
        # ================================================================

        atom_graph_local = torch.cat(
            [g.atom_graph for g in graphs],
            dim=0,
        )

        edge_owner = torch.repeat_interleave(
            graph_ids,
            directed_counts_t,
        )

        # Local atom ids -> global atom ids
        batched_atom_graph = (
            atom_graph_local
            + atom_offsets[
                edge_owner
            ].unsqueeze(1)
        )

        # ================================================================
        # 6. Periodic images
        # ================================================================

        neighbor_images = torch.cat(
            [
                g.neighbor_image
                for g in graphs
            ],
            dim=0,
        )

        edge_lattices = lattice_batch[
            edge_owner
        ]
        # [sum_directed, 3, 3]

        # old:
        #
        #     image @ lattice
        #
        # once for every graph
        #
        # new:
        #
        #     all directed edges in one batched matmul
        #
        image_shifts = torch.bmm(
            neighbor_images.unsqueeze(1),
            edge_lattices,
        ).squeeze(1)
        # [sum_directed, 3]

        # ================================================================
        # 7. Bond vectors
        # ================================================================

        center = all_atom_positions[
            batched_atom_graph[:, 0]
        ]

        neighbor = all_atom_positions[
            batched_atom_graph[:, 1]
        ]

        neighbor = neighbor + image_shifts

        bond_vectors = center - neighbor

        bond_lengths = torch.linalg.vector_norm(
            bond_vectors,
            dim=1,
        )

        bond_vectors = (
            bond_vectors
            / bond_lengths.unsqueeze(1)
        )

        # ================================================================
        # 8. undirected -> directed mapping
        #
        # Each graph currently stores LOCAL directed indices.
        # Convert them to the global batch indices.
        # ================================================================

        u2d_local = torch.cat(
            [
                g.undirected2directed
                for g in graphs
            ],
            dim=0,
        )

        undirected_owner = (
            torch.repeat_interleave(
                graph_ids,
                undirected_counts_t,
            )
        )

        undirected2directed = (
            u2d_local
            + directed_offsets[
                undirected_owner
            ]
        )

        # ================================================================
        # 9. Bond basis
        #
        # Original BondEncoder.forward():
        #
        # undirected_bond_lengths =
        #     bond_lengths[undirected2directed]
        #
        # rbf_ag(...)
        # rbf_bg(...)
        #
        # Do this ONCE for the whole batch.
        # ================================================================

        undirected_bond_lengths = (
            bond_lengths[
                undirected2directed
            ]
        )

        bond_bases_ag = (
            bond_basis_expansion
            .rbf_expansion_ag(
                undirected_bond_lengths
            )
        )

        bond_bases_bg = (
            bond_basis_expansion
            .rbf_expansion_bg(
                undirected_bond_lengths
            )
        )

        # ================================================================
        # 10. directed -> undirected mapping
        # ================================================================

        d2u_local = torch.cat(
            [
                g.directed2undirected
                for g in graphs
            ],
            dim=0,
        )

        directed2undirected = (
            d2u_local
            + undirected_offsets[
                edge_owner
            ]
        )

        # ================================================================
        # 11. Angles
        #
        # Original:
        #
        # for every graph:
        #     bond_vectors[bond_graph[:, 2]]
        #     bond_vectors[bond_graph[:, 4]]
        #     angle_basis_expansion(...)
        #
        # New:
        #
        # concatenate all angle graphs first
        # then ONE angle_basis_expansion()
        # ================================================================

        total_angles = sum(angle_counts)

        if total_angles > 0:

            bond_graph_local = torch.cat(
                [
                    g.bond_graph
                    for g in graphs
                    if g.bond_graph.shape[0] > 0
                ],
                dim=0,
            )

            angle_owner = (
                torch.repeat_interleave(
                    graph_ids,
                    angle_counts_t,
                )
            )

            atom_offset_angle = atom_offsets[
                angle_owner
            ]

            directed_offset_angle = (
                directed_offsets[
                    angle_owner
                ]
            )

            undirected_offset_angle = (
                undirected_offsets[
                    angle_owner
                ]
            )

            # ------------------------------------------------------------
            # Columns of local bond_graph:
            #
            # 0 : atom id
            # 1 : undirected bond i
            # 2 : directed bond i
            # 3 : undirected bond j
            # 4 : directed bond j
            # ------------------------------------------------------------

            directed_i = (
                bond_graph_local[:, 2]
                + directed_offset_angle
            )

            directed_j = (
                bond_graph_local[:, 4]
                + directed_offset_angle
            )

            bond_vecs_i = bond_vectors[
                directed_i
            ]

            bond_vecs_j = bond_vectors[
                directed_j
            ]

            # ONE AngleEncoder call for the whole batch
            angle_bases = (
                angle_basis_expansion(
                    bond_vecs_i,
                    bond_vecs_j,
                )
            )

            # CHGNet only keeps:
            #
            # [atom_idx,
            #  undirected_bond_i,
            #  undirected_bond_j]
            batched_bond_graph = torch.stack(
                [
                    bond_graph_local[:, 0]
                    + atom_offset_angle,

                    bond_graph_local[:, 1]
                    + undirected_offset_angle,

                    bond_graph_local[:, 3]
                    + undirected_offset_angle,
                ],
                dim=1,
            )

        else:
            angle_bases = torch.empty(
                (0,),
                dtype=all_atom_positions.dtype,
                device=device,
            )

            batched_bond_graph = torch.empty(
                (0, 3),
                dtype=torch.long,
                device=device,
            )

        # ================================================================
        # 12. Volumes
        # ================================================================

        volumes = torch.stack(
            volumes_list,
            dim=0,
        ).to(
            dtype=datatype,
        )

        return cls(
            atomic_numbers=atomic_numbers,
            bond_bases_ag=bond_bases_ag,
            bond_bases_bg=bond_bases_bg,
            angle_bases=angle_bases,
            batched_atom_graph=batched_atom_graph,
            batched_bond_graph=batched_bond_graph,
            atom_owners=atom_owners,
            directed2undirected=directed2undirected,
            atom_positions=atom_positions,
            strains=strains,
            volumes=volumes,
        )



class MACEGraphBuilder:
    """CPU-only Structure -> MACE AtomicData converter.

    The object contains only lightweight graph-construction metadata and is
    therefore safe to construct lazily inside every DataLoader worker.  The
    MACE neural-network checkpoint is *not* copied into workers.
    """
    def __init__(
        self,
        *,
        r_max: float,
        atomic_numbers: Sequence[int],
        heads: Sequence[str],
        head: str,
    ) -> None:
            ## MACE
        torch.serialization.add_safe_globals([slice])
        from e3nn import o3
        from pymatgen.io.ase import AseAtomsAdaptor

        from mace import data as mace_data
        from mace.calculators import mace_mp
        from mace.tools import AtomicNumberTable, torch_geometric
        self.r_max = float(r_max)
        self.atomic_numbers = [int(z) for z in atomic_numbers]
        self.heads = list(heads)
        self.head = str(head)
        self._z_table = None

    def _get_z_table(self) -> AtomicNumberTable:
        if self._z_table is None:
            self._z_table = AtomicNumberTable(self.atomic_numbers)
        return self._z_table

    def __call__(self, structure):
        atoms = AseAtomsAdaptor.get_atoms(structure)
        config = mace_data.config_from_atoms(
            atoms,
            head_name=self.head,
        )
        return mace_data.AtomicData.from_config(
            config,
            z_table=self._get_z_table(),
            cutoff=self.r_max,
            heads=self.heads,
        )

class MACEEquivariantEncoder(nn.Module):
    """Frozen publicly released MACE-MP-0 (large) feature extractor.

    ``output["node_feats"]`` is the concatenation of the atom features from
    all MACE interaction blocks.  We deliberately do not call
    ``extract_invariant``: the complete scalar + higher-order representation
    is passed to the MatterChat Q-Former.
    """

    def __init__(self, model_path: str | None = None) -> None:
        super().__init__()

        # Current MACE maps the alias "large" to the original public
        # MACE-MP-0 checkpoint MACE_MPtrj_2022.9.model.  A local path can be
        # supplied for offline/cluster execution.
        model_ref = model_path if model_path else "large"
        self.model = mace_mp(
            model=model_ref,
            device="cpu",
            default_dtype="float32",
            dispersion=False,
            return_raw_model=True,
        )

        # return_raw_model bypasses MACECalculator's dtype conversion.  The
        # MatterChat paper uses mixed precision; keep the frozen graph encoder
        # in float32 rather than the checkpoint's possible float64 storage.
        self.model = self.model.float()
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad = False

        r_max = self.model.r_max
        self.r_max = float(
            r_max.detach().cpu().item()
            if torch.is_tensor(r_max)
            else r_max
        )

        atomic_numbers = self.model.atomic_numbers
        if torch.is_tensor(atomic_numbers):
            atomic_numbers = atomic_numbers.detach().cpu().tolist()
        self.atomic_numbers = [int(z) for z in atomic_numbers]

        heads = getattr(self.model, "heads", ["Default"])
        self.heads = [str(x) for x in heads]
        self.head = "Default" if "Default" in self.heads else self.heads[0]

        # MACE.forward() appends the output of every product block and returns
        # torch.cat(node_feats_list, dim=-1) as node_feats.  Summing the actual
        # product output irreps gives the exact Q-Former encoder width without
        # hard-coding a particular MACE hidden size.
        self.feature_dim = int(
            sum(
                int(product.linear.irreps_out.dim)
                for product in self.model.products
            )
        )

        print(
            "[MACE] loaded MACE-MP-0 large: "
            f"r_max={self.r_max}, atoms={len(self.atomic_numbers)}, "
            f"heads={self.heads}, equivariant_atom_width={self.feature_dim}",
            flush=True,
        )

    def train(self, mode: bool = True):
        # The graph encoder is frozen in both MatterChat stages.
        super().train(False)
        self.model.eval()
        return self

    def graph_builder_kwargs(self) -> Dict[str, Any]:
        """Metadata required by worker-side MACEGraphBuilder."""
        return {
            "r_max": self.r_max,
            "atomic_numbers": list(self.atomic_numbers),
            "heads": list(self.heads),
            "head": self.head,
        }

    @staticmethod
    def _num_atoms(graph) -> int:
        return int(graph["node_attrs"].shape[0])

    @torch.no_grad()
    def encode_graphs(self, graphs: Sequence) -> list[torch.Tensor]:
        """Run one batched frozen MACE forward over worker-built AtomicData."""
        graphs = list(graphs)
        if not graphs:
            raise RuntimeError("Empty MACE AtomicData batch")

        atom_counts = [self._num_atoms(graph) for graph in graphs]

        batch = torch_geometric.Batch.from_data_list(graphs)
        device = next(self.model.parameters()).device
        dtype = next(self.model.parameters()).dtype
        batch = batch.to(device)

        # AtomicData is constructed in CPU workers using PyTorch's current
        # default dtype.  Force floating graph tensors to the frozen MACE
        # model's dtype before the accelerator forward.
        for key in batch.keys:
            value = batch[key]
            if (
                torch.is_tensor(value)
                and torch.is_floating_point(value)
                and value.dtype != dtype
            ):
                batch[key] = value.to(dtype=dtype)

        output = self.model(
            batch.to_dict(),
            training=False,
            compute_force=False,
            compute_virials=False,
            compute_stress=False,
            compute_displacement=False,
        )
        atom_features = output.get("node_feats")

        if atom_features is None or not torch.is_tensor(atom_features):
            raise RuntimeError(
                "MACE forward did not return Tensor output['node_feats']"
            )
        if atom_features.ndim != 2:
            raise RuntimeError(
                "Expected MACE atom embedding [sum_atoms, D], got "
                f"shape={tuple(atom_features.shape)}"
            )
        if int(atom_features.shape[-1]) != self.feature_dim:
            raise RuntimeError(
                "MACE node_feats width mismatch: "
                f"runtime={atom_features.shape[-1]}, expected={self.feature_dim}"
            )

        expected_atoms = sum(atom_counts)
        if int(atom_features.shape[0]) != expected_atoms:
            raise RuntimeError(
                "MACE output/input atom-count mismatch: "
                f"output={atom_features.shape[0]}, expected={expected_atoms}, "
                f"counts={atom_counts}"
            )

        return list(torch.split(atom_features, atom_counts, dim=0))

    @torch.no_grad()
    def predict_structure_embedding(self, structures):
        """Compatibility helper for existing MatterChat inference code.

        A single pymatgen Structure returns ``Tensor[N_atom, D]``.  A list or
        tuple returns a list of such tensors, matching the usage in the current
        evaluation script.
        """
        single = not isinstance(structures, (list, tuple))
        structure_list = [structures] if single else list(structures)

        builder = MACEGraphBuilder(**self.graph_builder_kwargs())
        graphs = [builder(structure) for structure in structure_list]
        embeddings = self.encode_graphs(graphs)
        return embeddings[0] if single else embeddings
