"""Reconstructed MatterChat Stage-1 Q-Former pretraining model.

The paper specifies three objectives for graph/text alignment:
  1) graph-text contrastive alignment,
  2) graph-driven text generation,
  3) graph-text matching with hard negatives.

This implementation follows that specification while reusing the released
MatterChat CHGNet embedding code and Q-Former implementation.  Exact Stage-1
text wording / hard-negative implementation were not released, so this file is
a faithful reimplementation rather than the authors' original source.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from Model.material_Q_former_LLM import Blip2Base

import time
import torch.distributed as dist

def _dist_ready() -> bool:
    return dist.is_available() and dist.is_initialized()


def _rank() -> int:
    return dist.get_rank() if _dist_ready() else 0


def _world_size() -> int:
    return dist.get_world_size() if _dist_ready() else 1


@torch.no_grad()
def concat_all_gather(tensor: torch.Tensor) -> torch.Tensor:
    if not _dist_ready():
        return tensor
    gathered = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, tensor, async_op=False)
    return torch.cat(gathered, dim=0)


def _pad_atom_dim_across_ranks(embeds: torch.Tensor, atts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pad variable atom length to the maximum length across DDP ranks.

    Unlike images in BLIP-2, crystals in a batch have variable atom counts.
    Cross-rank all_gather requires identical tensor shapes, so synchronize the
    maximum atom dimension before computing Stage-1 distributed losses.
    """
    if not _dist_ready():
        return embeds, atts
    local = torch.tensor([embeds.size(1)], device=embeds.device, dtype=torch.long)
    dist.all_reduce(local, op=dist.ReduceOp.MAX)
    global_max = int(local.item())
    if embeds.size(1) == global_max:
        return embeds, atts
    pad_n = global_max - embeds.size(1)
    embeds = F.pad(embeds, (0, 0, 0, pad_n), value=0.0)
    atts = F.pad(atts, (0, pad_n), value=0)
    return embeds, atts


class MatterChatStage1(nn.Module):
    def __init__(
        self,
        num_query_token: int = 32,
        encoder_type: str = "chgnet",
        cross_attention_freq: int = 2,
        embed_dim: int = 256,
        max_txt_len: int = 64,
        temperature: float = 0.07,
        encoder_path: str="./Model/chgnet_lib/pretrained/e30f77s348m32.pth.tar"
    ) -> None:
        super().__init__()
        # Reuse the exact released initialization helpers.
        base = Blip2Base()
        self.tokenizer = base.init_tokenizer(truncation_side="right")
        self.material_encoder = base.init_material_encoder(encoder_type, model_path=encoder_path)
        self.material_width = int(self.material_encoder.feature_dim)
        self.Qformer, self.query_tokens = base.init_Qformer(
            num_query_token,
            self.material_width,
            cross_attention_freq=cross_attention_freq,
        )
        self.Qformer.resize_token_embeddings(len(self.tokenizer))

        # BLIP-2-style initialization: initialize query-specific FFNs from their
        # standard BERT counterparts when shapes match.  The released Stage-2
        # log shows these query modules otherwise start randomly from BERT load.
        state = self.Qformer.state_dict()
        for name, param in self.Qformer.named_parameters():
            if "_query" in name:
                src = name.replace("_query", "")
                if src in state and state[src].shape == param.shape:
                    param.data.copy_(state[src].data)

        for p in self.material_encoder.parameters():
            p.requires_grad = False
        self.material_encoder.eval()

        self.graph_proj = nn.Linear(self.Qformer.config.hidden_size, embed_dim)
        self.text_proj = nn.Linear(self.Qformer.config.hidden_size, embed_dim)
        self.itm_head = nn.Linear(self.Qformer.config.hidden_size, 2)
        self.temp = nn.Parameter(torch.tensor(float(temperature)))
        self.max_txt_len = int(max_txt_len)
        self.num_query_token = int(num_query_token)

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep the pretrained graph encoder frozen/eval even when the parent
        # Lightning module toggles training mode recursively.
        self.material_encoder.eval()
        return self

    @property
    def device(self) -> torch.device:
        return self.query_tokens.device

    # @torch.no_grad()
    # def encode_structures(self, structures):

    #     atom_features = (
    #         self.material_encoder
    #         .predict_structure_embedding(
    #             list(structures)
    #         )
    #     )

    #     batch_size = len(atom_features)

    #     max_atoms = max(
    #         feat.shape[0]
    #         for feat in atom_features
    #     )

    #     hidden_dim = atom_features[0].shape[-1]

    #     device = atom_features[0].device
    #     dtype = atom_features[0].dtype

    #     material_embeds = torch.zeros(
    #         batch_size,
    #         max_atoms,
    #         hidden_dim,
    #         dtype=dtype,
    #         device=device,
    #     )

    #     material_atts = torch.zeros(
    #         batch_size,
    #         max_atoms,
    #         dtype=torch.long,
    #         device=device,
    #     )

    #     for i, feat in enumerate(atom_features):
    #         n_atoms = feat.shape[0]

    #         material_embeds[i, :n_atoms] = feat
    #         material_atts[i, :n_atoms] = 1

    #     return material_embeds, material_atts   
    @torch.no_grad()
    def encode_graphs(self, graphs):

        # device = next(
        #     self.material_encoder.parameters()
        # ).device

        # graphs = [
        #     graph.to(device)
        #     for graph in graphs
        # ]

        # # 一次 batch CHGNet forward
        # prediction = self.material_encoder(
        #     graphs,
        #     task="e",
        #     return_atom_feas=True,
        #     return_crystal_feas=False,
        # )
        # feats = prediction["atom_fea"]
        # if len(feats) != len(graphs):
        #     raise RuntimeError(
        #         f"CHGNet returned {len(feats)} atom feature tensors "
        #         f"for {len(graphs)} graphs."
        #     )
        feats = self.material_encoder.encode_graphs(graphs)
        return self._pad_atom_embeddings(feats, pad_across_ranks=True)
    @staticmethod
    def _validate_atom_features(feats):
        if not feats:
            raise RuntimeError("MACE returned no atom feature tensors")
        for i, feat in enumerate(feats):
            if feat.ndim != 2:
                raise RuntimeError(
                    "Expected MACE atom embedding [N_atom, D], "
                    f"but graph {i} got shape={tuple(feat.shape)}"
                )

    def _pad_atom_embeddings(self, feats, pad_across_ranks: bool):
        self._validate_atom_features(feats)

        max_atoms = max(feat.size(0) for feat in feats)
        width = feats[0].size(-1)
        dtype = feats[0].dtype
        device = feats[0].device

        material_embeds = torch.zeros(
            (len(feats), max_atoms, width),
            dtype=dtype,
            device=device,
        )
        material_atts = torch.zeros(
            (len(feats), max_atoms),
            dtype=torch.long,
            device=device,
        )

        for i, feat in enumerate(feats):
            n_atoms = feat.size(0)
            material_embeds[i, :n_atoms, :] = feat
            material_atts[i, :n_atoms] = 1

        # Stage-1 GTC/GTM performs cross-rank all_gather on material_embeds,
        # therefore all ranks must agree on the atom dimension.
        if pad_across_ranks:
            material_embeds, material_atts = _pad_atom_dim_across_ranks(
                material_embeds, material_atts
            )

        return material_embeds, material_atts

    def forward(self, samples: Dict[str, Sequence]) -> Dict[str, torch.Tensor]:
        texts = samples["text_input"]
        material_embeds, material_atts = self.encode_graphs(samples["graph"])
        device = material_embeds.device
        bs = material_embeds.size(0)
        if bs < 1:
            raise ValueError("Batch size must be >= 1")

        query_tokens = self.query_tokens.expand(bs, -1, -1)
        query_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=material_embeds,
            encoder_attention_mask=material_atts,
            use_cache=True,
            return_dict=True,
        )
        graph_feats = F.normalize(self.graph_proj(query_output.last_hidden_state), dim=-1)

        text_tokens = self.tokenizer(
            list(texts),
            padding="max_length",
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(device)
        text_output = self.Qformer.bert(
            text_tokens.input_ids,
            attention_mask=text_tokens.attention_mask,
            return_dict=True,
        )
        text_feat = F.normalize(self.text_proj(text_output.last_hidden_state[:, 0, :]), dim=-1)

        # -------- Graph-text contrastive --------
        graph_feats_all = concat_all_gather(graph_feats)
        text_feat_all = concat_all_gather(text_feat)

        sim_q2t = torch.matmul(
            graph_feats.unsqueeze(1), text_feat_all.unsqueeze(-1)
        ).squeeze(-1)  # [B, B_world, Q]
        sim_g2t = sim_q2t.max(dim=-1).values / self.temp.clamp_min(1e-3)

        sim_t2q = torch.matmul(
            text_feat.unsqueeze(1).unsqueeze(1), graph_feats_all.permute(0, 2, 1)
        ).squeeze(-2)  # [B, B_world, Q]
        sim_t2g = sim_t2q.max(dim=-1).values / self.temp.clamp_min(1e-3)

        rank = _rank()
        targets = torch.arange(rank * bs, rank * bs + bs, device=device, dtype=torch.long)
        loss_gtc = 0.5 * (
            F.cross_entropy(sim_g2t, targets, label_smoothing=0.1)
            + F.cross_entropy(sim_t2g, targets, label_smoothing=0.1)
        )

        # -------- Graph-text matching with hard negatives --------
        text_ids_world = concat_all_gather(text_tokens.input_ids)
        text_atts_world = concat_all_gather(text_tokens.attention_mask)
        material_embeds_world = concat_all_gather(material_embeds)
        material_atts_world = concat_all_gather(material_atts)

        total_world = material_embeds_world.size(0)
        if total_world <= 1:
            # A hard negative is undefined for a world batch of 1.  Keep the
            # loss differentiable while making this condition obvious to users.
            logging.warning("Stage-1 GTM skipped because world batch size == 1")
            loss_gtm = loss_gtc.new_zeros(())
        else:
            with torch.no_grad():
                sim_t2g_neg = sim_t2g.detach().clone()
                sim_g2t_neg = sim_g2t.detach().clone()
                local_start = rank * bs
                local_end = local_start + bs
                sim_t2g_neg[:, local_start:local_end].fill_diagonal_(-10000)
                sim_g2t_neg[:, local_start:local_end].fill_diagonal_(-10000)
                weights_t2g = F.softmax(sim_t2g_neg, dim=1)
                weights_g2t = F.softmax(sim_g2t_neg, dim=1)

            # neg_materials, neg_material_atts = [], []
            # neg_text_ids, neg_text_atts = [], []
            # for b in range(bs):
            #     neg_g = torch.multinomial(weights_t2g[b], 1).item()
            #     neg_t = torch.multinomial(weights_g2t[b], 1).item()
            #     neg_materials.append(material_embeds_world[neg_g])
            #     neg_material_atts.append(material_atts_world[neg_g])
            #     neg_text_ids.append(text_ids_world[neg_t])
            #     neg_text_atts.append(text_atts_world[neg_t])

            # material_embeds_neg = torch.stack(neg_materials, dim=0)
            # material_atts_neg = torch.stack(neg_material_atts, dim=0)
            # text_ids_neg = torch.stack(neg_text_ids, dim=0)
            # text_atts_neg = torch.stack(neg_text_atts, dim=0)
            # [B, world_B] -> [B]
            neg_g = torch.multinomial(
                weights_t2g,
                num_samples=1,
            ).squeeze(1)

            neg_t = torch.multinomial(
                weights_g2t,
                num_samples=1,
            ).squeeze(1)

            # 全部保持在 NPU 上
            material_embeds_neg = (
                material_embeds_world.index_select(
                    0,
                    neg_g,
                )
            )

            material_atts_neg = (
                material_atts_world.index_select(
                    0,
                    neg_g,
                )
            )

            text_ids_neg = (
                text_ids_world.index_select(
                    0,
                    neg_t,
                )
            )

            text_atts_neg = (
                text_atts_world.index_select(
                    0,
                    neg_t,
                )
            )
            text_ids_all = torch.cat(
                [text_tokens.input_ids, text_tokens.input_ids, text_ids_neg], dim=0
            )
            text_atts_all = torch.cat(
                [text_tokens.attention_mask, text_tokens.attention_mask, text_atts_neg], dim=0
            )
            material_embeds_all = torch.cat(
                [material_embeds, material_embeds_neg, material_embeds], dim=0
            )
            material_atts_all = torch.cat(
                [material_atts, material_atts_neg, material_atts], dim=0
            )
            query_tokens_itm = self.query_tokens.expand(text_ids_all.size(0), -1, -1)
            query_atts_itm = torch.ones(query_tokens_itm.size()[:-1], dtype=torch.long, device=device)
            attention_mask_all = torch.cat([query_atts_itm, text_atts_all], dim=1)

            output_gtm = self.Qformer.bert(
                text_ids_all,
                query_embeds=query_tokens_itm,
                attention_mask=attention_mask_all,
                encoder_hidden_states=material_embeds_all,
                encoder_attention_mask=material_atts_all,
                return_dict=True,
            )
            multimodal = output_gtm.last_hidden_state[:, : self.num_query_token, :]
            logits = self.itm_head(multimodal).mean(dim=1)
            labels = torch.cat(
                [torch.ones(bs, dtype=torch.long), torch.zeros(2 * bs, dtype=torch.long)], dim=0
            ).to(device)
            loss_gtm = F.cross_entropy(logits, labels)

        # -------- Graph-grounded text generation --------
        decoder_input_ids = text_tokens.input_ids.clone()
        decoder_input_ids[:, 0] = self.tokenizer.bos_token_id
        labels = decoder_input_ids.masked_fill(
            decoder_input_ids == self.tokenizer.pad_token_id, -100
        )
        query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long, device=device)
        lm_attention_mask = torch.cat([query_atts, text_tokens.attention_mask], dim=1)
        lm_output = self.Qformer(
            decoder_input_ids,
            attention_mask=lm_attention_mask,
            past_key_values=query_output.past_key_values,
            return_dict=True,
            labels=labels,
        )
        loss_gtg = lm_output.loss

        loss = loss_gtc + loss_gtm + loss_gtg

        return {
            "loss": loss,
            "loss_gtc": loss_gtc,
            "loss_gtm": loss_gtm,
            "loss_gtg": loss_gtg,
            "temperature": self.temp.detach(),
        }
