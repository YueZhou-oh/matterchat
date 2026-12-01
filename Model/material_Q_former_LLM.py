import contextlib
import logging
import torch
import torch.nn as nn
from transformers import BertTokenizer

from Model.base_model import BaseModel
from Model.material_Q_former_base import BertConfig, BertLMHeadModel
from Model.chgnet_lib.model.model_embedding import CHGNet


class Blip2Base(BaseModel):
    @classmethod
    def init_tokenizer(cls, truncation_side="right"):
        tokenizer = BertTokenizer.from_pretrained("bert-base-uncased", truncation_side=truncation_side)
        tokenizer.add_special_tokens({"bos_token": "[DEC]"})
        return tokenizer

    @classmethod
    def init_Qformer(cls, num_query_token, vision_width, cross_attention_freq=2):
        config = BertConfig.from_pretrained("bert-base-uncased")
        config.encoder_width = vision_width
        config.add_cross_attention = True
        config.cross_attention_freq = cross_attention_freq
        config.query_length = num_query_token

        Qformer = BertLMHeadModel.from_pretrained("bert-base-uncased", config=config)
        query_tokens = nn.Parameter(torch.zeros(1, num_query_token, config.hidden_size))
        query_tokens.data.normal_(mean=0.0, std=config.initializer_range)
        return Qformer, query_tokens

    def init_material_encoder(self,encoder_type,model_path):
        if encoder_type == "chgnet":
            return CHGNet.load(model_path=model_path)
        elif encoder_type == "mace":
            from Model.chgnet_lib.model.model_embedding import MACEEquivariantEncoder
            return MACEEquivariantEncoder(model_path)
        else:
            raise("Not implemented encoder!Allowed encoder type is chgnet or mace")
        

    def maybe_autocast(self, dtype=torch.float16):
        if self.device == torch.device("cpu"):
            return contextlib.nullcontext()
        return torch.cuda.amp.autocast(dtype=dtype)



class LayerNorm(nn.LayerNorm):
    """Subclass of torch LayerNorm to support mixed precision."""
    def forward(self, x: torch.Tensor):
        orig_dtype = x.dtype
        x = super().forward(x.float())
        return x.to(orig_dtype)
