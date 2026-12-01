"""Training-safe Stage-2 MatterChat model wrapper.

Adds two runtime statistics needed by the training/validation driver:
  - num_target_tokens: answer tokens that actually enter shifted causal-LM CE
  - num_llm_tokens: valid tokens processed by the LLM (material prefix + prompt + answer)

Architecture/state-dict layout stays compatible with Blip2MistralInstruct.
"""

from __future__ import annotations

import contextlib

import torch

from Model.material_Q_Former_LLM_complete import Blip2MistralInstruct


def _autocast_context(device: torch.device, dtype=torch.float16):
    if device.type == "cpu":
        return contextlib.nullcontext()

    try:
        return torch.autocast(device_type=device.type, dtype=dtype)
    except Exception:
        if device.type == "npu":
            try:
                from torch_npu.npu.amp import autocast
                return autocast(dtype=dtype)
            except Exception:
                return contextlib.nullcontext()
        return contextlib.nullcontext()


class Blip2MistralInstructTrain(Blip2MistralInstruct):
    def forward(self, samples, embedding_list, embedding_mask, device):
        material_embeds = torch.stack(embedding_list).to(device)
        material_atts = torch.stack(embedding_mask).to(device)

        query_tokens = self.query_tokens.expand(
            material_embeds.shape[0], -1, -1
        )

        if self.qformer_text_input:
            text_input = self.tokenizer(
                samples["text_input"],
                padding="longest",
                truncation=True,
                max_length=self.max_txt_len,
                return_tensors="pt",
            ).to(device)

            query_atts = torch.ones(
                query_tokens.size()[:-1],
                dtype=torch.long,
                device=device,
            )
            qformer_atts = torch.cat(
                [query_atts, text_input.attention_mask], dim=1
            )

            query_output = self.Qformer.bert(
                text_input.input_ids,
                attention_mask=qformer_atts,
                query_embeds=query_tokens,
                encoder_hidden_states=material_embeds,
                encoder_attention_mask=material_atts,
                return_dict=True,
            )
        else:
            query_output = self.Qformer.bert(
                query_embeds=query_tokens,
                encoder_hidden_states=material_embeds,
                encoder_attention_mask=material_atts,
                return_dict=True,
            )

        inputs_llm = self.llm_proj(
            query_output.last_hidden_state[
                :, : query_tokens.size(1), :
            ]
        )
        atts_llm = torch.ones(
            inputs_llm.size()[:-1],
            dtype=torch.long,
            device=device,
        )

        # ------------------------------------------------------------
        # Prompt tokens
        # ------------------------------------------------------------
        self.llm_tokenizer.padding_side = "right"
        self.llm_tokenizer.truncation_side = "left"

        text_input_tokens = self.llm_tokenizer(
            samples["text_input"],
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=self.max_txt_len,
        )

        # ------------------------------------------------------------
        # Answer tokens
        # ------------------------------------------------------------
        self.llm_tokenizer.truncation_side = "right"

        text_output_tokens = self.llm_tokenizer(
            [
                t + self.llm_tokenizer.eos_token
                for t in samples["text"]
            ],
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=self.max_output_txt_len,
        )

        llm_tokens, input_target_lengths = (
            self.concat_text_input_output(
                text_input_tokens.input_ids,
                text_input_tokens.attention_mask,
                text_output_tokens.input_ids,
                text_output_tokens.attention_mask,
            )
        )

        targets_cpu = llm_tokens["input_ids"].clone()

        targets_cpu.masked_fill_(
            targets_cpu
            == self.llm_tokenizer.pad_token_id,
            -100,
        )

        for i, length in enumerate(
            input_target_lengths
        ):
            # input_target_lengths comes from CPU tokenizer tensors.
            length = int(length)
            targets_cpu[i, :length] = -100


        batch_size = int(
            inputs_llm.shape[0]
        )

        num_query_tokens = int(
            inputs_llm.shape[1]
        )


        # ------------------------------------------------------------
        # Material query prefix:
        # labels are always -100
        # ------------------------------------------------------------
        prefix_targets_cpu = torch.full(
            (
                batch_size,
                num_query_tokens,
            ),
            -100,
            dtype=torch.long,
        )

        targets_cpu = torch.cat(
            [
                prefix_targets_cpu,
                targets_cpu,
            ],
            dim=1,
        )


        # ------------------------------------------------------------
        # Full attention mask on CPU
        # ------------------------------------------------------------
        prefix_atts_cpu = torch.ones(
            (
                batch_size,
                num_query_tokens,
            ),
            dtype=torch.long,
        )

        attention_mask_cpu = torch.cat(
            [
                prefix_atts_cpu,
                llm_tokens["attention_mask"],
            ],
            dim=1,
        )


        # ============================================================
        # Statistics are computed on CPU.
        #
        # int(CPU tensor) is cheap:
        # it does NOT synchronize the NPU.
        # ============================================================

        # Match HF causal-LM shifted labels exactly.
        num_target_tokens = int(
            (
                targets_cpu[:, 1:] != -100
            ).sum()
        )

        num_llm_tokens = int(
            attention_mask_cpu.sum()
        )


        # ============================================================
        # Only now move tensors to NPU.
        # ============================================================

        input_ids = llm_tokens[
            "input_ids"
        ].to(
            device,
            non_blocking=True,
        )

        targets = targets_cpu.to(
            device,
            non_blocking=True,
        )

        attention_mask = (
            attention_mask_cpu.to(
                device,
                non_blocking=True,
            )
        )
        inputs_embeds = (
            self.llm_model
            .get_input_embeddings()(
                input_ids
            )
        )

        inputs_llm = inputs_llm.to(
            dtype=inputs_embeds.dtype
        )

        inputs_embeds = torch.cat(
            [
                inputs_llm,
                inputs_embeds,
            ],
            dim=1,
        )

        with _autocast_context(
            torch.device(device),
            dtype=torch.float16,
        ):
            outputs = self.llm_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
                labels=targets,
                use_cache=False,
            )


        return {
            "loss": outputs.loss,
            "num_target_tokens": num_target_tokens,
            "num_llm_tokens": num_llm_tokens,
        }
