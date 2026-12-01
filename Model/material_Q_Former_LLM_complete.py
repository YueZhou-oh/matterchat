import logging
import torch
import torch.nn as nn
from torch.cuda.amp import autocast
from packaging import version
import transformers
from transformers import LlamaTokenizer
from Model.material_Q_former_LLM import Blip2Base
from Model.modeling_mistral import MistralForCausalLM
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

class Blip2MistralInstruct(Blip2Base):
    def __init__(
        self,
        num_query_token=32,
        llm_model="",
        prompt="test",
        max_txt_len=512,
        max_output_txt_len=1024,
        qformer_text_input=False,
        encoder_type="chgnet",
        encoder_path="./Model/chgnet_lib/pretrained/e30f77s348m32.pth.tar",
        llm_type="mistral",
    ):
        super().__init__()
        assert version.parse(transformers.__version__) >= version.parse("4.28"), "Transformers>=4.28 required."
        self.llm_type = llm_type.lower()

        if self.llm_type not in {
            "mistral",
            "qwen3",
        }:
            raise ValueError(
                f"Unsupported llm_type={llm_type}"
            )

        self.tokenizer = self.init_tokenizer(truncation_side="left")
        self.material_encoder = self.init_material_encoder(encoder_type=encoder_type,model_path=encoder_path)
        for param in self.material_encoder.parameters():
            param.requires_grad = False

        self.material_encoder.eval()
        self.material_width = int(self.material_encoder.feature_dim)
        self.Qformer, self.query_tokens = self.init_Qformer(
            num_query_token, self.material_width)

        self.qformer_text_input = qformer_text_input
        if not qformer_text_input:
            self.Qformer.bert.embeddings.word_embeddings = None
            self.Qformer.bert.embeddings.position_embeddings = None
            for layer in self.Qformer.bert.encoder.layer:
                layer.output = None
                layer.intermediate = None
        else:
            self.Qformer.resize_token_embeddings(len(self.tokenizer))
        self.Qformer.cls = None
        if self.llm_type == "mistral":
            self.llm_tokenizer = LlamaTokenizer.from_pretrained(llm_model, use_fast=False, truncation_side="left")
            self.llm_tokenizer.add_special_tokens({
                'pad_token': '[PAD]',
                'bos_token': '<s>',
                'eos_token': '</s>',
                'unk_token': '<unk>'
            })

            self.llm_model = MistralForCausalLM.from_pretrained(llm_model, torch_dtype=torch.float16)
            self.llm_model.resize_token_embeddings(len(self.llm_tokenizer))
            self.output_has_bos = True

        elif self.llm_type == "qwen3":
            # --------------------------------------------------------
            # Qwen3-8B-Base
            # Do NOT add Mistral/LLaMA special tokens.
            # Do NOT resize vocab.
            # --------------------------------------------------------
            self.llm_tokenizer = (
                AutoTokenizer.from_pretrained(
                    llm_model,
                    use_fast=True,
                    truncation_side="left",
                )
            )

            self.llm_model = (
                AutoModelForCausalLM.from_pretrained(
                    llm_model,
                    torch_dtype=torch.bfloat16,
                    low_cpu_mem_usage=True,
                    attn_implementation="eager",
                )
            )

            if self.llm_tokenizer.pad_token_id is None:
                self.llm_tokenizer.pad_token = (
                    self.llm_tokenizer.eos_token
                )

            # Qwen3-Base raw tokenization does not use the
            # old LLaMA BOS convention.
            self.output_has_bos = False


        if self.llm_tokenizer.pad_token_id is None:
            self.llm_tokenizer.pad_token = self.llm_tokenizer.eos_token

        self.llm_model.config.pad_token_id = (
            self.llm_tokenizer.pad_token_id
        )

        self.llm_model.generation_config.pad_token_id = (
            self.llm_tokenizer.pad_token_id
        )

        self.llm_model.generation_config.eos_token_id = (
            self.llm_tokenizer.eos_token_id
        )

        for param in self.llm_model.parameters():
            param.requires_grad = False

        self.llm_proj = nn.Linear(self.Qformer.config.hidden_size, self.llm_model.config.hidden_size)

        self.max_txt_len = max_txt_len
        self.max_output_txt_len = max_output_txt_len
        self.prompt = prompt

        prompt_tokens = self.llm_tokenizer(self.prompt, return_tensors="pt")
        self.prompt_length = prompt_tokens.attention_mask.sum(1)

    def concat_text_input_output(self, input_ids, input_atts, output_ids, output_atts):
        input_part_targets_len = []
        input_ids_list, attention_mask_list = [], []
        output_start = (
            1
            if self.output_has_bos
            else 0
        )
        for i in range(input_ids.size(0)):
            this_input_len = input_atts[i].sum()
            input_part_targets_len.append(this_input_len)
            

            
            input_ids_list.append(torch.cat([
                input_ids[i][:this_input_len],
                output_ids[i][output_start:],
                input_ids[i][this_input_len:]
            ]))

            attention_mask_list.append(torch.cat([
                input_atts[i][:this_input_len],
                output_atts[i][output_start:],
                input_atts[i][this_input_len:]
            ]))

        return {
            "input_ids": torch.stack(input_ids_list),
            "attention_mask": torch.stack(attention_mask_list)
        }, input_part_targets_len

    def forward(self, samples, embedding_list, embedding_mask, device):
        material_embeds = torch.stack(embedding_list).to(device)
        material_atts = torch.stack(embedding_mask).to(device)
        query_tokens = self.query_tokens.expand(material_embeds.shape[0], -1, -1)

        if self.qformer_text_input:
            text_input = self.tokenizer(
                samples["text_input"],
                padding="longest",
                truncation=True,
                max_length=self.max_txt_len,
                return_tensors="pt",
            ).to(device)

            query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(device)
            Qformer_atts = torch.cat([query_atts, text_input.attention_mask], dim=1)

            query_output = self.Qformer.bert(
                text_input.input_ids,
                attention_mask=Qformer_atts,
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

        inputs_llm = self.llm_proj(query_output.last_hidden_state[:, :query_tokens.size(1), :])
        atts_llm = torch.ones(inputs_llm.size()[:-1], dtype=torch.long).to(device)

        self.llm_tokenizer.padding_side = "right"
        self.llm_tokenizer.truncation_side = "left"

        if "text_input" in samples:
            text_input_tokens = self.llm_tokenizer(
                samples["text_input"],
                return_tensors="pt",
                padding="longest",
                truncation=True,
                max_length=self.max_txt_len,
            ).to(device)
        else:
            bos_token = self.llm_tokenizer.bos_token
            input_text = [bos_token] * material_embeds.size(0)
            text_input_tokens = self.llm_tokenizer(
                input_text,
                return_tensors="pt",
                padding="longest",
                truncation=True,
                max_length=self.max_txt_len,
            ).to(device)

        self.llm_tokenizer.truncation_side = "right"
        output_text = [
            t + self.llm_tokenizer.eos_token
            for t in samples["text"]
        ]

        if self.llm_type == "mistral":
            # Keep previous MatterChat behavior exactly.
            text_output_tokens = (
                self.llm_tokenizer(
                    output_text,
                    return_tensors="pt",
                    padding="longest",
                    truncation=True,
                    max_length=
                        self.max_output_txt_len,
                    add_special_tokens=True,
                )
                .to(device)
            )

        else:
            # Qwen3 Base:
            # EOS was manually appended above;
            # do not inject another model-specific wrapper.
            text_output_tokens = (
                self.llm_tokenizer(
                    output_text,
                    return_tensors="pt",
                    padding="longest",
                    truncation=True,
                    max_length=
                        self.max_output_txt_len,
                    add_special_tokens=False,
                )
                .to(device)
            )

        llm_tokens, input_target_lengths = self.concat_text_input_output(
            text_input_tokens.input_ids,
            text_input_tokens.attention_mask,
            text_output_tokens.input_ids,
            text_output_tokens.attention_mask,
        )

        targets = llm_tokens["input_ids"].masked_fill(llm_tokens["input_ids"] == self.llm_tokenizer.pad_token_id, -100)
        for i, length in enumerate(input_target_lengths):
            targets[i][:length] = -100

        empty_targets = torch.ones(atts_llm.size(), dtype=torch.long).to(device).fill_(-100)
        targets = torch.cat([empty_targets, targets], dim=1)

        inputs_embeds = self.llm_model.get_input_embeddings()(llm_tokens["input_ids"])
        inputs_llm = inputs_llm.to(
            dtype=inputs_embeds.dtype
        )

        inputs_embeds = torch.cat([inputs_llm, inputs_embeds], dim=1)
        attention_mask = torch.cat([atts_llm, llm_tokens["attention_mask"]], dim=1)

        with autocast():
            outputs = self.llm_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
                labels=targets,
            )

        return {"loss": outputs.loss}

    @torch.no_grad()
    def generate(
        self,
        samples,
        use_nucleus_sampling=False,
        num_beams=5,
        max_length=256,
        min_length=1,
        top_p=0.9,
        repetition_penalty=1.5,
        length_penalty=1,
        num_captions=1,
        temperature=1,
    ):
        self.llm_tokenizer.padding_side = "left"
        prompt = samples.get("prompt", self.prompt)
        if isinstance(prompt, str):
            prompt = [prompt]

        material_embed = self.material_encoder.predict_structure_embedding(samples["material_sample"]).unsqueeze(0)
        material_att = torch.ones(material_embed.size()[:-1], dtype=torch.long).to(material_embed.device)

        query_tokens = self.query_tokens.expand(1, -1, -1)
        if self.qformer_text_input:
            text_input = self.tokenizer(prompt, padding="longest", truncation=True, max_length=self.max_txt_len, return_tensors="pt").to(material_embed.device)
            qformer_atts = torch.cat([
                torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(material_embed.device),
                text_input.attention_mask
            ], dim=1)
            query_output = self.Qformer.bert(
                text_input.input_ids,
                attention_mask=qformer_atts,
                query_embeds=query_tokens,
                encoder_hidden_states=material_embed,
                encoder_attention_mask=material_att,
                return_dict=True,
            )
        else:
            query_output = self.Qformer.bert(
                query_embeds=query_tokens,
                encoder_hidden_states=material_embed,
                encoder_attention_mask=material_att,
                return_dict=True,
            )

        inputs_llm = self.llm_proj(query_output.last_hidden_state[:, :query_tokens.size(1), :])
        atts_llm = torch.ones(inputs_llm.size()[:-1], dtype=torch.long).to(material_embed.device)

        prompt_tokens = self.llm_tokenizer(prompt, return_tensors="pt", padding="longest").to(material_embed.device)

        with autocast():
            input_embeds = self.llm_model.get_input_embeddings()(prompt_tokens.input_ids)
            inputs_llm = inputs_llm.to(
                dtype=input_embeds.dtype
            )
            input_embeds = torch.cat([inputs_llm, input_embeds], dim=1)
            attention_mask = torch.cat([atts_llm, prompt_tokens.attention_mask], dim=1)

            outputs = self.llm_model.generate(
                inputs_embeds=input_embeds,
                attention_mask=attention_mask,
                do_sample=use_nucleus_sampling,
                top_p=top_p,
                temperature=temperature,
                num_beams=num_beams,
                max_length=max_length,
                min_length=min_length,
                repetition_penalty=repetition_penalty,
                length_penalty=length_penalty,
                num_return_sequences=num_captions,
                pad_token_id=
                    self.llm_tokenizer.pad_token_id,
                eos_token_id=
                    self.llm_tokenizer.eos_token_id,
                        )

        if self.llm_type == "mistral":
            # Preserve original MatterChat behavior.
            outputs = outputs.clone()
            outputs[outputs == 0] = 2
            
        return [self.llm_tokenizer.decode(o, skip_special_tokens=True).strip() for o in outputs]
    
    def generate_followup(
        self,
        samples,
        use_nucleus_sampling=False,
        num_beams=5,
        max_length=256,
        min_length=1,
        top_p=0.9,
        repetition_penalty=1.5,
        length_penalty=1,
        num_captions=1,
        temperature=1,
    ):
        self.llm_tokenizer.padding_side = "left"
        prompt = samples.get("prompt", self.prompt)
        if isinstance(prompt, str):
            prompt = [prompt]

        material_embed = self.material_encoder.predict_structure_embedding(samples["material_sample"]).unsqueeze(0)
        material_att = torch.ones(material_embed.size()[:-1], dtype=torch.long).to(material_embed.device)

        query_tokens = self.query_tokens.expand(1, -1, -1)

        if self.qformer_text_input:
            text_input = self.tokenizer(
                prompt,
                padding="longest",
                truncation=True,
                max_length=self.max_txt_len,
                return_tensors="pt"
            ).to(material_embed.device)

            qformer_atts = torch.cat([
                torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(material_embed.device),
                text_input.attention_mask
            ], dim=1)

            _ = self.Qformer.bert(
                input_ids=text_input.input_ids,
                attention_mask=qformer_atts,
                query_embeds=query_tokens,
                encoder_hidden_states=material_embed,
                encoder_attention_mask=material_att,
                return_dict=True,
            )
        else:
            _ = self.Qformer.bert(
                query_embeds=query_tokens,
                encoder_hidden_states=material_embed,
                encoder_attention_mask=material_att,
                return_dict=True,
            )

        llm_input = self.llm_tokenizer(prompt, return_tensors="pt", padding="longest").to(material_embed.device)

        with self.maybe_autocast():
            outputs = self.llm_model.generate(
                input_ids=llm_input.input_ids,
                attention_mask=llm_input.attention_mask,
                do_sample=use_nucleus_sampling,
                top_p=top_p,
                temperature=temperature,
                num_beams=num_beams,
                max_length=max_length,
                min_length=min_length,
                repetition_penalty=repetition_penalty,
                length_penalty=length_penalty,
                num_return_sequences=num_captions,
            )

        outputs[outputs == 0] = 2  # sanitize output
        decoded_outputs = [self.llm_tokenizer.decode(o, skip_special_tokens=True).strip() for o in outputs]

        # Remove prompt prefix from each decoded output
        cleaned_outputs = []
        for out, p in zip(decoded_outputs, prompt * num_captions):
            if out.lower().startswith(p.lower()):
                out = out[len(p):].lstrip(":,.- \n")
            cleaned_outputs.append(out)

        return cleaned_outputs