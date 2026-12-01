import os
import torch
import pickle
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint
from transformers.trainer_utils import set_seed
from tqdm import tqdm

from Model.material_Q_Former_LLM_complete import Blip2MistralInstruct
from util_com.com_util import create_directory, pad_tensors
from util_com.optimizer_custom import LinearWarmupCosineLRScheduler
from material_dataset.MT_dataset_stage_2 import MT_Dataset_stage_2, collate_dataset

# Set random seed
set_seed(23)

# === Dataset paths ===
material_data_dir = '/pscratch/sd/y/ytang4/ML_project/ML_Material/LMM_Material/Material_dataset/raw_data_output_post_process1/Material_data_postprocess1_out_correct_train.pkl'
question_data_dir = '/pscratch/sd/y/ytang4/ML_project/ML_Material/LMM_Material/Material_dataset/train_stage2_Q.json'
answer_data_dir = '/pscratch/sd/y/ytang4/ML_project/ML_Material/LMM_Material/Material_dataset/train_stage2_A.json'
task_mapping_dir = '/pscratch/sd/y/ytang4/ML_project/ML_Material/LMM_Material/Material_dataset/material_task_mapping_no_vasp.pkl'

# === DataLoader ===
trainset = MT_Dataset_stage_2(material_data_dir, question_data_dir, answer_data_dir, task_mapping_dir)
train_dataloader = DataLoader(trainset, batch_size=8, shuffle=True, collate_fn=collate_dataset, drop_last=True, num_workers=1)


# === Lightning Module ===
class MaterialLightningModule(pl.LightningModule):
    def __init__(self, model, lr, weight_decay, betas, max_epoch, min_lr, init_lr, warmup_steps):
        super().__init__()
        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay
        self.betas = betas
        self.max_epoch = max_epoch
        self.min_lr = min_lr
        self.init_lr = init_lr
        self.warmup_steps = warmup_steps

    def forward(self, batch, embedding_list, embedding_mask):
        return self.model(batch, embedding_list, embedding_mask, self.device)

    def training_step(self, batch, batch_idx):
        structure_data = batch['structure']
        embedding_list = []
        for sub_structure in structure_data:
            try:
                embedding = self.model.material_encoder.predict_structure_embedding(sub_structure)
                embedding_list.append(embedding)
            except ValueError as e:
                print(f"Skipping structure due to error: {e}")
                continue

        max_length_batch = max(len(seq) for seq in embedding_list)
        padded_embed_list = pad_tensors(embedding_list, max_length_batch, self.device)
        embedding_mask = [torch.tensor([1] * len(seq)) for seq in embedding_list]
        padded_embed_mask = pad_tensors(embedding_mask, max_length_batch, self.device)

        loss_dict = self.forward(batch, padded_embed_list, padded_embed_mask)
        total_loss = loss_dict['loss']
        self.log("train_loss", total_loss.item(), prog_bar=True, logger=True)
        return total_loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
            betas=self.betas,
        )
        scheduler = LinearWarmupCosineLRScheduler(
            optimizer=optimizer,
            max_epoch=self.max_epoch,
            min_lr=self.min_lr,
            init_lr=self.init_lr,
            warmup_steps=self.warmup_steps,
            warmup_start_lr=1e-6,
        )
        # return [optimizer], [scheduler]
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,

                # IMPORTANT
                "interval": "step",
                "frequency": 1,
                "name": "learning_rate",
            },
        }

    def lr_scheduler_step(self, scheduler, optimizer_idx, metric=None):
        scheduler.step(self.current_epoch, self.global_step)

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        batch_on_device = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                batch_on_device[key] = value.to(device)
            elif isinstance(value, list):
                batch_on_device[key] = value  # Structure or str, keep on CPU
            else:
                raise TypeError(f"Unsupported type {type(value)} in batch")
        return batch_on_device


# === Main training loop ===
def main():
    exp_name = 'blip2_material_stage2_v2_bs8'
    output_dir = os.path.join(os.getcwd(), exp_name)
    create_directory(output_dir)

    # === Model ===
    material_LMM_model = Blip2MistralInstruct(
        llm_model="/pscratch/sd/y/ytang4/ML_project/data_dir/LLM_model/mistral_7b_ins_03/Mistral-7B-Instruct-v0.3",
        num_query_token=32,
        max_txt_len=512,
        max_output_txt_len=1024,
        qformer_text_input=False
    )

    # === Resume from checkpoint ===
    checkpoint_path = '/pscratch/sd/y/ytang4/ML_project/ML_Material/LMM_Material/blip2_material_stage2_v2_8_node_des_gen/blip2_material_stage2_epoch=51_train_loss=0.09.ckpt'
    model_module = MaterialLightningModule.load_from_checkpoint(
        checkpoint_path,
        strict=False,
        map_location=lambda storage, loc: storage,
        model=material_LMM_model,
        lr=2e-4,
        weight_decay=0.05,
        betas=(0.9, 0.999),
        max_epoch=100,
        min_lr=1e-5,
        init_lr=1e-4,
        warmup_steps=5000
    )

    # === WandB Logger ===
    wandb_logger = WandbLogger(project=exp_name)

    # === Checkpoint Callbacks ===
    checkpoint_steps = ModelCheckpoint(
        dirpath=output_dir,
        filename='epoch{epoch:02d}_step{step:06d}_loss{train_loss:.2f}',
        every_n_train_steps=300,
        save_top_k=-1,
    )

    checkpoint_epochs = ModelCheckpoint(
        dirpath=output_dir,
        filename='epoch{epoch:02d}_loss{train_loss:.2f}',
        every_n_epochs=1,
        save_top_k=-1,
    )

    # === Trainer ===
    trainer = pl.Trainer(
        max_epochs=25,
        accelerator='gpu',
        devices=4,
        num_nodes=1,
        strategy='ddp',
        logger=wandb_logger,
        callbacks=[checkpoint_steps, checkpoint_epochs],
        accumulate_grad_batches=16
    )

    # === Training ===
    trainer.fit(model_module, train_dataloader)


if __name__ == "__main__":
    main()