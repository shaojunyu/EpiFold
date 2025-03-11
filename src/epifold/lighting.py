import pytorch_lightning as pl
import torch
from typing import Dict
from .model.models import EpiFoldModel

default_train_params = {
    "lr": 1e-4,
    "optimizer": "adam",
    "batch_size": 2,
    "num_workers": 8,
    "devices": "cpu",
    "logger": None,
    "save_dir": ".",
    "max_epochs": 20,
    "checkpoint": True,
}


class EpiFoldLightning(pl.LightningModule):
    def __init__(self, model_params: dict, train_params: dict):
        """
        Lightning module for training EpiFold model
        args:
            model_params: dict of model parameters for EpiFoldModel
            train_params: dict of training parameters
                - lr: learning rate
                - optimizer: optimizer
                - batch_size: batch size
                - num_workers: number of workers
                - devices: devices to use
                - logger: logger
                - save_dir: save directory
                - max_epochs: maximum number of epochs
                - checkpoint: save checkpoint
        """
        super().__init__()
        self.model_params = model_params
        self.train_params = train_params
        self.model = EpiFoldModel(**{k: v for k, v in model_params.items()})
        self.loss = torch.nn.MSELoss()

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.forward(x)
        loss = torch.nn.functional.mse_loss(y_hat, y)
        self.log(
            "train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True
        )
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.forward(x)
        loss = torch.nn.functional.mse_loss(y_hat, y)
        self.log(
            "val_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            # sync_dist=True,
        )
        return loss

    def train_on_dataset(self, train_dataset, val_dataset):
        pass

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-4)
