import grelu
import grelu.lightning
import grelu.lightning.metrics
import pytorch_lightning as pl
import torch
import numpy
from .model.models import (
    EpiFoldModel,
    AkitaModel,
)  # Assuming EpiFoldModel is defined in models.py
from torch.utils.data import DataLoader
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import CSVLogger


class EpiFoldLightning(pl.LightningModule):
    def __init__(
        self,
        data_params: dict = {},
        model_params: dict = {},
        train_params: dict = {
            "lr": 1e-3,
            "optimizer": "adam",
            "batch_size": 2,
            "num_workers": 8,
            "devices": [0],
            "max_epochs": 20,
            "checkpoint": True,
            "train_sampler_size": None,
        },
        scheduler_params: dict = {
            "scheduler": "cosine",
            "T_max": 10,
            "eta_min": 1e-6,
        },
    ):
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
        self.data_params = data_params
        self.model_params = model_params
        self.train_params = train_params
        self.scheduler_params = scheduler_params

        self.save_hyperparameters()

        self.model = EpiFoldModel(**{k: v for k, v in model_params.items()})
        # self.model = AkitaModel(n_tasks=model_params["n_tasks"])
        self.loss = torch.nn.MSELoss()
        self.train_pearson = grelu.lightning.metrics.PearsonCorrCoef(
            num_outputs=model_params["n_tasks"]
        )
        self.val_pearson = grelu.lightning.metrics.PearsonCorrCoef(
            num_outputs=model_params["n_tasks"]
        )

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.forward(x)
        loss = self.loss(y_hat, y)
        self.log(
            "train_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
        )
        self.train_pearson.update(y.flatten(start_dim=2), y_hat.flatten(start_dim=2))
        self.log(
            "train_pearson",
            self.train_pearson,
            on_epoch=True,
            on_step=True,
            logger=True,
            prog_bar=True,
            sync_dist=True,
        )
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.forward(x)
        loss = self.loss(y_hat, y)
        self.log(
            "val_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
        )
        # calculate metrics
        self.val_pearson.update(y.flatten(start_dim=2), y_hat.flatten(start_dim=2))
        self.log(
            "val_pearson",
            self.val_pearson,
            on_epoch=True,
            on_step=False,
            sync_dist=True,
            prog_bar=True,
        )
        return loss

    def train_on_dataset(self, train_dataset, val_dataset):
        # Set float32 matmul precision to medium for faster training
        torch.set_float32_matmul_precision("medium")

        # Checkpointing
        if self.train_params["checkpoint"] is True:
            checkpoint_callback = ModelCheckpoint(
                monitor="val_loss", mode="min", save_last=True
            )
        elif isinstance(self.train_params["checkpoint"], dict):
            checkpoint_callback = ModelCheckpoint(**self.train_params["checkpoint"])
        else:
            raise Exception("Checkpoint type must be a bool or dict")
        callbacks = [checkpoint_callback]

        # Early stopping
        if "early_stopping" in self.train_params:
            if self.train_params["early_stopping"] is True:
                early_stopping = EarlyStopping(
                    monitor=self.train_params.get("monitor", "val_loss"),
                    min_delta=0.00,
                    patience=self.train_params.get("patience", 10),
                    verbose=False,
                    mode=self.train_params.get("mode", "min"),
                )
                callbacks.append(early_stopping)

        # logger
        logger = CSVLogger(
            save_dir=self.train_params["output_dir"],
            # name="",
            version="",
        )

        # Trainer

        trainer = pl.Trainer(
            devices=self.train_params["devices"],
            # precision="bf16",
            max_epochs=self.train_params["max_epochs"],
            gradient_clip_val=self.train_params.get("gradient_clip_val", None),
            logger=logger,
            callbacks=callbacks,
            accumulate_grad_batches=self.train_params["accumulate_grad_batches"]
            if "accumulate_grad_batches" in self.train_params
            else 1,
        )
        if self.train_params.get("train_sampler_size", None) is not None:
            sampler = torch.utils.data.RandomSampler(
                train_dataset,
                replacement=False,
                num_samples=self.train_params["train_sampler_size"],
            )
            train_loader = DataLoader(
                train_dataset,
                batch_size=self.train_params["batch_size"],
                pin_memory=True,
                num_workers=self.train_params["num_workers"],
                sampler=sampler,
                # prefetch_factor=1,
                persistent_workers=True,
            )
        else:
            train_loader = DataLoader(
                train_dataset,
                batch_size=self.train_params["batch_size"],
                shuffle=True,
                pin_memory=True,
                num_workers=self.train_params["num_workers"],
                # prefetch_factor=1,
                persistent_workers=True,
            )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.train_params["batch_size"],
            pin_memory=True,
            num_workers=self.train_params["num_workers"],
            # prefetch_factor=1,
            persistent_workers=True,
        )
        trainer.fit(
            model=self, train_dataloaders=train_loader, val_dataloaders=val_loader
        )
        return trainer

    def predict_on_dataset(
        self, dataset, batch_size=2, num_workers=8, devices="cpu"
    ) -> numpy.ndarray:
        torch.set_float32_matmul_precision("medium")
        # set dataset to prediction mode
        prediction_mode = dataset.prediction_mode
        if dataset.prediction_mode is False:
            dataset.prediction_mode = True
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )
        trainer = pl.Trainer(devices=devices)
        # predict
        predictions = (
            torch.concat(trainer.predict(self, dataloader)).detach().cpu().numpy()
        )
        # reset dataset to original mode
        dataset.prediction_mode = prediction_mode
        return predictions

    def on_train_batch_start(self, batch, batch_idx):
        # Log the learning rate at the start of each batch
        learning_rate = self.optimizers().param_groups[0]["lr"]
        # refer to the grelu.lightning.LightningModel for the logger
        self.log(
            "learning_rate",
            learning_rate,
            on_epoch=True,
            on_step=False,
            logger=True,
            sync_dist=True,
        )

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.parameters(), lr=self.train_params["learning_rate"], weight_decay=0
        )
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.train_params["learning_rate"],
            weight_decay=self.train_params.get("weight_decay", 0.01),
        )
        scheduler1 = torch.optim.lr_scheduler.ConstantLR(
            optimizer=optimizer,
            factor=1.0,
            total_iters=self.scheduler_params["warmup_epochs"],
        )
        scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer=optimizer,
            T_max=self.scheduler_params["T_max"],
            eta_min=self.scheduler_params["eta_min"],
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer=optimizer,
            schedulers=[scheduler1, scheduler2],
            milestones=[self.scheduler_params["warmup_epochs"]],
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",  # or 'epoch'
                "monitor": "val_loss",  # metric to monitor
                "strict": True,  # whether to enforce that the metric is available
                "name": "WarmupCosineAnnealing",  # name of the scheduler
                "frequency": 1,  # how often to call the scheduler
            },
        }

        # add scheduler if specified
        # if len(self.scheduler_params) > 0:
        #     if self.scheduler_params["scheduler"] == "cosine":
        #         scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        #             T_max=self.scheduler_params["T_max"],
        #             optimizer=optimizer,
        #             eta_min=self.scheduler_params["eta_min"],
        #         )
        #     elif self.scheduler_params["scheduler"] == "step":
        #         scheduler = torch.optim.lr_scheduler.StepLR(
        #             optimizer=optimizer,
        #             step_size=self.scheduler_params["step_size"],
        #             gamma=self.scheduler_params["gamma"],
        #         )
        #     else:
        #         raise NotImplementedError(
        #             f"Scheduler {self.scheduler_params['scheduler']} not implemented"
        #         )
        #     return {"optimizer": optimizer, "lr_scheduler": scheduler}
        # else:
        #     return optimizer
