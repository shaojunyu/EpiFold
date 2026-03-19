import grelu
import grelu.lightning
import grelu.lightning.metrics
import pytorch_lightning as pl
import torch
import numpy
from .model.models import EpiFoldModel
from torch.utils.data import DataLoader
import logging
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger
from torchmetrics.functional.regression import pearson_corrcoef


class EpiFoldLightning(pl.LightningModule):
    def __init__(
        self,
        data_params: dict = {},
        model_params: dict = {},
        train_params: dict = {
            "lr": 1e-3,
            "optimizer": "adamw",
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

    def _compute_loss(self, y_hat, y, prefix):
        # 1. MSE Loss
        mse_loss = self.loss(y_hat, y)

        pearson_weight = self.train_params.get("pearson_loss_weight", 0.0)
        if pearson_weight > 0:
            # Flatten representations
            y_flat = y.flatten(start_dim=2)
            y_hat_flat = y_hat.flatten(start_dim=2)

            # 2. Pearson Loss
            # compute differentiable pearson correlation directly
            # pearson defaults to averaging over the batch
            # We add 1e-8 for numerical stability in std calculation
            pearson = pearson_corrcoef(y_hat_flat.reshape(-1), y_flat.reshape(-1))

            # Loss = 1 - pearson to encourage high correlation
            pearson_loss = 1.0 - pearson
            total_loss = mse_loss + pearson_weight * pearson_loss

            self.log(
                f"{prefix}_pearson_loss",
                pearson_loss,
                on_step=(prefix == "train"),
                on_epoch=True,
                prog_bar=False,
                logger=True,
                sync_dist=True,
            )
        else:
            total_loss = mse_loss

        self.log(
            f"{prefix}_mse_loss",
            mse_loss,
            on_step=(prefix == "train"),
            on_epoch=True,
            prog_bar=False,
            logger=True,
            sync_dist=True,
        )
        self.log(
            f"{prefix}_2d_loss",
            total_loss,
            on_step=(prefix == "train"),
            on_epoch=True,
            prog_bar=False,
            logger=True,
            sync_dist=True,
        )
        return total_loss

    def training_step(self, batch, batch_idx):
        if len(batch) == 3:
            x, y, y_1d = batch
            y_hat, y_hat_1d = self.forward(x)
            loss_2d = self._compute_loss(y_hat, y, prefix="train")

            # 1D auxiliary loss
            import torch.nn.functional as F

            loss_1d = F.binary_cross_entropy(y_hat_1d, y_1d)
            self.log(
                "train_aux_1d_loss",
                loss_1d,
                on_step=True,
                on_epoch=True,
                logger=True,
                sync_dist=True,
            )
            loss = loss_2d + loss_1d
        else:
            x, y = batch
            y_hat = self.forward(x)
            loss = self._compute_loss(y_hat, y, prefix="train")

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
        if len(batch) == 3:
            x, y, y_1d = batch
            y_hat, y_hat_1d = self.forward(x)
            loss_2d = self._compute_loss(y_hat, y, prefix="val")

            # 1D auxiliary loss
            import torch.nn.functional as F

            loss_1d = F.binary_cross_entropy(y_hat_1d, y_1d)
            self.log(
                "val_aux_1d_loss", loss_1d, on_step=False, on_epoch=True, sync_dist=True
            )
            loss = loss_2d + loss_1d
        else:
            x, y = batch
            y_hat = self.forward(x)
            loss = self._compute_loss(y_hat, y, prefix="val")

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

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        out = self.forward(batch)
        if isinstance(out, tuple):
            return out[0]  # Only return the 2D predictions for evaluation/prediction
        return out

    def train_on_dataset(self, train_dataset, val_dataset):
        # Set float32 matmul precision to medium for faster training
        torch.set_float32_matmul_precision("medium")

        # Checkpointing
        if self.train_params["checkpoint"] is True:
            checkpoint_callback = ModelCheckpoint(
                monitor="val_loss",
                mode="min",
                save_last=True,
                save_top_k=5,
                filename="epoch={epoch}-step={step}-val_loss={val_loss:.4f}-val_pearson={val_pearson:.4f}",
                auto_insert_metric_name=False,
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
        csv_logger = CSVLogger(
            save_dir=self.train_params["output_dir"],
            # name="",
            version="",
        )
        tb_logger = TensorBoardLogger(
            save_dir=self.train_params["output_dir"],
            name="tensorboard_logs",
        )

        # Trainer

        trainer = pl.Trainer(
            devices=self.train_params["devices"],
            # precision="bf16",
            max_epochs=self.train_params["max_epochs"],
            gradient_clip_val=self.train_params.get("gradient_clip_val", None),
            logger=[csv_logger, tb_logger],
            callbacks=callbacks,
            accumulate_grad_batches=self.train_params["accumulate_grad_batches"]
            if "accumulate_grad_batches" in self.train_params
            else 1,
            enable_model_summary=False,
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

    def on_train_epoch_start(self):
        if self.train_params.get("verbose"):
            v_logger = logging.getLogger("dataset_verbose")
            v_logger.info(f"========== TRAIN EPOCH {self.current_epoch} ==========")

    def on_validation_epoch_start(self):
        if self.train_params.get("verbose"):
            v_logger = logging.getLogger("dataset_verbose")
            v_logger.info(f"========== VAL EPOCH {self.current_epoch} ==========")

    def on_test_epoch_start(self):
        if self.train_params.get("verbose"):
            v_logger = logging.getLogger("dataset_verbose")
            v_logger.info(f"========== TEST EPOCH {self.current_epoch} ==========")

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
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.train_params["learning_rate"],
            weight_decay=self.train_params.get("weight_decay", 0.01),
        )

        warmup_epochs = self.scheduler_params.get("warmup_epochs", 0)

        scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer=optimizer,
            T_max=self.scheduler_params["T_max"],
            eta_min=self.scheduler_params.get("eta_min", 1e-6),
        )

        if warmup_epochs > 0:
            scheduler_warmup = torch.optim.lr_scheduler.LinearLR(
                optimizer=optimizer,
                start_factor=1e-3,
                total_iters=warmup_epochs,
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer=optimizer,
                schedulers=[scheduler_warmup, scheduler_cosine],
                milestones=[warmup_epochs],
            )
        else:
            scheduler = scheduler_cosine

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
            },
        }
