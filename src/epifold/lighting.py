import grelu
import grelu.lightning
import grelu.lightning.metrics
import pytorch_lightning as pl
import torch
import numpy
from datetime import timedelta
from .model.models import EpiFoldModel
from torchmetrics.functional.regression import pearson_corrcoef
from torch.utils.data import DataLoader, Sampler
import logging
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger


class StratifiedDistributedSampler(Sampler[int]):
    """Sample a fresh, stratified, non-overlapping subset on every epoch.

    All DDP ranks deterministically construct the same global subset, then
    take disjoint strided slices. This keeps the requested sample count global
    rather than multiplying it by the number of GPUs.
    """

    def __init__(
        self,
        strata,
        num_samples: int,
        num_replicas: int = 1,
        rank: int | None = None,
        seed: int = 42,
    ):
        self.strata = numpy.asarray(strata)
        self.num_replicas = int(num_replicas)
        self.rank = rank
        self.seed = int(seed)
        self.epoch = 0

        if self.num_replicas < 1:
            raise ValueError("num_replicas must be at least 1")
        if not 0 < int(num_samples) <= len(self.strata):
            raise ValueError(
                "num_samples must be between 1 and the number of intervals; "
                f"got {num_samples} for {len(self.strata)} intervals"
            )
        # Equal per-rank lengths avoid DDP hangs. At most num_replicas - 1
        # requested samples are omitted when the count is not divisible.
        self.global_num_samples = (
            int(num_samples) // self.num_replicas
        ) * self.num_replicas
        if self.global_num_samples == 0:
            raise ValueError("num_samples must be at least num_replicas")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.global_num_samples // self.num_replicas

    def _rank(self) -> int:
        if self.rank is not None:
            return int(self.rank)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank()
        return 0

    def _global_indices(self) -> numpy.ndarray:
        rng = numpy.random.default_rng(self.seed + self.epoch)
        groups = [numpy.flatnonzero(self.strata == value) for value in numpy.unique(self.strata)]
        n_groups = len(groups)
        base, remainder = divmod(self.global_num_samples, n_groups)

        selected = []
        selected_mask = numpy.zeros(len(self.strata), dtype=bool)
        for i, group in enumerate(groups):
            quota = base + (i < remainder)
            take = min(quota, len(group))
            chosen = rng.choice(group, size=take, replace=False)
            selected.append(chosen)
            selected_mask[chosen] = True

        chosen = numpy.concatenate(selected)
        missing = self.global_num_samples - len(chosen)
        if missing:
            remaining = numpy.flatnonzero(~selected_mask)
            chosen = numpy.concatenate(
                [chosen, rng.choice(remaining, size=missing, replace=False)]
            )
        rng.shuffle(chosen)
        return chosen

    def __iter__(self):
        rank = self._rank()
        if not 0 <= rank < self.num_replicas:
            raise ValueError(f"rank {rank} is invalid for {self.num_replicas} replicas")
        indices = self._global_indices()[rank :: self.num_replicas]
        return iter(indices.tolist())


class DistributedEvalSampler(Sampler[int]):
    """Partition an evaluation dataset across ranks with equal lengths."""

    def __init__(self, dataset_size: int, num_replicas: int, rank: int | None = None):
        self.dataset_size = int(dataset_size)
        self.num_replicas = int(num_replicas)
        self.rank = rank
        self.num_samples = (self.dataset_size + self.num_replicas - 1) // self.num_replicas
        self.total_size = self.num_samples * self.num_replicas

    def __len__(self) -> int:
        return self.num_samples

    def _rank(self) -> int:
        if self.rank is not None:
            return int(self.rank)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank()
        return 0

    def __iter__(self):
        indices = list(range(self.dataset_size))
        padding = self.total_size - self.dataset_size
        if padding:
            indices.extend(indices[:padding])
        return iter(indices[self._rank() : self.total_size : self.num_replicas])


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

    def _patch_hotspot_mask(self, target):
        """Detect compact enriched 2D target patches for hotspot supervision.

        Detection is performed on raw counts reconstructed from the normalized
        target. A central 5x5 patch must have a mean raw count above the
        configured floor and be at least 1.5x stronger than each immediately
        adjacent 5x5 patch (up, down, left, and right). Non-maximum
        suppression keeps one representative per nearby hotspot.
        """
        import torch.nn.functional as F

        target = target.detach().float()
        if target.ndim != 4:
            raise ValueError(
                "patch hotspot mode requires targets shaped (batch, task, height, width); "
                f"got {tuple(target.shape)}"
            )
        patch_size = int(self.train_params.get("hotspot_patch_size", 5))
        if patch_size < 3 or patch_size % 2 == 0:
            raise ValueError("hotspot_patch_size must be an odd integer >= 3")
        min_target = self.train_params.get("hotspot_min_target")
        if min_target is None:
            raise ValueError(
                "--hotspot_min_target is required with --hotspot_mode patch"
            )

        batch, tasks, height, width = target.shape
        context_size = patch_size * 3
        if height < context_size or width < context_size:
            return torch.zeros_like(target, dtype=torch.bool), target.new_zeros(())
        flat = target.reshape(batch * tasks, 1, height, width)
        if self.train_params.get("target_normalization") == "log2":
            raw_flat = torch.exp2(flat).sub(1).clamp_min(0)
            min_raw_count = float(2 ** float(min_target) - 1)
        else:
            raw_flat = flat.clamp_min(0)
            min_raw_count = float(min_target)

        log_patches = F.unfold(flat, kernel_size=context_size).reshape(
            batch * tasks, context_size, context_size, -1
        )
        raw_patches = F.unfold(raw_flat, kernel_size=context_size).reshape(
            batch * tasks, context_size, context_size, -1
        )
        valid_h = height - context_size + 1
        valid_w = width - context_size + 1
        offset = patch_size
        stop = offset + patch_size
        center = log_patches[:, offset:stop, offset:stop, :]
        center_raw = raw_patches[:, offset:stop, offset:stop, :]
        center_raw_mean = center_raw.mean(dim=(1, 2))
        cardinal_raw_means = torch.stack(
            (
                raw_patches[:, :patch_size, offset:stop, :].mean(dim=(1, 2)),
                raw_patches[:, stop:, offset:stop, :].mean(dim=(1, 2)),
                raw_patches[:, offset:stop, :patch_size, :].mean(dim=(1, 2)),
                raw_patches[:, offset:stop, stop:, :].mean(dim=(1, 2)),
            ),
            dim=1,
        )
        max_cardinal_raw_mean = cardinal_raw_means.max(dim=1).values
        cardinal_enrichment = float(
            self.train_params.get("hotspot_cardinal_enrichment", 1.5)
        )
        min_center_mean = float(
            self.train_params.get("hotspot_min_center_mean", 10.0)
        )

        strong = center_raw >= min_raw_count
        strong_count = strong.sum(dim=(1, 2))
        strong_rows = strong.any(dim=2).sum(dim=1)
        strong_cols = strong.any(dim=1).sum(dim=1)
        center3_offset = (patch_size - 3) // 2
        center3 = center[
            :,
            center3_offset : center3_offset + 3,
            center3_offset : center3_offset + 3,
            :,
        ]
        center_peak = center3.amax(dim=(1, 2))

        min_pixels = int(self.train_params.get("hotspot_min_pixels", 3))
        min_span = int(self.train_params.get("hotspot_min_span", 2))
        candidate = (
            (center_peak >= float(min_target))
            & (strong_count >= min_pixels)
            & (strong_rows >= min_span)
            & (strong_cols >= min_span)
            & (center_raw_mean >= min_center_mean)
            & (center_raw_mean >= cardinal_enrichment * max_cardinal_raw_mean)
        )

        score = torch.where(
            candidate,
            center_raw_mean / max_cardinal_raw_mean.clamp_min(1e-6),
            torch.full_like(center_raw_mean, -torch.inf),
        ).reshape(batch * tasks, 1, valid_h, valid_w)
        local_max = F.max_pool2d(
            score,
            kernel_size=patch_size * 2 + 1,
            stride=1,
            padding=patch_size,
        )
        centers_valid = candidate.reshape_as(score) & (score == local_max)
        centers = F.pad(
            centers_valid,
            (
                context_size // 2,
                context_size // 2,
                context_size // 2,
                context_size // 2,
            ),
        )
        patch_mask = F.max_pool2d(
            centers.float(), kernel_size=patch_size, stride=1, padding=patch_size // 2
        ).bool()
        return patch_mask.reshape(batch, tasks, height, width), centers_valid.sum()

    def _compute_loss(self, y_hat, y, prefix):
        # 1. MSE Loss
        signal_loss_weights = self.train_params.get("signal_loss_weights")
        if signal_loss_weights is None:
            mse_loss = self.loss(y_hat, y)
        else:
            if len(signal_loss_weights) != 4:
                raise ValueError("signal_loss_weights must contain exactly four values")
            # Targets use log2(raw count + 1). Bins: <5, 5-9, 10-19, >=20.
            boundaries = y.new_tensor([2.5849625, 3.4594316, 4.3923174])
            weights = y.new_tensor(signal_loss_weights)
            bins = torch.bucketize(y.detach().float(), boundaries, right=True)
            pixel_weights = weights[bins]
            mse_loss = ((y_hat.float() - y.float()).square() * pixel_weights).mean()
            self.log(
                f"{prefix}_mean_signal_weight",
                pixel_weights.mean(),
                on_step=(prefix == "train"),
                on_epoch=True,
                prog_bar=False,
                logger=True,
                sync_dist=True,
            )
        total_loss = mse_loss

        pearson_weight = self.train_params.get("pearson_loss_weight", 0.0)
        if pearson_weight > 0:
            # Flatten representations
            y_flat = y.float().flatten(start_dim=2)
            y_hat_flat = y_hat.float().flatten(start_dim=2)

            # 2. Pearson Loss
            pearson = pearson_corrcoef(y_hat_flat.reshape(-1), y_flat.reshape(-1))

            # Loss = 1 - pearson to encourage high correlation
            pearson_loss = 1.0 - pearson
            pearson_loss = torch.nan_to_num(
                pearson_loss,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            # if not torch.isnan(pearson_loss):
            total_loss = total_loss + pearson_weight * pearson_loss
            self.log(
                f"{prefix}_pearson_loss",
                pearson_loss,
                on_step=(prefix == "train"),
                on_epoch=True,
                prog_bar=False,
                logger=True,
                sync_dist=True,
            )
        hotspot_weight = self.train_params.get("hotspot_loss_weight", 0.0)
        if hotspot_weight > 0:
            target_flat = y.detach().float().flatten(start_dim=2)
            pred_flat = y_hat.float().flatten(start_dim=2)
            hotspot_mode = self.train_params.get("hotspot_mode", "quantile")
            if hotspot_mode == "patch":
                hotspot_mask_2d, hotspot_centers = self._patch_hotspot_mask(y)
                hotspot_mask = hotspot_mask_2d.flatten(start_dim=2)
            elif hotspot_mode == "quantile":
                hotspot_quantile = self.train_params.get("hotspot_quantile", 0.95)
                if not 0.0 < hotspot_quantile < 1.0:
                    raise ValueError(
                        "hotspot_quantile must be between 0 and 1; "
                        f"got {hotspot_quantile}"
                    )
                threshold = torch.quantile(
                    target_flat,
                    hotspot_quantile,
                    dim=2,
                    keepdim=True,
                )
                hotspot_min_target = self.train_params.get("hotspot_min_target")
                if hotspot_min_target is not None:
                    threshold = torch.clamp(
                        threshold,
                        min=float(hotspot_min_target),
                    )
                hotspot_mask = target_flat >= threshold
                hotspot_centers = hotspot_mask.sum()
            else:
                raise ValueError(f"Unknown hotspot_mode: {hotspot_mode}")
            # A low-signal block may contain no pixels above the absolute
            # floor. Use an explicit masked reduction so its hotspot loss is
            # differentiable zero instead of NaN from a mean over an empty
            # tensor.
            hotspot_elementwise = torch.nn.functional.smooth_l1_loss(
                pred_flat,
                target_flat,
                reduction="none",
            )
            hotspot_mask_float = hotspot_mask.to(hotspot_elementwise.dtype)
            hotspot_count = hotspot_mask_float.sum()
            hotspot_loss = (
                hotspot_elementwise * hotspot_mask_float
            ).sum() / hotspot_count.clamp_min(1.0)
            total_loss = total_loss + hotspot_weight * hotspot_loss
            self.log(
                f"{prefix}_hotspot_loss",
                hotspot_loss,
                on_step=(prefix == "train"),
                on_epoch=True,
                prog_bar=False,
                logger=True,
                sync_dist=True,
            )
            self.log(
                f"{prefix}_hotspot_fraction",
                hotspot_mask_float.mean(),
                on_step=(prefix == "train"),
                on_epoch=True,
                prog_bar=False,
                logger=True,
                sync_dist=True,
            )
            self.log(
                f"{prefix}_hotspot_centers",
                hotspot_centers.float(),
                on_step=(prefix == "train"),
                on_epoch=True,
                prog_bar=False,
                logger=True,
                sync_dist=True,
            )

        self.log(
            f"{prefix}_mse_loss",
            mse_loss,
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

        # Compile only the forward callable so the module hierarchy and
        # checkpoint state-dict keys remain unchanged.
        if self.train_params.get("compile_model", False):
            logging.getLogger(__name__).info(
                "Compiling model forward with torch.compile"
            )
            self.forward = torch.compile(self.forward)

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

        # Optional fixed-interval subsampling. The sampler itself partitions
        # the selected indices across ranks, so Lightning must not replace it
        # with another distributed sampler.
        stratified_sampler = None
        distributed_val_sampler = None
        samples_per_epoch = self.train_params.get("inter_samples_per_epoch")
        if samples_per_epoch is not None:
            intervals = getattr(train_dataset, "intervals", None)
            if intervals is None or "layer" not in intervals.columns:
                raise ValueError(
                    "--inter_samples_per_epoch requires fixed intervals with "
                    "a layer column"
                )
            devices = self.train_params["devices"]
            num_replicas = len(devices) if isinstance(devices, (list, tuple)) else 1
            stratified_sampler = StratifiedDistributedSampler(
                intervals["layer"].to_numpy(),
                num_samples=samples_per_epoch,
                num_replicas=num_replicas,
                seed=self.train_params.get("seed", 42),
            )
            distributed_val_sampler = DistributedEvalSampler(
                len(val_dataset), num_replicas=num_replicas
            )
            logging.getLogger(__name__).info(
                "Stratified inter sampling: %d of %d intervals per epoch "
                "across %d ranks",
                stratified_sampler.global_num_samples,
                len(intervals),
                num_replicas,
            )

        # Trainer
        # All parameters in the selected model participate in its forward
        # pass, so avoid an unnecessary autograd-graph traversal each step.
        n_devices = self.train_params["devices"]
        if isinstance(n_devices, (list, tuple)) and len(n_devices) > 1:
            strategy = pl.strategies.DDPStrategy(
                find_unused_parameters=False,
                timeout=timedelta(seconds=3600),  # tolerate slow IO seeks on mcool
            )
        else:
            strategy = "auto"

        trainer = pl.Trainer(
            devices=1 if n_devices == "cpu" else n_devices,
            accelerator="cpu" if n_devices == "cpu" else "auto",
            precision=self.train_params.get("precision", "32-true"),
            max_epochs=self.train_params["max_epochs"],
            gradient_clip_val=self.train_params.get("gradient_clip_val", None),
            logger=[csv_logger, tb_logger],
            callbacks=callbacks,
            accumulate_grad_batches=self.train_params["accumulate_grad_batches"]
            if "accumulate_grad_batches" in self.train_params
            else 1,
            strategy=strategy,
            enable_model_summary=False,
            use_distributed_sampler=stratified_sampler is None,
        )
        if stratified_sampler is not None:
            train_loader = DataLoader(
                train_dataset,
                batch_size=self.train_params["batch_size"],
                pin_memory=True,
                num_workers=self.train_params["num_workers"],
                sampler=stratified_sampler,
                persistent_workers=self.train_params["num_workers"] > 0,
                drop_last=True,
            )
        elif self.train_params.get("train_sampler_size", None) is not None:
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
                persistent_workers=self.train_params["num_workers"] > 0,
                drop_last=True,
            )
        else:
            train_loader = DataLoader(
                train_dataset,
                batch_size=self.train_params["batch_size"],
                shuffle=True,
                pin_memory=True,
                num_workers=self.train_params["num_workers"],
                # prefetch_factor=1,
                persistent_workers=self.train_params["num_workers"] > 0,
                drop_last=True,
            )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.train_params["batch_size"],
            pin_memory=True,
            num_workers=self.train_params["num_workers"],
            sampler=distributed_val_sampler,
            # prefetch_factor=1,
            persistent_workers=self.train_params["num_workers"] > 0,
        )
        trainer.fit(
            model=self, train_dataloaders=train_loader, val_dataloaders=val_loader
        )
        return trainer

    def predict_on_dataset(
        self, dataset, batch_size=2, num_workers=8, devices="auto", accelerator="auto"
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
        trainer = pl.Trainer(devices=devices, accelerator=accelerator)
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


class EpiFoldInterLightning(EpiFoldLightning):
    """Lightning module for inter-chromosomal EpiFold training.

    Wraps :class:`EpiFoldModel` with ``inter_mode=True`` and expects
    ``(x1, x2, y, chr1_idx, chr2_idx)`` batches from
    :class:`InterChromDataset` (5-tuple) for chromosome-identity-aware
    training, or ``(x1, x2, y)`` (3-tuple) for backward compatibility
    when no chr-identity embeddings are configured.
    """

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
        # Force inter_mode in model_params
        model_params = dict(model_params)
        model_params["inter_mode"] = True
        super().__init__(
            data_params=data_params,
            model_params=model_params,
            train_params=train_params,
            scheduler_params=scheduler_params,
        )

    def forward(self, x1, x2, chr1_idx=None, chr2_idx=None):
        return self.model.forward_inter(x1, x2, chr1_idx, chr2_idx)

    def training_step(self, batch, batch_idx):
        if len(batch) == 5:
            x1, x2, y, chr1_idx, chr2_idx = batch
            y_hat = self.forward(x1, x2, chr1_idx, chr2_idx)
        else:
            x1, x2, y = batch
            y_hat = self.forward(x1, x2)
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
        if len(batch) == 5:
            x1, x2, y, chr1_idx, chr2_idx = batch
            y_hat = self.forward(x1, x2, chr1_idx, chr2_idx)
        else:
            x1, x2, y = batch
            y_hat = self.forward(x1, x2)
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

        self.val_pearson.update(y.flatten(start_dim=2), y_hat.flatten(start_dim=2))
        self.log(
            "val_pearson",
            self.val_pearson,
            on_epoch=True,
            on_step=False,
            prog_bar=True,
        )
        return loss

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        if isinstance(batch, (list, tuple)):
            if len(batch) == 4:
                x1, x2, chr1_idx, chr2_idx = batch
                return self.forward(x1, x2, chr1_idx, chr2_idx)
            if len(batch) == 2:
                x1, x2 = batch
                return self.forward(x1, x2)
        # Fallback: single tensor (shouldn't happen in inter mode)
        return self.forward(batch[0], batch[1])
