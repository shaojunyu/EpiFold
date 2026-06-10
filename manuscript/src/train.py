import os
import sys
import argparse
import yaml
import logging
import torch
import pytorch_lightning as pl
import pandas as pd
import numpy as np

# torch.backends.cuda.matmul.allow_tf32 = True
# torch.backends.cudnn.benchmark = True
# get the parent directory of the current file
script_dir = os.path.dirname(os.path.realpath(__file__))
# add parent directory to the sys.path
sys.path.append(os.path.join(script_dir, "../../src"))
import epifold.data.dataset
from epifold.utils import five_fold_config
import epifold.model.models
import epifold.lighting

# output_shape = "upper_tri"  # "upper_tri" or "matrix"


def init_args() -> argparse.Namespace:
    def list_of_files(value: str) -> list:
        """Convert a comma-separated string to a list of files."""
        return [x.strip().replace(" ", "") for x in value.split(",") if x.strip()]

    def list_of_transforms(value: str) -> list:
        """Convert a comma-separated string to a list of transforms."""
        return value.strip().replace(" ", "").split(",")

    def list_of_str(value: str) -> list:
        """Convert a comma-separated string to a list of strings."""
        return [x.strip() for x in value.split(",") if x.strip()]

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_params",
        type=str,
        help="path to the model params file. If provided, it will override the default model params",
        required=False,
    )
    parser.add_argument(
        "--intervals_file",
        type=str,
        help="path to the interval file",
        required=True,
    )
    parser.add_argument(
        "--cool_files",
        type=list_of_files,
        help="path to .mcool/.cool files",
        required=True,
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=5000,
        help="resolution of the mcool file if using a mcool file, otherwise resolution of the cool file",
    )
    parser.add_argument(
        "--balance",
        type=bool,
        default=False,
        help="whether to balance the Hi-C data",
    )
    parser.add_argument(
        "--diagonal_offset",
        type=int,
        default=0,
        help="number of first diagonals to ignore in the Hi-C data",
    )
    parser.add_argument(
        "--bw_files",
        type=list_of_files,
        help="path to chip-seq bigwig file, separate multiple files with commas",
    )
    parser.add_argument(
        "--bw_transforms",
        type=list_of_transforms,
        help="transform to apply to the bigwig signal",
    )
    parser.add_argument(
        "--genome",
        type=str,
        default="hg38",
        help="genome version",
    )
    parser.add_argument(
        "--window_size",
        type=int,
        default=2_000_000,  # 2 Mb
        help="genome window size",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        help="directory to save models",
        required=True,
    )
    # data parameters
    parser.add_argument(
        "--rc",
        action="store_true",
        help="Enable reverse complement augmentation for traning data augmentation.",
    )
    parser.add_argument(
        "--max_seq_shift",
        type=int,
        default=0,
        help="Maximum shift of the sequence for traning data augmentation.",
    )
    parser.add_argument(
        "--n_shifts_per_sample",
        type=int,
        default=1,
        help="Number of random shift versions to generate per sample.",
    )
    parser.add_argument(
        "--target_min_clip",
        type=float,
        default=None,
        help="Minimum value to clip target data to.",
    )
    parser.add_argument(
        "--target_max_clip",
        type=float,
        default=None,
        help="Maximum value to clip target data to.",
    )
    parser.add_argument(
        "--target_crop_size",
        type=int,
        default=0,
        help="Size of the target crop for output.",
    )
    parser.add_argument(
        "--target_normalization",
        type=str,
        default="log2",
        help="Normalization method for the target data. Options: 'log2' or 'ove' (observed over expected).",
        choices=["log2", "ove", "log_ove"],
    )
    # model training parameters
    parser.add_argument(
        "--use_fold",
        type=str,
        default="fold0",
        help="fold to use for training",
    )
    parser.add_argument(
        "--val_chroms",
        type=list_of_str,
        help="validation chromosomes",
    )
    parser.add_argument(
        "--test_chroms",
        type=list_of_str,
        help="test chromosomes",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="batch size",
    )
    parser.add_argument(
        "--devices",
        type=str,
        default="auto",
        help="list of devices (0,1) to use; auto means use all available devices",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=3e-4,
        help="learning rate",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.01,
        help="weight decay (L2 regularization)",
    )
    parser.add_argument(
        "--gradient_clip_val",
        type=float,
        default=None,
        help="gradient clipping value",
    )
    parser.add_argument(
        "--max_epochs",
        type=int,
        default=200,
        help="maximum number of epochs",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=15,
        help="early stopping patience",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="if set, will use a small subset of the data for debugging",
        default=False,
    )
    parser.add_argument(
        "--use_symmetric2d",
        action="store_true",
        help="whether to use symmetric2d layer in the model",
        default=False,
    )
    parser.add_argument(
        "--target_shape",
        type=str,
        default="matrix",
        help="shape of the target output, either upper_tri 1D vector or square matrix",
        choices=["upper_tri", "matrix"],
    )
    parser.add_argument(
        "--precision",
        type=str,
        default="32-true",
        help="Precision mode for training (e.g. '32-true', 'bf16-mixed', '16-mixed', etc.).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="random seed for dataset shuffling and augmentations",
    )
    parser.add_argument(
        "--starting_ckpt",
        type=str,
        default=None,
        help="path to a starting checkpoint to resume training from",
    )
    parser.add_argument(
        "--cnv_file",
        type=str,
        default=None,
        help="path to an ASCAT CNV .seg.txt file (adds 1 extra input channel for copy number)",
    )
    parser.add_argument(
        "--cnv_log_transform",
        action="store_true",
        default=True,
        help="apply log2(CN/2 + 1) transform to CNV values (default: True)",
    )
    return parser.parse_args()


def init_dataset(args: argparse.Namespace) -> tuple:
    val_chroms = five_fold_config(args.use_fold)["val_chroms"]
    test_chroms = five_fold_config(args.use_fold)["test_chroms"]

    if args.val_chroms is not None and args.test_chroms is not None:
        args.use_fold = None
        val_chroms = args.val_chroms
        test_chroms = args.test_chroms

    intervals = pd.read_csv(args.intervals_file)
    # Normalize chromosome names to have "chr" prefix
    intervals["chrom"] = (
        intervals["chrom"]
        .astype(str)
        .apply(lambda x: x if x.startswith("chr") else f"chr{x}")
    )
    # check all the intervals are in the same length
    if not all(intervals["end"] - intervals["start"] == args.window_size):
        raise ValueError(
            f"All intervals must have the same length of {args.window_size}, "
            f"but found different lengths in the intervals file."
        )

    # split the regions into train, val, test
    val = intervals[intervals["chrom"].isin(val_chroms)].reset_index(drop=True)
    test = intervals[intervals["chrom"].isin(test_chroms)].reset_index(drop=True)
    train = intervals[~intervals["chrom"].isin(val_chroms + test_chroms)].reset_index(
        drop=True
    )

    # for debugging
    if args.debug:
        print("Debug mode: using a small subset of the data")
        train = train.sample(frac=0.5, random_state=args.seed)
        val = val.sample(frac=0.5, random_state=args.seed)
        test = test.sample(frac=0.2, random_state=args.seed)

    train_ds = epifold.data.dataset.ChromatinInteractionDataset(
        intervals=train,
        cool_files=args.cool_files,
        resolution=args.resolution,
        balance=args.balance,
        diagonal_offset=args.diagonal_offset,
        genome=args.genome,
        bigwig_files=args.bw_files,
        bigwig_transforms=args.bw_transforms,
        target_crop_size=args.target_crop_size,
        rc_augment=args.rc,
        max_seq_shift=args.max_seq_shift,
        n_shifts_per_sample=args.n_shifts_per_sample,
        target_normalization=args.target_normalization,
        target_min_clip=args.target_min_clip,
        target_max_clip=args.target_max_clip,
        target_shape=args.target_shape,
        seed=args.seed,
        cnv_file=args.cnv_file,
        cnv_log_transform=args.cnv_log_transform,
    )

    test_ds = epifold.data.dataset.ChromatinInteractionDataset(
        intervals=test,
        cool_files=args.cool_files,
        resolution=args.resolution,
        balance=args.balance,
        diagonal_offset=args.diagonal_offset,
        genome=args.genome,
        bigwig_files=args.bw_files,
        bigwig_transforms=args.bw_transforms,
        target_crop_size=args.target_crop_size,
        target_normalization=args.target_normalization,
        target_min_clip=args.target_min_clip,
        target_max_clip=args.target_max_clip,
        target_shape=args.target_shape,
        cnv_file=args.cnv_file,
        cnv_log_transform=args.cnv_log_transform,
    )

    val_ds = epifold.data.dataset.ChromatinInteractionDataset(
        intervals=val,
        cool_files=args.cool_files,
        resolution=args.resolution,
        balance=args.balance,
        diagonal_offset=args.diagonal_offset,
        genome=args.genome,
        bigwig_files=args.bw_files,
        bigwig_transforms=args.bw_transforms,
        target_crop_size=args.target_crop_size,
        target_normalization=args.target_normalization,
        target_min_clip=args.target_min_clip,
        target_max_clip=args.target_max_clip,
        target_shape=args.target_shape,
        cnv_file=args.cnv_file,
        cnv_log_transform=args.cnv_log_transform,
    )
    return (train, val, test, train_ds, val_ds, test_ds, val_chroms, test_chroms)


def main():
    # init args
    args = init_args()

    # Set seed for reproducibility BEFORE any model creation
    # This is critical for DDP to ensure all ranks have the same model
    pl.seed_everything(args.seed, workers=True)

    # make output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # get the local rank, used for distributed training
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    # create a logger, only for the main process
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    if local_rank == 0:
        file_handler = logging.FileHandler(os.path.join(args.output_dir, "train.log"))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    else:
        # add a null handler to avoid errors in other processes
        logger.addHandler(logging.NullHandler())
    logger.info("Hostname: %s", os.uname().nodename)
    logger.info("GPU type: %s", torch.cuda.get_device_name(local_rank))
    logger.info("Number of GPUs: %d", torch.cuda.device_count())
    logger.info("Started")
    logger.info("Starting training with args: %s", args)

    # init datasets
    (
        train_df,
        val_df,
        test_df,
        train_ds,
        val_ds,
        test_ds,
        val_chroms,
        test_chroms,
    ) = init_dataset(args=args)
    logger.info(
        f"Train size: {len(train_ds)}, Val size: {len(val_ds)}, Test size: {len(test_ds)}"
    )

    # get the devices
    if args.devices == "auto":
        devices = list(range(torch.cuda.device_count()))
    else:
        devices = [int(x) for x in args.devices.replace(" ", "").split(",")]
    logger.info("Using devices: %s", devices)

    data_params = {
        "cool_files": args.cool_files,
        "balance": args.balance,
        "window_size": args.window_size,
        "bw_files": args.bw_files,
        "bw_transforms": args.bw_transforms,
        "cnv_file": args.cnv_file,
        "cnv_log_transform": args.cnv_log_transform,
        "genome": args.genome,
        "resolution": train_ds.resolution,
        "diagonal_offset": args.diagonal_offset,
        "use_fold": args.use_fold,
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "test_size": len(test_ds),
        "val_chroms": val_chroms,
        "test_chroms": test_chroms,
        "target_crop_size": args.target_crop_size,
        "target_normalization": args.target_normalization,
        "target_shape": args.target_shape,
        # "bw_max_clip": bw_max_clip,
        "augmentation": {
            "rc": args.rc,
            "max_seq_shift": args.max_seq_shift,
            "n_shifts_per_sample": args.n_shifts_per_sample,
        },
    }

    # load model params from file if provided
    if args.model_params:
        with open(args.model_params, "r") as f:
            user_model_params = yaml.safe_load(f)
        # copy the model params file to the output directory
        os.system(f"cp {args.model_params} {args.output_dir}/model_params.yaml")
    else:
        user_model_params = {}

    model_params = {
        "input_seq_len": args.window_size,
        "input_channels": train_ds[0][0].shape[0],
        "chunk_size": train_ds.resolution,  # resolution of the Hi-C data
        "embedding_dim": 256,
        "target_crop_size": args.target_crop_size,
        "n_tasks": len(args.cool_files),
        "diagonal_offset": args.diagonal_offset,
        "target_shape": args.target_shape,
        "use_symmetric2d": args.use_symmetric2d,
        "encoder_params": {
            "n_blocks": 9,
            "stem_kernel_size": 15,
            "stem_channels": 64,
            "channel_init": 64,
            "kernel_size": 5,
            "norm": True,
            "pool_func": "attn",
            "pool_size": 2,
            "residual": True,
        },
        "transformer_params": {
            "n_blocks": 1,
            "n_heads": 8,
            "n_pos_features": 32,
            "key_len": 64,
            "value_len": 64,
            "pos_dropout": 0.01,
            "attn_dropout": 0.05,
            "ff_dropout": 0.05,
        },
        "decoder_params": {
            "n_blocks": 6,
            "stem_channels": 128,
            "channel_init": 128,
            "dilation_mult": 2,
            "norm": True,
            "residual": True,
            "dropout": 0.05,
        },
    }

    # override model params with user provided params
    model_params.update(user_model_params)

    train_params = {
        "batch_size": args.batch_size,
        "devices": devices,
        "num_workers": 10,
        "learning_rate": args.learning_rate,
        "precision": args.precision,
        "weight_decay": args.weight_decay,
        "gradient_clip_val": args.gradient_clip_val,
        "max_epochs": args.max_epochs,
        "output_dir": args.output_dir,
        "checkpoint": True,
        "early_stopping": True,
        "patience": args.patience,
        # "train_sampler_size": len(train_df) if len(train_ds) > len(train_df) else None,
    }

    scheduler_params = {
        "warmup_epochs": 5,
        "T_max": args.max_epochs,
        "eta_min": 1e-6,
    }

    # create the model
    lighting_model = epifold.lighting.EpiFoldLightning(
        data_params=data_params,
        model_params=model_params,
        train_params=train_params,
        scheduler_params=scheduler_params,
    )

    # write model to a text file
    with open(os.path.join(args.output_dir, "model.txt"), "w") as f:
        f.write(str(lighting_model))

    # plot model
    # print model summary
    logger.info(
        f"Encoder receptive field: {lighting_model.model.seq_encoder.receptive_field}"
    )
    logger.info(
        f"Decoder receptive field: {lighting_model.model.decoder_tower.receptive_field}"
    )
    logger.info(
        f"Embedding length for each chunk before projection: {lighting_model.model.encoder_output_seq_len}"
    )
    logger.info("Model summary:")
    logger.info(pl.utilities.model_summary.ModelSummary(lighting_model))

    # load from checkpoint if provided
    if args.starting_ckpt is not None:
        logger.info(f"Loading model from checkpoint: {args.starting_ckpt}")
        lighting_model = epifold.lighting.EpiFoldLightning.load_from_checkpoint(
            args.starting_ckpt,
        )
        logger.info("Loaded model from checkpoint")

    # train the model
    logger.info("Starting training")
    trainer = lighting_model.train_on_dataset(train_ds, val_ds)
    logger.info("Finished training")

    # predict only on the main process
    if local_rank == 0:
        # best model
        best_checkpoint = trainer.checkpoint_callback.best_model_path
        logger.info("Best model: %s", best_checkpoint)
        model = epifold.lighting.EpiFoldLightning.load_from_checkpoint(best_checkpoint)
        model.eval()

        # predict on the test set
        preds = lighting_model.predict_on_dataset(
            test_ds, devices=[devices[0]] if len(devices) > 0 else "cpu"
        )

        # save the predictions
        np.save(os.path.join(args.output_dir, "preds.npy"), preds)

        # get the test output
        y = torch.stack([x[1] for x in test_ds]).detach().cpu().numpy()
        # MSE Loss
        test_loss = np.mean((preds - y) ** 2)
        logger.info("Test loss: %s", test_loss)

        # save dataset for future use
        train_df.to_csv(
            os.path.join(args.output_dir, "train.csv.gz"),
            index=False,
            compression="gzip",
        )
        val_df.to_csv(
            os.path.join(args.output_dir, "val.csv.gz"), index=False, compression="gzip"
        )
        test_df.to_csv(
            os.path.join(args.output_dir, "test.csv.gz"),
            index=False,
            compression="gzip",
        )

        # print model
        logger.info("Finished")
        logger.info(lighting_model)

        # from torchview import draw_graph
        # g = draw_graph(
        #     lighting_model.model,
        #     input_size=(1, 4, 1048576),
        #     depth=5,
        #     device="meta",
        # ).visual_graph
        # g.render(
        #     os.path.join(args.output_dir, "model"),
        #     format="svg",
        #     cleanup=True,
        # )


if __name__ == "__main__":
    main()
