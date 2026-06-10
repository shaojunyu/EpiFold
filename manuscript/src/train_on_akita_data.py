import os
import sys
import argparse
import yaml
import logging
import torch
import pytorch_lightning as pl
import pandas as pd
import numpy as np
import random

# torch.backends.cuda.matmul.allow_tf32 = True
# torch.backends.cudnn.benchmark = True
# get the parent directory of the current file
script_dir = os.path.dirname(os.path.realpath(__file__))
# add parent directory to the sys.path
sys.path.append(os.path.join(script_dir, "../../src"))
import epifold.data.dataset
import epifold.model.models
import epifold.lighting


def set_seed(seed=42):
    """Set all random seeds to ensure reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Ensure deterministic behavior
    # torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # PyTorch Lightning also needs to be seeded
    pl.seed_everything(seed, workers=True)
    # Set environment variable to ensure full reproducibility
    os.environ["PYTHONHASHSEED"] = str(seed)


def init_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_params",
        type=str,
        help="path to the model params file. If provided, it will override the default model params",
        required=False,
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=2048,
        help="resolution of the mcool file if using a mcool file, otherwise resolution of the cool file",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        help="directory to save models",
        required=True,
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
        "--batch_size",
        type=int,
        default=4,
        help="batch size",
    )
    parser.add_argument(
        "--max_epochs",
        type=int,
        default=100,
        help="maximum number of epochs",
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
        default="upper_tri",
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
        help="random seed for reproducibility",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=30,
        help="early stopping patience",
    )
    parser.add_argument(
        "--rc_augment",
        action="store_true",
        help="apply reverse complement augmentation to DNA sequences by expanding the training set",
        default=False,
    )
    parser.add_argument(
        "--rc_augment_ratio",
        type=float,
        default=0.1,
        help="ratio of samples to augment with RC (default: 0.1 for 10%)",
    )
    return parser.parse_args()


def init_dataset(args: argparse.Namespace) -> tuple:
    train_ds = epifold.data.dataset.AkitaDataset(
        input_numpy_file="paper/notebooks/akita/data/1m_onehot/akita_numpy/train_inputs.npy",
        target_numpy_file="paper/notebooks/akita/data/1m_onehot/akita_numpy/train_targets.npy",
        rc_augment=args.rc_augment,
        rc_augment_ratio=args.rc_augment_ratio,
        rc_augment_seed=args.seed,  # Use same seed as training for reproducibility
    )

    test_ds = epifold.data.dataset.AkitaDataset(
        input_numpy_file="paper/notebooks/akita/data/1m_onehot/akita_numpy/test_inputs.npy",
        target_numpy_file="paper/notebooks/akita/data/1m_onehot/akita_numpy/test_targets.npy",
        rc_augment=False,  # No augmentation for test set
    )

    val_ds = epifold.data.dataset.AkitaDataset(
        input_numpy_file="paper/notebooks/akita/data/1m_onehot/akita_numpy/valid_inputs.npy",
        target_numpy_file="paper/notebooks/akita/data/1m_onehot/akita_numpy/valid_targets.npy",
        rc_augment=False,  # No augmentation for validation set
    )
    return (train_ds, val_ds, test_ds)


def main():
    # init args
    args = init_args()

    # Set random seed (before all operations)
    set_seed(args.seed)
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
    logger.info("Random seed: %d", args.seed)
    logger.info("Started")
    logger.info("Starting training with args: %s", args)
    logger.info("cmd: %s", " ".join(sys.argv))

    # init datasets
    (
        train_ds,
        val_ds,
        test_ds,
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

    # load model params from file if provided
    if args.model_params:
        with open(args.model_params, "r") as f:
            user_model_params = yaml.safe_load(f)
        # copy the model params file to the output directory
        os.system(f"cp {args.model_params} {args.output_dir}/model_params.yaml")
    else:
        user_model_params = {}

    data_params = {
        "rc_augment": args.rc_augment,
    }

    model_params = {
        "input_seq_len": 1_048_576,
        "input_channels": 4,
        "chunk_size": 2048,  # resolution of the Hi-C data
        "embedding_dim": 128,
        "target_crop_size": 32,
        "n_tasks": 2,
        "diagonal_offset": 2,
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
        "num_workers": 16,
        "learning_rate": args.learning_rate,
        "precision": args.precision,
        "max_epochs": args.max_epochs,
        "output_dir": args.output_dir,
        "checkpoint": True,
        "early_stopping": True,
        "patience": args.patience,
        # "gradient_clip_val": 10.0,
    }

    scheduler_params = {
        "warmup_epochs": 15,
        "T_max": args.max_epochs,
        "eta_min": 1e-6,
    }

    # Save complete configuration information
    config_info = {
        "seed": args.seed,
        "hostname": os.uname().nodename,
        "gpu": torch.cuda.get_device_name(local_rank),
        "cuda_version": torch.version.cuda,
        "pytorch_version": torch.__version__,
        "model_params": model_params,
        "train_params": train_params,
        "scheduler_params": scheduler_params,
        "command": " ".join(sys.argv),
    }

    with open(os.path.join(args.output_dir, "config.yaml"), "w") as f:
        yaml.dump(config_info, f)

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
        f"Decoder receptive field: {lighting_model.model.decoder.tower.receptive_field}"
    )
    logger.info(
        f"Embedding length for each chunk before projection: {lighting_model.model.encoder_output_seq_len}"
    )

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

        # print model
        logger.info("Finished")
        logger.info("Model summary:")
        logger.info(pl.utilities.model_summary.ModelSummary(lighting_model))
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
