import os
import sys
import argparse
import torch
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


def init_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--intervals_file",
        type=str,
        help="path to the interval file",
        required=True,
    )
    parser.add_argument(
        "--mcool_file",
        type=str,
        help="path to mcool file",
        required=True,
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=5000,
        help="resolution of the mcool file",
    )
    parser.add_argument(
        "--balance",
        type=bool,
        default=False,
        help="whether to balance the Hi-C data",
    )
    parser.add_argument(
        "--bw_files",
        type=str,
        help="path to chip-seq bigwig file",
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
        default=4_000_000,  # 4 Mb
        help="genome window size",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        help="directory to save models",
        required=True,
    )
    parser.add_argument(
        "--use_fold",
        type=str,
        default="fold0",
        help="fold to use for training",
    )
    # model training parameters
    parser.add_argument(
        "--batch_size",
        type=int,
        default=2,
        help="batch size",
    )
    parser.add_argument(
        "--devices",
        type=str,
        default="0,1",
        help="list of devices to use; auto means use all available devices",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-3,
        help="learning rate",
    )
    parser.add_argument(
        "--max_epochs",
        type=int,
        default=40,
        help="maximum number of epochs",
    )
    return parser.parse_args()


def init_dataset(args: argparse.Namespace) -> dict:
    intervals = pd.read_csv(args.intervals_file)
    val_chroms = five_fold_config(args.use_fold)["val_chroms"]
    test_chroms = five_fold_config(args.use_fold)["test_chroms"]

    # split the regions into train, val, test
    val = intervals[intervals["chrom"].isin(val_chroms)].reset_index(drop=True)
    test = intervals[intervals["chrom"].isin(test_chroms)].reset_index(drop=True)
    train = intervals[~intervals["chrom"].isin(val_chroms + test_chroms)].reset_index(
        drop=True
    )
    # train = train.sample(frac=0.1, random_state=42)
    # val = val.sample(frac=0.1, random_state=42)
    # test = test.sample(frac=0.05, random_state=42)
    print(
        f"total intervals: {len(intervals)}, train: {len(train)}, val: {len(val)}, test: {len(test)}"
    )

    train_ds = epifold.data.dataset.GenomeInteractionDataset(
        intervals=train,
        mcool_file=args.mcool_file,
        resolution=args.resolution,
        balance=args.balance,
        genome=args.genome,
        bigwig_files=args.bw_files,
        bigwig_signal_max_clip=None,
    )

    test_ds = epifold.data.dataset.GenomeInteractionDataset(
        intervals=test,
        mcool_file=args.mcool_file,
        resolution=args.resolution,
        balance=args.balance,
        genome=args.genome,
        bigwig_files=args.bw_files,
        bigwig_signal_max_clip=None,
    )

    val_ds = epifold.data.dataset.GenomeInteractionDataset(
        intervals=val,
        mcool_file=args.mcool_file,
        resolution=args.resolution,
        balance=args.balance,
        genome=args.genome,
        bigwig_files=args.bw_files,
        bigwig_signal_max_clip=None,
    )
    return (train, val, test, train_ds, val_ds, test_ds, val_chroms, test_chroms)


if __name__ == "__main__":
    args = init_args()
    (
        train,
        val,
        test,
        train_ds,
        val_ds,
        test_ds,
        val_chroms,
        test_chroms,
    ) = init_dataset(args=args)

    # get the devices
    if args.devices == "auto":
        args.devices = list(range(torch.cuda.device_count()))
    else:
        devices = [int(x) for x in args.devices.replace(" ", "").split(",")]

    # make output directory
    os.makedirs(args.output_dir, exist_ok=True)

    data_params = {
        "mcool_file": args.mcool_file,
        "window_size": args.window_size,
        "bw_files": args.bw_files,
        "genome": args.genome,
        "resolution": args.resolution,
        "use_fold": args.use_fold,
        "train_size": len(train),
        "val_size": len(val),
        "test_size": len(test),
        "val_chroms": val_chroms,
        "test_chroms": test_chroms,
        # "bw_max_clip": bw_max_clip,
    }

    model_params = {
        "input_seq_len": args.window_size,
        "input_channels": train_ds[0][0].shape[0],
        "chunk_size": args.resolution,
        "embedding_dim": 256,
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

    train_params = {
        "batch_size": args.batch_size,
        "devices": devices,
        "num_workers": 16,
        "learning_rate": args.learning_rate,
        "max_epochs": args.max_epochs,
        "output_dir": args.output_dir,
        "checkpoint": True,
    }

    scheduler_params = {
        "scheduler": "cosine",
        "T_max": 10,
        "eta_min": 1e-6,
    }

    # print(data_params, model_params, train_params, scheduler_params)

    # create the model
    lighting_model = epifold.lighting.EpiFoldLightning(
        data_params=data_params,
        model_params=model_params,
        train_params=train_params,
        scheduler_params=scheduler_params,
    )
    print(lighting_model)

    # train the model
    trainer = lighting_model.train_on_dataset(train_ds, val_ds)

    # best model
    best_checkpoint = trainer.checkpoint_callback.best_model_path
    # best_checkpoint = "tmp/2025_03_12_20_28/version_0/checkpoints/epoch=3-step=212.ckpt"
    print(best_checkpoint)
    model = epifold.lighting.EpiFoldLightning.load_from_checkpoint(best_checkpoint)
    model.eval()

    preds = lighting_model.predict_on_dataset(test_ds, devices=[0])
    # print(preds)
    # save the predictions
    np.save(os.path.join(args.output_dir, "preds.npy"), preds)

    # get the test output
    y = torch.stack([x[1] for x in test_ds]).detach().cpu().numpy()
    np.save(os.path.join(args.output_dir, "y.npy"), y)

    # save dataset
    train.to_csv(os.path.join(args.output_dir, "train.csv"), index=False)
    val.to_csv(os.path.join(args.output_dir, "val.csv"), index=False)
    test.to_csv(os.path.join(args.output_dir, "test.csv"), index=False)
    print("done")
