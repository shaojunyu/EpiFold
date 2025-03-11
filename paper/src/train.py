import argparse
from datetime import datetime
import os
import numpy as np
import pandas as pd
import sys
import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl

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
        "--span_size",
        type=int,
        default=2_000_000,  # 4 Mb
        help="genome span size",
    )
    # parser.add_argument(
    #     "--step_size",
    #     type=int,
    #     default=100_000,  # 100 kb
    #     help="step size",
    # )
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
    return (
        train_ds,
        val_ds,
        test_ds,
    )


if __name__ == "__main__":
    args = init_args()
    # print(args)
    train_ds, val_ds, test_ds = init_dataset(args)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=32,
        prefetch_factor=1,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        pin_memory=True,
        num_workers=16,
        prefetch_factor=1,
        persistent_workers=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        pin_memory=True,
        num_workers=16,
        prefetch_factor=1,
        persistent_workers=True,
    )
    print(train_ds)

    lighting_model = epifold.lighting.EpiFoldLightning(
        model_params={},
        train_params={
            "batch_size": args.batch_size,
            "learning_rate": 1e-4,
            "weight_decay": 1e-4,
            "epochs": 20,
        },
    )

    # model = epifold.lighting.EpiFoldLightning(
    #     seq_len=args.span_size, chunk_size=args.resolution
    # )
    print(lighting_model)

    logger = pl.loggers.CSVLogger(
        name=datetime.now().strftime("%Y_%d_%m_%H_%M"), save_dir=args.output_dir
    )

    trainer = pl.Trainer(
        devices=[0],
        max_epochs=20,
        logger=logger,
        callbacks=[
            pl.callbacks.ModelCheckpoint(
                dirpath=args.output_dir,
                filename="model",
                monitor="val_loss",
                save_last=True,
                save_on_train_epoch_end=True,
                mode="min",
            )
        ],
    )
    torch.set_float32_matmul_precision("medium")
    trainer.fit(lighting_model, train_loader, val_loader)

    # train the model
    # model = epifold.model.models.EpiFoldModel(
    #     seq_len=args.span_size, chunk_size=args.resolution
    # )
    # loss function
    # criterion = torch.nn.MSELoss()
    # optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # model.to(device)
    # import tqdm

    # for epoch in range(20):
    #     model.train()
    #     for i, (inputs, targets) in tqdm.tqdm(enumerate(train_loader)):
    #         inputs = inputs.to(device)
    #         targets = targets.to(device)
    # optimizer.zero_grad()
    # outputs = model(inputs)
    # loss = criterion(outputs, targets)
    # loss.backward()
    # optimizer.step()
    #         targets = targets.to(device)
    #         optimizer.zero_grad()
    #         outputs = model(inputs)
    #         loss = criterion(outputs, targets)
    #         loss.backward()
    #         optimizer.step()
    #     print(f"epoch: {epoch}, loss: {loss.item()}")
