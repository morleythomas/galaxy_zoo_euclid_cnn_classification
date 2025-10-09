import os
import torch

import polars as pl

from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from PIL import Image

import config


class ImageDataset():

    def __init__(self, label_column, device, img_col="jpg_loc_gz_arcsinh_vis_y", features = []):

        # Get full dataset
        df = pl.read_csv(os.path.join(config.PATH, "data/morphology_catalogue.csv"))

        # Trim to get label, features and image file col
        df = df.select([label_column] + features + [img_col])

        # Trim image file names
        df = df.with_columns((pl.col(img_col).str.split("/").list.slice(-2, 2).list.join(pl.lit("/"))).alias("img_files"))

        # Convert labels to binary
        df = df.with_columns((pl.col(label_column).map_elements(lambda x: 0 if x < .5 else 1)))

        self.dataset = TorchImgDataset(df["img_files"], df[label_column])
        self.text_dataset = df

        self.loader = DataLoader(
            self.dataset, 
            batch_size = config.Loader.BATCH_SIZE, 
            shuffle = config.Loader.SHUFFLE,
            num_workers = config.Loader.NUM_WORKERS
            )
        

class TorchImgDataset(torch.utils.data.Dataset):

    def __init__(self, image_paths, labels):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transforms.Compose([
            transforms.Resize(config.TorchTransforms.RESIZE),
            transforms.ToTensor(),
            transforms.Normalize(config.TorchTransforms.NORMALIZE_MEAN, config.TorchTransforms.NORMALIZE_STD)
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Open image using PIL
        img = Image.open(os.path.join(config.PATH, "data/image_files", img_path)).convert("RGB")
        
        # Apply transforms
        if self.transform:
            img = self.transform(img)
        
        return img, label