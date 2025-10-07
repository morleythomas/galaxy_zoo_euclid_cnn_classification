import os

import polars as pl

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from PIL import Image

from config import PATH, TorchTransforms

class MakeDatset():

    def init(self, device="cpu"):

        
        
        self.transform = transforms.Compose(
            transforms.Resize(TorchTransforms.RESIZE),
            transforms.ToTensor(),
            transforms.Normalize(TorchTransforms.NORMALIZE_MEAN, TorchTransforms.NORMALIZE_STD)
        )

        # Directories for each image
        self.img_files = [
            os.path.join(
                PATH, 
                "/data/image_files/", 
                img_file.split("_")[0],
                img_file
                ) for img_file in self.df["img_file"]
                ]

        