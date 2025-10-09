import sys
import os
sys.path.append('src')

import dataset, models, config
import torch

import torch.nn as nn
import torch.optim as optim


def main():
    # TODO: src.fetchdataset ...

    if torch.cuda.is_available():
        device = "cuda"
    if torch.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    image_dataset = dataset.ImageDataset(label_column = "merging_merger_fraction", device = device)
    model = models.Network().to(device)    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=config.Training.LR, momentum=config.Training.MOMENTUM)
    
    model.train(
        image_dataset.loader,
        criterion,
        optimizer,
        device,
        config.Training.N_EPOCHS
    )


if __name__ == "__main__":
    main()
