PATH = "/Users/Tom/desktop/personal projects/Galaxy Zoo/Galaxy Zoo Euclid Q1/galaxy_classification"

class TorchTransforms:
    RESIZE = (224, 224)
    NORMALIZE_MEAN = (.5, .5, .5)
    NORMALIZE_STD = (.5, .5, .5)

class Training:
    LR = 0.001
    MOMENTUM = 0.9
    N_EPOCHS = 1

class Loader:
    BATCH_SIZE = 32
    SHUFFLE = True
    NUM_WORKERS = 0
