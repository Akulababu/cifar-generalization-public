"""Independent reproduction of the stratified 45k/5k split."""
from collections import Counter
import random


def split_indices(labels):
    if len(labels) != 50000 or Counter(labels) != Counter({i: 5000 for i in range(10)}):
        raise ValueError("requires all 50,000 official train labels")
    rng = random.Random(0)
    train, validation = [], []
    for label in range(10):
        indices = [i for i, value in enumerate(labels) if value == label]
        rng.shuffle(indices)
        validation.extend(indices[:500])
        train.extend(indices[500:])
    if set(train) & set(validation) or set(train) | set(validation) != set(range(50000)):
        raise ValueError("split overlap or incomplete coverage")
    return {"kind": "train_validation_candidate", "status": "unreviewed", "source": "cifar10_train",
            "seed": 0, "algorithm": "python.Random(0); class 0..9; shuffle; first500 validation",
            "train_indices": sorted(train), "validation_indices": sorted(validation)}
