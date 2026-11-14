"""Train/eval transforms.  Owner: TV2.

Order (plan section 6, made explicit):
    decode uint8 -> resize 256->224 -> [train: flips / rot90] -> [corruption, uint8 in/out]
    -> float -> ImageNet normalise.
No lambdas: Windows DataLoader workers pickle the transform.
"""
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_train_transform(cfg: dict):
    raise NotImplementedError


def build_eval_transform(cfg: dict):
    raise NotImplementedError
