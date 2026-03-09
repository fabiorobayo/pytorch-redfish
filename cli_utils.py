from torch import nn
from timm.models.vision_transformer import VisionTransformer
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
from torchvision import transforms


def load_debug_model():

    model = VisionTransformer(
        in_chans=1,
        img_size=28,
        patch_size=14,
        num_classes=10,
        embed_dim=96,
        depth=8,
        num_heads=4,
        mlp_ratio=4.0,
    )
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Number of parameters: {num_params:,d}")

    loss_fn = nn.CrossEntropyLoss()

    return model, loss_fn


def load_data(batch_size: int = 256):
    base_transforms = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    mnist_full = MNIST("data", train=True, transform=base_transforms, download=True)

    train_loader = DataLoader(
        mnist_full,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
    )

    return train_loader

