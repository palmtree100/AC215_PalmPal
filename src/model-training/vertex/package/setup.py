from setuptools import find_packages, setup

# torch / torchvision ship in the Vertex prebuilt PyTorch container, so we do NOT
# pin them here (pinning can fight the container's CUDA build). Only the extras
# train.py needs on top of the base image are listed.
setup(
    name="palmpal-trainer",
    version="0.1",
    packages=find_packages(),
    install_requires=[
        "timm>=1.0",
        "scikit-learn>=1.3",
        "wandb>=0.17",
    ],
)
