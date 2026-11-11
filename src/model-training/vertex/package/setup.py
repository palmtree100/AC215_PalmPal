from setuptools import find_packages, setup

# torch ships in the Vertex prebuilt PyTorch 2.4 container, so we do NOT pin it here
# (pinning can fight the container's CUDA build). torchvision is pinned to the 0.19
# series that matches torch 2.4: if the image already has it, nothing is installed;
# if not, pip can't "helpfully" pull a newer torchvision that upgrades torch.
setup(
    name="palmpal-trainer",
    version="0.1",
    packages=find_packages(),
    install_requires=[
        "torchvision>=0.19,<0.20",
        "timm>=1.0",
        "scikit-learn>=1.3",
        "wandb>=0.17",
    ],
)
