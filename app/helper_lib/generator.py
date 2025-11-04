import matplotlib.pyplot as plt
import torch
from torchvision.utils import make_grid


def generate_samples(generator, fixed_noise):
    # TODO: generate num_samples points in the latent space, run the decoder to construct an image, and plot the samples on a grid
    """
    :param fixed_noise: Random noise vectors to monitor the learning progress of generator.
    """
    with torch.no_grad():
        fake = generator(fixed_noise).detach().cpu()
    grid = make_grid(fake, normalize=True)
    plt.imshow(grid.permute(1, 2, 0))
    plt.title(f"Sample Image")
    plt.axis("off")
    plt.savefig('Generation.png')
