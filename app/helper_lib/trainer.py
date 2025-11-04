import torch
import torch.optim as optim
from tqdm import tqdm


def train_gan(generator, z_dim, discriminator, n_critic, data_loader, device, epochs, lr, clip_value):
    # TODO: run several iterations of the training loop (based on epochs parameter) and return the model
    """
    :param z_dim: The dimension of our random normal variable.
    :param clip_value: For weight clipping.
    :return: A trained generator.
    """
    datalogs = []

    opt_gen = optim.RMSprop(generator.parameters(), lr=lr)
    opt_critic = optim.RMSprop(discriminator.parameters(), lr=lr)

    for epoch in range(epochs):
        # for batch_idx, (real, _) in enumerate(data_loader):
        # model.train()
        train_loader_with_progress = tqdm(
            iterable=data_loader, ncols=120, desc=f"Epoch {epoch + 1}/{epochs}"
        )
        for batch_number, (real, _) in enumerate(train_loader_with_progress):
            real = real.to(device)
            batch_size = real.size(0)

            ## === Train Critic === ##
            for _ in range(n_critic):
                noise = torch.randn(batch_size, z_dim).to(device)
                fake = generator(noise).detach()
                critic_real = discriminator(real).mean()
                critic_fake = discriminator(fake).mean()
                loss_critic = -(critic_real - critic_fake)

                discriminator.zero_grad()
                loss_critic.backward()
                opt_critic.step()

                # Weight clipping
                for p in discriminator.parameters():
                    p.data.clamp_(-clip_value, clip_value)

            ## === Train Generator === ##
            noise = torch.randn(batch_size, z_dim).to(device)
            fake = generator(noise)
            loss_gen = -discriminator(fake).mean()

            generator.zero_grad()
            loss_gen.backward()
            opt_gen.step()

            if batch_number % 100 == 0:
                train_loader_with_progress.set_postfix(
                    {
                        "Batch": f"{batch_number}/{len(data_loader)}",
                        "D loss": f"{loss_critic.item():.4f}",
                        "G loss": f"{loss_gen.item():.4f}",
                    }
                )
                datalogs.append(
                    {
                        "epoch": epoch + batch_number / len(data_loader),
                        "Batch": batch_number / len(data_loader),
                        "D loss": loss_critic.item(),
                        "G loss": loss_gen.item(),
                    }
                )

    return generator