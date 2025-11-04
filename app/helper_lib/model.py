import torch
import torch.nn as nn


def get_model(model_name):
    # TODO: define and return the appropriate model_name - GAN
    torch.manual_seed(0)

    if model_name == 'Generator':
        class Generator(nn.Module):
            def __init__(self, z_dim):
                super(Generator, self).__init__()
                self.z_dim = z_dim

                self.fc1 = nn.Linear(z_dim, 7 * 7 * 128)
                self.reshape = lambda x: x.view(x.size(0), 128, 7, 7)

                self.deconv1 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)
                self.bn1 = nn.BatchNorm2d(64)
                self.act1 = nn.ReLU(True)

                self.deconv2 = nn.ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1)
                self.bn2 = nn.BatchNorm2d(1)
                self.act2 = nn.Tanh()

            def forward(self, x):
                x = self.fc1(x)
                x = self.reshape(x)

                x = self.deconv1(x)
                x = self.bn1(x)
                x = self.act1(x)

                x = self.deconv2(x)
                x = self.bn2(x)
                x = self.act2(x)

                return x

        # Example usage
        model = Generator(z_dim=100)

    elif model_name == 'Discriminator':
        class Critic(nn.Module):  # Discriminator
            def __init__(self):
                super(Critic, self).__init__()
                self.conv1 = nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1)
                self.batchnorm1 = nn.BatchNorm2d(64)
                self.act1 = nn.LeakyReLU(0.2, inplace=True)

                self.conv2 = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)
                self.batchnorm2 = nn.BatchNorm2d(128)
                self.act2 = nn.LeakyReLU(0.2, inplace=True)

                self.flatten = nn.Flatten()

                self.fc1 = nn.Linear(7 * 7 * 128, 1)

            def forward(self, x):
                x = self.conv1(x)
                x = self.batchnorm1(x)
                x = self.act1(x)

                x = self.conv2(x)
                x = self.batchnorm2(x)
                x = self.act2(x)

                x = self.flatten(x)
                x = self.fc1(x)

                return x

        model = Critic()

    return model
