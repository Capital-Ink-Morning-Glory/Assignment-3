import torch
from fastapi import FastAPI
from fastapi.responses import FileResponse
from helper_lib.data_loader import get_data_loader
from helper_lib.trainer import train_gan
from helper_lib.generator import generate_samples
from helper_lib.model import get_model
from pathlib import Path

batch_size = 64
train_loader = get_data_loader('./data', batch_size=batch_size)

generator = get_model('Generator')
discriminator = get_model('Discriminator')

z_dim = 100
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Trained generator
trained_gen = train_gan(generator, z_dim, discriminator, 5, train_loader, device, 15, 5e-5,
                        0.01)

# Generation
fixed_noise = torch.randn(batch_size, z_dim).to(device)
generate_samples(trained_gen, fixed_noise)

# API
app = FastAPI()


@app.get("/")
async def get_image():
    image_path = Path("Generation.png")
    if not image_path.is_file():
        return {"error": "Image not found on the server!"}
    return FileResponse(image_path)

