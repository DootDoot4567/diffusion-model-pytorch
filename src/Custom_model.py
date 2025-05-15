import torch
import torch.nn.functional
import torchvision
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from dotenv import load_dotenv
import os
import glob
from torch.utils.data import TensorDataset, DataLoader
from PIL import Image
from sklearn.model_selection import train_test_split
from dataclasses import dataclass
from diffusers import UNet2DModel
from diffusers.utils import make_image_grid

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f'Using device: {device}')

load_dotenv()

# creating variables using env path variables to images and classes

path_to_img = os.getenv("PATH_TO_JPG_IMGS")
path_to_class = os.getenv("PATH_TO_CSV_CLASS")

#path to numpy versions of imgs and classes

path_to_img_np = os.getenv("PATH_TO_NUMPY_IMGS")
path_to_class_np = os.getenv("PATH_TO_NUMPY_CLASS")

#Making a dataclass for all hyperparamenters

@dataclass
class TrainingConfig:
    image_size = 16  # the generated image resolution
    batch_size = 512
    num_epochs = 100
    learning_rate = 1e-4
 
    output_dir = "src/output_CustomModel"

config = TrainingConfig()

# loading the image examples and column names

image_numpy = np.load(path_to_img_np)
labels_numpy = np.load(path_to_class_np)

# creating datasets using torch

X_train_tensor = torch.tensor(image_numpy, dtype=torch.float32).permute(0, 3, 1, 2)  # shape: [# of Examples, Height, Width, RGB] or (89400, 16, 16, 3)
Y_train_tensor = torch.tensor(labels_numpy, dtype=torch.float32)

#changing dataset to [0, 1] scale
X_train_tensor = X_train_tensor / 255.0

train_dataset = TensorDataset(X_train_tensor, Y_train_tensor)

# creating loaders using torch
train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)

#creating our UNet2D base 

model_unet = UNet2DModel(
    sample_size=config.image_size,
    in_channels=3,
    out_channels=3,
    layers_per_block=2,
    block_out_channels=(64, 128, 128),
    down_block_types=("DownBlock2D", "DownBlock2D", "DownBlock2D"),
    up_block_types=("UpBlock2D", "UpBlock2D", "UpBlock2D"),
)

model = model_unet.to(device)

#OPTIONAL
#uncomment the optional code to make a grid of items in the train_loader

# x, y = next(iter(train_loader))
# print('Input shape:', x.shape)  # Should be (batch_size, channels, height, width)
# # print('Labels:', y)

# def imshow(img):
#     npimg = img.numpy()
#     plt.imshow(np.transpose(npimg, (1, 2, 0))) # CHW to HWC
#     plt.show()

# # Display the grid of images (all images in the batch)
# imshow(torchvision.utils.make_grid(x))


#function that adds noise to the target picture
def noise_adder(image, amount):
  
    noise = torch.rand_like(image)
    amount = amount.view(-1, 1, 1, 1)

    return image*(1-amount) + noise*amount 


#set our number of epochs and batchsize
num_epochs = config.num_epochs
batch_size = config.batch_size

#declare our loss function and optimizer
loss_fn = torch.nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3) 

#creating empty lists for both our val and train losses
train_losses = []
val_losses = []

for epoch in range(num_epochs):
    for images, labels in train_loader:
        model.train()
        images = images.to(device)
        noise_amount = torch.rand(images.shape[0]).to(device)
        noisy_x = noise_adder(images, noise_amount)

        pred = model(noisy_x, 0).sample
        
        loss = loss_fn(pred, images)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())


    # Print our the average of the loss values for this epoch:
    avg_train_loss = sum(train_losses[-len(train_loader):]) / len(train_loader)
    print(f'Epoch: {epoch}, Training Loss: {avg_train_loss:05f}')

plt.figure()

plt.plot(train_losses)
plt.title('Losses over time')
plt.xlabel("Time Step")
plt.ylabel("Loss")
plt.savefig(f"{config.output_dir}/results/custom_losses.jpg")

model.eval() 

n_steps = 40
n_samples = 16 
image = torch.rand(n_samples, 3, 16, 16).to(device)  #random starting noise

x = image.clone() 

for i in range(n_steps):
    noise_amount = torch.ones((x.shape[0],)).to(device) * (1 - (i / n_steps))  
    with torch.no_grad():
        pred = model(x, 0).sample
    mix_factor = 1 / (n_steps - i)
    x = x * (1 - mix_factor) + pred * mix_factor

# convert final output for grid display
grid_img = torchvision.utils.make_grid(x.detach().cpu(), nrow=4, normalize=True).permute(1, 2, 0).numpy()

# Plot
plt.figure(figsize=(6, 6))
plt.imshow(grid_img)
plt.title('Generated Images')
plt.axis("off")
plt.savefig(f"{config.output_dir}/results/final_sample_grid.jpg")
