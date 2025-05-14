import torch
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
from diffusers import UNet2DModel, DDPMScheduler
from diffusers.optimization import get_cosine_schedule_with_warmup
from diffusers.utils import make_image_grid
import torch.nn.functional
from accelerate import Accelerator
from accelerate import notebook_launcher
from huggingface_hub import create_repo, upload_folder
from tqdm.auto import tqdm
from pathlib import Path

#Most code from and inspired by:
#https://huggingface.co/docs/diffusers/v0.16.0/en/tutorials/basic_training#load-the-dataset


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
    batch_size = 64
    test_size = .2
    val_size = .2
    eval_batch_size = 16  # how many images to sample during evaluation
    num_epochs = 5
    gradient_accumulation_steps = 1
    learning_rate = 1e-4
    lr_warmup_steps = 500
    save_image_epochs = 10
    save_model_epochs = 30
    mixed_precision = "fp16"  # `no` for float32, `fp16` for automatic mixed precision
    output_dir = "src/output_UNet"

    push_to_hub = False  # whether to upload the saved model to the HF Hub
    hub_private_repo = False
    overwrite_output_dir = True  # overwrite the old model when re-running the notebook
    seed = 0


config = TrainingConfig()


# loading the image examples and column names

image_numpy = np.load(path_to_img_np)
labels_numpy = np.load(path_to_class_np)

#split data into train and test
X_train, X_test, Y_train, Y_test = train_test_split(image_numpy, labels_numpy,test_size=config.test_size, random_state=42)

#split train to also include validation set
X_train, X_val, Y_train, Y_val = train_test_split(X_train, Y_train, test_size=config.val_size, random_state=42)

# creating datasets using torch

X_train_tensor = torch.tensor(X_train, dtype=torch.float32).permute(0, 3, 1, 2)  # shape: [# of Examples, Height, Width, RGB] or (89400, 16, 16, 3)
Y_train_tensor = torch.tensor(Y_train, dtype=torch.float32)

X_val_tensor = torch.tensor(X_val, dtype=torch.float32).permute(0, 3, 1, 2)
Y_val_tensor = torch.tensor(Y_val, dtype=torch.float32)

X_test_tensor = torch.tensor(X_test, dtype=torch.float32).permute(0, 3, 1, 2)
Y_test_tensor = torch.tensor(Y_test, dtype=torch.float32)

#changing dataset to [0, 1] scale
X_train_tensor = X_train_tensor / 255.0
X_val_tensor   = X_val_tensor / 255.0
X_test_tensor  = X_test_tensor / 255.0

train_dataset = TensorDataset(X_train_tensor, Y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, Y_val_tensor)
test_dataset = TensorDataset(X_test_tensor, Y_test_tensor)

# creating loaders using torch

train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)

#creating our UNet2D base 

model = UNet2DModel(
    sample_size=config.image_size,
    in_channels=3,
    out_channels=3,
    layers_per_block=2,
    block_out_channels=(64, 128, 128),
    down_block_types=("DownBlock2D", "DownBlock2D", "DownBlock2D"),
    up_block_types=("UpBlock2D", "UpBlock2D", "UpBlock2D"),
)

#
sample_image = train_dataset[0][0].unsqueeze(0)

#checking input and outputs are the same

#print("Input shape:", sample_image.shape)
#print("Output shape:", model(sample_image, timestep=0).sample.shape)

#Checking if noisy image actually works

noise_scheduler = DDPMScheduler(num_train_timesteps=1000)
# noise = torch.randn(sample_image.shape)
# timesteps = torch.LongTensor([50])
# noisy_image = noise_scheduler.add_noise(sample_image, noise, timesteps)
# Image.fromarray(((noisy_image.permute(0, 2, 3, 1) + 1.0) * 127.5).type(torch.uint8).numpy()[0]).show()



#Adam optimizer and learning rate scheduler
optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
lr_scheduler = get_cosine_schedule_with_warmup(
    optimizer=optimizer,
    num_warmup_steps=config.lr_warmup_steps,
    num_training_steps=(len(train_loader) * config.num_epochs),
)


#our train loop. Loop trains based on accelerator, and is started using notebook launcher

def train_loop(config, model, noise_scheduler, optimizer, train_loader, lr_scheduler):
    # Initialize accelerator and tensorboard logging
    accelerator = Accelerator(
        mixed_precision=config.mixed_precision,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        log_with="tensorboard",
        project_dir=os.path.join(config.output_dir, "logs"),
    )
    if accelerator.is_main_process:
        if config.output_dir is not None:
            os.makedirs(config.output_dir, exist_ok=True)
        if config.push_to_hub:
            repo_id = create_repo(
                repo_id=config.hub_model_id or Path(config.output_dir).name, exist_ok=True
            ).repo_id
        accelerator.init_trackers("train_example")

    # Prepare everything
    # There is no specific order to remember, you just need to unpack the
    # objects in the same order you gave them to the prepare method.
    model, optimizer, train_loader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_loader, lr_scheduler
    )

    global_step = 0

    # Now you train the model
    for epoch in range(config.num_epochs):
        progress_bar = tqdm(total=len(train_loader), disable=not accelerator.is_local_main_process)
        progress_bar.set_description(f"Epoch {epoch}")

        for step, batch in enumerate(train_loader):
            clean_images, labels = batch
            # Sample noise to add to the images
            noise = torch.randn(clean_images.shape, device=clean_images.device)
            bs = clean_images.shape[0]

            # Sample a random timestep for each image
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps, (bs,), device=clean_images.device,
                dtype=torch.int64
            )

            # Add noise to the clean images according to the noise magnitude at each timestep
            # (this is the forward diffusion process)
            noisy_images = noise_scheduler.add_noise(clean_images, noise, timesteps)

            with accelerator.accumulate(model):
                # Predict the noise residual
                noise_pred = model(noisy_images, timesteps, return_dict=False)[0]
                loss = torch.nn.functional.mse_loss(noise_pred, noise)
                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            progress_bar.update(1)
            logs = {"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0], "step": global_step}
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)
            global_step += 1

        # After each epoch you optionally sample some demo images with evaluate() and save the model
        if accelerator.is_main_process:
            if (epoch + 1) % config.save_image_epochs == 0 or epoch == config.num_epochs - 1:
                evaluate(config, epoch, model, noise_scheduler)

            if (epoch + 1) % config.save_model_epochs == 0 or epoch == config.num_epochs - 1:
                torch.save(accelerator.unwrap_model(model).state_dict(), os.path.join(config.output_dir, f"model_epoch_{epoch+1}.pt"))

#updated evaluator from ddpm
def evaluate(config, epoch, model, noise_scheduler):
    model.eval()
    with torch.no_grad():
        sample = torch.randn(
            (config.eval_batch_size, 3, config.image_size, config.image_size),
            device="cuda" if torch.cuda.is_available() else "cpu"
        )
        for t in reversed(range(noise_scheduler.config.num_train_timesteps)):  # Fix deprecation warning
            timestep = torch.tensor(t, device=sample.device, dtype=torch.long)  # Make scalar
            noise_pred = model(sample, timestep).sample
            sample = noise_scheduler.step(noise_pred, t, sample).prev_sample  # Keep `t` as int here

        # Convert to PIL and save
        images = (sample.clamp(-1, 1) + 1.0) * 127.5
        images = images.permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)
        pil_images = [Image.fromarray(img) for img in images]

        image_grid = make_image_grid(pil_images, rows=4, cols=4)
        os.makedirs(os.path.join(config.output_dir, "samples"), exist_ok=True)
        image_grid.save(f"{config.output_dir}/samples/{epoch:04d}.png")

args = (config, model, noise_scheduler, optimizer, train_loader, lr_scheduler)

notebook_launcher(train_loop, args, num_processes=1)

sample_images = sorted(glob.glob(f"{config.output_dir}/samples/*.png"))
Image.open(sample_images[-1])
