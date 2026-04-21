import kagglehub
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import torch
from dotenv import load_dotenv
import os
from torch.utils.data import Dataset, TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from collections import Counter

#           DATA IMPORTS
# ----------------------------------------

# 1. import data from kagglehub

#path = kagglehub.dataset_download("ebrahimelgazar/pixel-art")
#print("Path to dataset files:", path)


# 2. loading in environmental variables
load_dotenv()

# 3. creating variables using env path variables to images and classes

path_to_img = os.getenv("PATH_TO_JPG_IMGS")
path_to_class = os.getenv("PATH_TO_CSV_CLASS")

#path to numpy versions of imgs and classes

path_to_img_np = os.getenv("PATH_TO_NUMPY_IMGS")
path_to_class_np = os.getenv("PATH_TO_NUMPY_CLASS")

# 4. loading the data and column variables

image_numpy = np.load(path_to_img_np)

labels_numpy = np.load(path_to_class_np)


#           DATA CREATION
# ----------------------------------------

# 1. split the data into seperate categories

#split data into train and test
X_train, X_test, Y_train, Y_test = train_test_split(image_numpy, labels_numpy,test_size=0.2, random_state=42)

#split train to also include validation set
X_train, X_val, Y_train, Y_val = train_test_split(X_train, Y_train, test_size=0.2, random_state=42)

# 2. creating datasets using torch

X_train_tensor = torch.tensor(X_train, dtype=torch.float32).permute(0, 3, 1, 2)  # shape: (# of Examples, Height, Width, RGB)
Y_train_tensor = torch.tensor(Y_train, dtype=torch.float32)

X_val_tensor = torch.tensor(X_val, dtype=torch.float32).permute(0, 3, 1, 2)
Y_val_tensor = torch.tensor(Y_val, dtype=torch.float32)

X_test_tensor = torch.tensor(X_test, dtype=torch.float32).permute(0, 3, 1, 2)
Y_test_tensor = torch.tensor(Y_test, dtype=torch.float32)

train_dataset = TensorDataset(X_train_tensor, Y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, Y_val_tensor)
test_dataset = TensorDataset(X_test_tensor, Y_test_tensor)

# 3. creating loaders using torch

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64)
test_loader = DataLoader(test_dataset, batch_size=64)


#           IMAGE PLOTS
# ----------------------------------------

# 1. this section is optional for users

# def imshow(img):
#     npimg = img.numpy()
#     print(npimg.shape)
#     plt.imshow(npimg, cmap='gray')
#     plt.show()

# # Get a random batch of data:
# dataiter = iter(trainloader)
# images, labels = next(dataiter) # get one batch

# #plot images
# imshow(images[0][0])

#           DATA PLOTS
# ----------------------------------------

#finding class sizes
class_sizes = np.sum(labels_numpy, axis=0)

#finding image sizes
image_shapes = [img.shape for img in image_numpy]

shape_counts = Counter(image_shapes)

#first plot - bar graph for class distribution
fig, ax = plt.subplots()

classes = ['Class 1', 'Class 2', 'Class 3', 'Class 4', 'Class 5']
counts = list(class_sizes)
chart_labels = ['Class 1', 'Class 2', 'Class 3', 'Class 4', 'Class 5']
bar_colors = ['tab:red', 'tab:blue', 'tab:purple', 'tab:orange', 'tab:green']

ax.bar(classes, counts, label=chart_labels, color=bar_colors)

ax.set_ylabel('Examples')
ax.set_title('Number of examples per class')

plt.savefig("data/plots/bar_chart_classes.jpg")

#second plot - bar graph for image size

plt.figure()
plt.bar([str(shape) for shape in shape_counts.keys()], shape_counts.values())
plt.xlabel("Image Shape")
plt.ylabel("Count")
plt.title("Image Shape Distribution")
plt.savefig("data/plots/bar_chart_img_size.jpg")

#thrid plot - avg image for each class

#I sampled multiple times, and my findings about what the classes mean are in the presentation
    
samples_per_class = 1 
random_images = []

for i in range(labels_numpy.shape[1]):
    class_indices = np.where(labels_numpy[:, i] == 1)[0]
    chosen_indices = np.random.choice(class_indices, samples_per_class, replace=False)

    for j, idx in enumerate(chosen_indices):
        img = image_numpy[idx]
        random_images.append(img)

        # Plot and save
        plt.figure()
        plt.imshow(img.astype("uint8"))
        plt.title(f"Average Image for Class {i + 1}")
        plt.axis("off")
        plt.savefig(f"data/plots/avg_img_per_class_{i + 1}.jpg")
        plt.close()

#            TROUBLESHOOTING
# ----------------------------------------
# ----------------------------------------
# ----------------------------------------

#Despite our class data being very imbalanced, we would want to make sure that our classes are all accurately represented in the training loop in order for good results across all classes.

#We could sample examples by oversampling on the underrepresented classes and undersample on the overrepresented classes. 

#We could also make sure that we normalize the classes or even cut out examples from the 2 most weight classes. 

#This would make our model class dependent. However, if we do not care about how good the output looks for our underrepresented classes, then we do not have to implement this.

#Sources:

#https://www.reddit.com/r/MLQuestions/comments/qw6lgc/multiclass_classification_handling_class/

#https://stackoverflow.com/questions/67799246/weighted-random-sampler-oversample-or-undersample

#https://huggingface.co/docs/diffusers/en/using-diffusers/unconditional_image_generation