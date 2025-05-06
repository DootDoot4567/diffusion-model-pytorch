import kagglehub
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from dotenv import load_dotenv
import os
from torchvision import datasets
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

# trainset = datasets.ImageFolder(root='data/train', transform=train_transform)
# testset = datasets.ImageFolder(root='data/test', transform=test_transform)

# 3. creating loaders using torch

# trainloader = torch.utils.data.DataLoader(trainset, batch_size=32,
#                                           shuffle=True)

# testloader = torch.utils.data.DataLoader(testset, batch_size=32,
#                                           shuffle=True)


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

classes = ['Claas 1', 'Class 2', 'Class 3', 'Class 4', 'Class 5']
counts = list(class_sizes)
chart_labels = ['Claas 1', 'Class 2', 'Class 3', 'Class 4', 'Class 5']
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

