import tensorflow as tf
import matplotlib.pyplot as plt

# Path to your dataset
dataset_path = r"D:\Downloads\waste_dataset"

# Load the train dataset
train_ds = tf.keras.utils.image_dataset_from_directory(
    directory=dataset_path + "/train",
    image_size=(224, 224),
    batch_size=8
)

# Show class names
print("Class names:", train_ds.class_names)

# Get one batch of images and labels
images, labels = next(iter(train_ds))

# Display first 8 images
plt.figure(figsize=(10, 10))
for i in range(8):
    plt.subplot(3, 3, i + 1)
    plt.imshow(images[i].numpy().astype("uint8"))
    plt.title(train_ds.class_names[labels[i]])
    plt.axis("off")

plt.tight_layout()
plt.show()
