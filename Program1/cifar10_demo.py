from datasets import load_dataset
import matplotlib.pyplot as plt
import os

print("Loading CIFAR-10 from Hugging Face...")

# Download/load the dataset
dataset = load_dataset("uoft-cs/cifar10")

# Create the required subsets
train_data = dataset["train"].shuffle(seed=42).select(range(10000))
validation_data = dataset["train"].shuffle(seed=42).select(range(10000, 12000))
test_data = dataset["test"].select(range(2000))

print("\nDataset loaded successfully!")
print("Training images:", len(train_data))
print("Validation images:", len(validation_data))
print("Testing images:", len(test_data))

# Display sample images
class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

os.makedirs("outputs", exist_ok=True)

plt.figure(figsize=(10, 5))

for i in range(10):
    image = train_data[i]["img"]
    label = train_data[i]["label"]

    plt.subplot(2, 5, i + 1)
    plt.imshow(image)
    plt.title(class_names[label])
    plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/sample_images.png")
plt.show()

print("\nSample image graph saved in outputs/sample_images.png")
print("Experiment completed!")