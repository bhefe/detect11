import fiftyone as fo
import fiftyone.zoo as foz

# Example: Download a small subset (100 samples) of the 'train' split
# for the classes "Cat" and "Dog" with bounding box detections.
dataset = foz.load_zoo_dataset(
    "open-images-v7",
    split="train",
    label_types=["detections"],
    classes=["Motorcycle"],
    max_samples=100,
    dataset_name="open-images-motorcycle" # Assign a name to avoid re-downloading
)

# The images and annotations will be downloaded to a local directory
# and loaded into a FiftyOne dataset object for exploration.
print(dataset)
