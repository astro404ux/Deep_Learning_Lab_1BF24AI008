from huggingface_hub import HfApi

print("=" * 55)
print("DEEP LEARNING LAB")
print("EXPERIMENT 3: HUGGING FACE HUB AND MODEL CARDS")
print("=" * 55)


api = HfApi()


model_name = "microsoft/resnet-18"

print("\n1. MODEL REPOSITORY")
print("-" * 40)

try:
    model = api.model_info(model_name)

    print("Model ID:", model.id)
    print("Model library:", model.library_name)
    print("Model tags:", model.tags[:10])

    print("\nModel card URL:")
    print(f"https://huggingface.co/{model_name}")

except Exception as error:
    print("Could not retrieve model information:", error)

# 2. Inspect a public dataset repository
dataset_name = "uoft-cs/cifar10"

print("\n2. DATASET REPOSITORY")
print("-" * 40)

try:
    dataset = api.dataset_info(dataset_name)

    print("Dataset ID:", dataset.id)
    print("Dataset tags:", dataset.tags[:10])

    print("\nDataset card URL:")
    print(f"https://huggingface.co/datasets/{dataset_name}")

except Exception as error:
    print("Could not retrieve dataset information:", error)

print("\n3. WHAT IS A MODEL CARD?")
print("-" * 40)

print("A model card is documentation for an AI model.")
print("It describes the model, intended uses, limitations,")
print("training information, datasets and evaluation results.")

print("\nExperiment completed!")