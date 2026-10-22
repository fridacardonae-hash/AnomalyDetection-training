from pathlib import Path
import torch
import openvino as ov
import nncf
from pathlib import Path
import nncf
import openvino as ov
import torch
from torchvision import datasets, transforms
from PIL import Image

# Instantiate your uncompressed model
model = ov.Core().read_model(Path("weightscoolant1") / "wide_resnet50_2_layer2_layer3_16_16"/"weights"/"openvino"/ "model.xml")

# Provide validation part of the dataset to collect statistics needed for the compression algorithm
print("validating dataset")

#convert images to same size of model
'''val_path = (Path("dataset") /"calibration" / "cool1" / "good")
for file in os.listdir(val_path):
    image_paths=os.path.join(val_path, file)
    image = Image.open(image_paths)
    im_res = image.resize((256, 256))
    im_res.save(Path("dataset") /"calibration" / "cool1"/"good" / f"{file}")'''

val_dataset = datasets.ImageFolder((Path("dataset") /"calibration" / "cool1"), transform=transforms.Compose([transforms.ToTensor()]))
dataset_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1)

# Step 1: Initialize transformation function
def transform_fn(data_item):
    images, _ = data_item
    return images


# Step 2: Initialize NNCF Dataset
print("starting nncf dataset")
calibration_dataset = nncf.Dataset(dataset_loader, transform_fn)
# Step 3: Run the quantization pipeline
print("quantization")
quantized_model = nncf.quantize(model, calibration_dataset)

model_int8 = ov.compile_model(quantized_model)


# save the model
ov.save_model(quantized_model, "quantized_model.xml")