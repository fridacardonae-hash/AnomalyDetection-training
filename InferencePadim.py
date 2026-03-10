import matplotlib.pyplot as plt
from anomalib.data.utils import read_image
from pathlib import Path
from anomalib.deploy import OpenVINOInferencer
from anomalib.visualization import ImageVisualizer
from PIL import Image


dataset_path = Path.cwd()/"Screw1"
weights_path = Path.cwd()/"weights"

image_path = r"D:/proyect/AnomalyScrews/backend/training/Screws1/test/defect/P23_0_P2100145-10-C_SEYU25325A03269_182805.156.jpg.jpg"
#image = read_image(path=r"D:/proyect/AnomalyScrews/backend/training/Screws1/test/defect/P23_0_P2100145-10-C_SEYU25325A03269_182805.156.jpg.jpg")
#plt.imshow(image)
image = Image.open(image_path)

imr=image.resize((256,256))
openvino_model_path = weights_path/"openvino"/"model.bin"
metadata_path = weights_path/"openvino"/"metadata.json"

print("OpenVino model exits:", openvino_model_path.exists())
print("OpenVino path", openvino_model_path)
print("Metadata model exits", metadata_path.exists())
print("Metadata path", metadata_path)

inferencer = OpenVINOInferencer(
    path=openvino_model_path,
    device="CPU",
)
print("imshape",imr.size)
predictions= inferencer.predict(image=imr)

visualizer = ImageVisualizer()
output_image = visualizer.visualize(predictions)
plt.imshow(output_image)
print("imagen visualizada")