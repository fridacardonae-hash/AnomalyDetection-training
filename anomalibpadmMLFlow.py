from anomalib.data import Folder
from pathlib import Path
from anomalib.deploy import OpenVINOInferencer, ExportType
from anomalib.models import Padim
from anomalib.engine import Engine
from pytorch_lightning.loggers import MLFlowLogger
import mlflow.pytorch
import mlflow
import torch
from pathlib import Path


def model_training(backbone, layers, train_batch_size, eval_batch_size):
    datamodule = Folder(
        name="MCURTV1",
        root=Path.cwd()/"MCU1",
        normal_dir= r"D:/proyect/AnomalyScrews/backend/training/MCU1.1/train/good",
        abnormal_dir=r"D:/proyect/AnomalyScrews/backend/training/MCU1.1/train/defect",
        normal_split_ratio=0.2,
        #image_size=(256,256),
        train_batch_size=train_batch_size,
        eval_batch_size=eval_batch_size,
        num_workers=0
    )

    datamodule.setup()
    print("DATAMODULE READY")

    i, data = next(enumerate(datamodule.val_dataloader()))
    print("Printing keys")
    print(data.keys())
    print(data["image"].shape)

    model = Padim(
        backbone=backbone,
        layers=layers,
    )
    mlf_logger = MLFlowLogger(experiment_name="mcu1_padim", tracking_uri="sqlite:///mlflow.db")
    mlflow.pytorch.autolog()
    
    print(torch.cuda.is_available())
    print(torch.cuda.get_device_name(0))
    
    engine = Engine(accelerator="gpu", devices=1, logger=mlf_logger)

    print("Training model Padim")
    engine.fit(model=model, datamodule=datamodule, )

    print("Validating model Padim")
    engine.validate(model=model, datamodule=datamodule)
    
##############model registry enable only to version models######################
    mlflow.pytorch.log_model(pytorch_model=model, name="mcu1_padim")
##################################################################################
    print("Testing model")
    test_results=engine.test(model=model, datamodule=datamodule)

    mlflow.log_param("backbone", backbone)
    mlflow.log_metric("AUROC",test_results[0]["image_AUROC"])
    mlflow.log_param("batch_size", batch)
    print("Results", test_results)
    
    print("Exporting model")
    layers_name = "_".join(layers) 
    openvino_model_path = engine.export(
        model=model,
        export_type=ExportType.OPENVINO,
        #export_root=str(Path.cwd()),
        export_root=f"weights/{backbone}_{layers_name}_{train_batch_size}_{eval_batch_size}",
        input_size=(128, 128) ##########REMEMBER TO TAKE CARE OF THE INPUT SIZE ############# 256 
        )
    print("Model exported correctly")


#################TESTING PARAMETERS

backbones = [
    "wide_resnet50_2"
]

layers_opt = [
    ["layer2", "layer3"],

    
]

batch_sizes = [ 
    2
]

if __name__ == "__main__":
    for backbone in backbones:
        for layers in layers_opt:
            for batch in batch_sizes:
                print("=========================")
                print("Training configuration:")
                print(backbone, layers, batch)
                model_training(
                    backbone=backbone,
                    layers=layers,
                    train_batch_size=batch, 
                    eval_batch_size=batch
                )