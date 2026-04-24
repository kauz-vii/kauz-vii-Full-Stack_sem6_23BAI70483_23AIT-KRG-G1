import torch
import torch.nn as nn
from torchvision import models

def get_model(num_classes=4):
    """
    Loads pretrained EfficientNet-B0 and modifies the final layer
    for the specified number of classes.
    """
    # Load pretrained EfficientNet-B0
    # Using older torchvision format for broader compatibility, but works in new ones too
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    
    # Freeze earlier layers to speed up training and prevent overfitting on small datasets
    for param in model.parameters():
        param.requires_grad = False
        
    # Modify the final classification layer (classifier)
    # EfficientNet-B0 classifier is a Sequential block with Dropout and Linear
    in_features = model.classifier[1].in_features
    
    # Replace the classification layer
    model.classifier[1] = nn.Linear(in_features, num_classes)
    
    return model

if __name__ == "__main__":
    # Test model initialization
    model = get_model(num_classes=4)
    print("Model initialized successfully.")
    print(model.classifier)
