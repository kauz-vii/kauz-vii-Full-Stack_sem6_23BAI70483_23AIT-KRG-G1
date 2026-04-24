import os
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2
from functools import lru_cache
from model import get_model

MODEL_SAVE_PATH = "model_weights.pth"
CLASSES_FILE = "classes.txt"


def _select_device():
    """
    Select inference device.
    Force CPU inference for reliability in local/offline deployment.
    """
    return torch.device("cpu")

@lru_cache(maxsize=1)
def load_classes():
    if os.path.exists(CLASSES_FILE):
        with open(CLASSES_FILE, "r") as f:
            return [line.strip() for line in f.readlines()]
    # Fallback to defaults
    return ["Diabetic_Retinopathy", "Melanoma", "Normal", "Pneumonia"]

@lru_cache(maxsize=1)
def load_trained_model():
    classes = load_classes()
    model = get_model(num_classes=len(classes))

    device = _select_device()
    if os.path.exists(MODEL_SAVE_PATH):
        model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
        model.to(device)
        model.eval()
        return model, classes, device
    else:
        return None, classes, device

@lru_cache(maxsize=1)
def load_imagenet_validator():
    """
    Loads a lightweight MobileNetV2 pretrained on ImageNet
    to detect if the input is a valid medical/skin image.
    """
    from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
    weights = MobileNet_V2_Weights.DEFAULT
    model = mobilenet_v2(weights=weights)
    model.eval()
    return model

def has_skin_tones(image_pil):
    """
    Simple heuristic to detect skin-like colors in an image.
    Uses HSV range for human skin tones.
    """
    # Convert PIL to CV2 (BGR)
    open_cv_image = np.array(image_pil.convert('RGB'))
    open_cv_image = open_cv_image[:, :, ::-1].copy()
    hsv = cv2.cvtColor(open_cv_image, cv2.COLOR_BGR2HSV)
    
    # Define skin color range in HSV
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 150, 255], dtype=np.uint8)
    
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    skin_pixels = cv2.countNonZero(mask)
    total_pixels = hsv.shape[0] * hsv.shape[1]
    
    # If > 15% of the image has skin tones, consider it potentially skin
    return (skin_pixels / total_pixels) > 0.15

def is_medical_image(image_pil):
    """
    Checks if an image is likely medical/dermatological 
    using a general-purpose ImageNet classifier.
    Returns (is_valid, top_class_name, confidence)
    """
    model = load_imagenet_validator()
    # 🔧 PART 1, 3, 4 & 5: Fix Grayscale Mismatch
    image_pil = image_pil.convert("RGB")
    print("Image mode:", image_pil.mode)
    
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    input_tensor = preprocess(image_pil).unsqueeze(0)
    
    with torch.no_grad():
        output = model(input_tensor)
        probs = F.softmax(output, dim=1)
        top_prob, top_catid = torch.topk(probs, 1)
        
    class_id = top_catid[0].item()
    conf = top_prob.item()
    
    # We'll use a rough mapping for common non-medical categories
    # Dogs (151-268), Cats (281-285), Vehicles (407-917 range has many)
    non_medical_ranges = [(151, 268), (281, 285), (400, 900)] 
    
    is_non_medical = any(low <= class_id <= high for low, high in non_medical_ranges)
    
    # 🔧 PART 3: Fix ImageNet Validation
    # Only reject if ImageNet is VERY confident it's an unrelated object
    content_valid = True
    if conf > 0.85 and is_non_medical:
        content_valid = False
        
    # 🔧 PART 4: Add "Skin-like Image" Heuristic
    if not content_valid:
        if has_skin_tones(image_pil):
            content_valid = True # Override rejection if skin tones are present
            
    return content_valid, f"Class_{class_id}", conf

def predict_batch_images(image_list):
    """
    Predicts a list of images as a single batch for efficiency.
    """
    model, classes, device = load_trained_model()
    if model is None:
        return {"error": "Model weights not found. Please train the model first."}, []

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    batch_tensors = []
    for img in image_list:
        if isinstance(img, str):
            image = Image.open(img).convert('RGB')
        else:
            image = img.convert('RGB')
        batch_tensors.append(preprocess(image))

    # Create batch tensor [B, 3, 224, 224]
    input_batch = torch.stack(batch_tensors).to(device)

    try:
        with torch.no_grad():
            outputs = model(input_batch)
            probabilities = F.softmax(outputs, dim=1)
    except RuntimeError as err:
        # Automatic fallback if CUDA/cuDNN fails at runtime.
        err_msg = str(err).lower()
        cuda_like_error = (
            "cudnn" in err_msg
            or "cuda" in err_msg
            or "cublas" in err_msg
        )
        if device.type == "cuda" and cuda_like_error:
            model = model.to("cpu")
            input_batch = input_batch.to("cpu")
            with torch.no_grad():
                outputs = model(input_batch)
                probabilities = F.softmax(outputs, dim=1)
        else:
            return {"error": f"Inference failed: {err}"}, []

    results = []
    for i in range(len(image_list)):
        img_pil = image_list[i] if not isinstance(image_list[i], str) else Image.open(image_list[i]).convert('RGB')
        content_valid, imagenet_class, imagenet_conf = is_medical_image(img_pil)
        
        prob_vec = probabilities[i]
        top_prob, top_catid = torch.topk(prob_vec, 1)
        medical_conf = top_prob[0].item()
        
        # Calculate Entropy for OOD detection
        probs_np = prob_vec.cpu().numpy()
        entropy = -np.sum(probs_np * np.log(probs_np + 1e-9))
        
        # 🔧 UPDATED FINAL PIPELINE (PART 6)
        is_invalid = False
        
        if not content_valid:
            is_invalid = True
        elif medical_conf > 0.70:
            # 🔧 PART 5: Override Rule - ALWAYS accept if medical model is very confident
            is_invalid = False
        elif medical_conf < 0.40:
            # 🔧 PART 1: Relaxed Confidence Threshold (0.6 -> 0.4)
            is_invalid = True
        elif entropy > 3.5:
            # 🔧 PART 2: Relaxed Entropy Threshold (2.5 -> 3.5)
            is_invalid = True
            
        results.append({
            "prediction": classes[top_catid[0]],
            "confidence": medical_conf,
            "entropy": float(entropy),
            "is_invalid": is_invalid,
            "content_valid": content_valid,
            "imagenet_class": imagenet_class,
            "imagenet_conf": imagenet_conf,
            "prob_vector": probs_np,
            "all_probs": {classes[j]: float(probs_np[j]) for j in range(len(classes))}
        })
    
    return results, classes

def aggregate_predictions(batch_results, classes):
    """
    Aggregates results from multiple images by averaging probability vectors.
    """
    if not batch_results:
        return None

    # Average the probability vectors
    all_prob_vectors = [res["prob_vector"] for res in batch_results]
    avg_probs = np.mean(all_prob_vectors, axis=0)
    
    top_catid = np.argmax(avg_probs)
    prediction = classes[top_catid]
    confidence = avg_probs[top_catid]

    # Calculate agreement (how many images agreed with the final prediction)
    agreements = sum(1 for res in batch_results if res["prediction"] == prediction)
    agreement_score = agreements / len(batch_results)
    
    # Check if overall batch is invalid
    # If more than 50% of images are flagged as invalid, mark the batch as uncertain
    invalid_count = sum(1 for res in batch_results if res.get("is_invalid", False))
    is_invalid_batch = (invalid_count / len(batch_results)) >= 0.5
    
    # Track if any image failed content validation
    content_valid_batch = all(res.get("content_valid", True) for res in batch_results)

    # Collect debug info
    avg_entropy = np.mean([res.get("entropy", 0) for res in batch_results])
    first_imagenet_class = batch_results[0].get("imagenet_class", "N/A")
    first_imagenet_conf = batch_results[0].get("imagenet_conf", 0.0)

    return {
        "prediction": prediction,
        "confidence": float(confidence),
        "agreement_score": float(agreement_score),
        "is_invalid": is_invalid_batch,
        "content_valid": content_valid_batch,
        "avg_entropy": float(avg_entropy),
        "imagenet_class": first_imagenet_class,
        "imagenet_conf": float(first_imagenet_conf),
        "all_avg_probs": {classes[i]: float(avg_probs[i]) for i in range(len(classes))}
    }

def predict_image(image_path_or_pil):
    """Backward compatibility for single image"""
    results, classes = predict_batch_images([image_path_or_pil])
    if "error" in results: return results
    return results[0]

# Grad-CAM Implementation
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def __call__(self, x, class_idx=None):
        output = self.model(x)
        if class_idx is None:
            class_idx = torch.argmax(output, dim=1)
        self.model.zero_grad()
        score = output[:, class_idx].squeeze()
        score.backward()
        gradients = self.gradients.data.cpu().numpy()[0]
        activations = self.activations.data.cpu().numpy()[0]
        weights = np.mean(gradients, axis=(1, 2))
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (x.shape[-1], x.shape[-2]))
        if np.max(cam) != 0:
            cam = cam / np.max(cam)
        return cam

def generate_gradcam(image_pil):
    model, _, device = load_trained_model()
    if model is None: return None
    # 🔧 PART 1, 3, 4 & 5: Fix Grayscale Mismatch
    image_pil = image_pil.convert("RGB")
    print("Image mode:", image_pil.mode)

    target_layer = model.features[-1]
    grad_cam = GradCAM(model, target_layer)
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    input_tensor = preprocess(image_pil).unsqueeze(0).to(device)
    input_tensor.requires_grad_(True)
    try:
        cam = grad_cam(input_tensor)
    except RuntimeError as err:
        # Keep Grad-CAM usable on CPU when CUDA is unavailable/unreliable.
        err_msg = str(err).lower()
        cuda_like_error = (
            "cudnn" in err_msg
            or "cuda" in err_msg
            or "cublas" in err_msg
        )
        if device.type == "cuda" and cuda_like_error:
            model = model.to("cpu")
            grad_cam = GradCAM(model, model.features[-1])
            input_tensor = preprocess(image_pil).unsqueeze(0).to("cpu")
            input_tensor.requires_grad_(True)
            cam = grad_cam(input_tensor)
        else:
            return None
    img_np = np.array(image_pil.resize((224, 224)))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = np.float32(heatmap) / 255
    cam_img = heatmap + np.float32(img_np) / 255
    cam_img = cam_img / np.max(cam_img)
    return np.uint8(255 * cam_img)
