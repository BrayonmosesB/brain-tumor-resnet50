import os
import pickle
import numpy as np
import torch
import torch.nn as nn
import gradio as gr

from PIL import Image
from torchvision import models, transforms

from scipy.ndimage import (
    gaussian_filter,
    binary_fill_holes,
    binary_closing,
    label as ndi_label,
    sum as ndi_sum
)

import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_PATH = "brain_tumor_model.pkl"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 70)
print("BRAIN TUMOR CLASSIFICATION - RESNET50")
print("=" * 70)
print("Using device:", DEVICE)


# ============================================================
# 2. LOAD PICKLE MODEL BUNDLE
# ============================================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Could not find {MODEL_PATH}. "
        f"Make sure brain_tumor_model.pkl is in the same "
        f"folder as app.py."
    )

print("\nLoading model bundle...")

with open(MODEL_PATH, "rb") as f:
    bundle = pickle.load(f)

print("Model bundle loaded successfully.")


# ============================================================
# 3. READ INFORMATION STORED IN PICKLE
# ============================================================

CLASS_NAMES = bundle["classes"]["names"]

NO_TUMOR_LABEL = bundle["classes"]["no_tumor_label"]

IMAGE_SIZE = bundle["preprocessing"]["image_size"]

MEAN = bundle["preprocessing"]["mean"]

STD = bundle["preprocessing"]["std"]

HEATMAP_SMOOTHING_SIGMA = (
    bundle["gradcam"]["smoothing_sigma"]
)

HEATMAP_THRESHOLD_PERCENTILE = (
    bundle["gradcam"]["threshold_percentile"]
)

HEAD_MASK_INTENSITY_THRESHOLD = (
    bundle["gradcam"]["head_mask_intensity_threshold"]
)


print("\nModel information:")
print("  Architecture:",
      bundle["model"]["architecture"])

print("  Number of classes:",
      bundle["model"]["num_classes"])

print("\nClass order:")

for index, class_name in enumerate(CLASS_NAMES):
    print(f"  {index} -> {class_name}")

print("\nPreprocessing:")
print("  Image size:", IMAGE_SIZE)
print("  Mean:", MEAN)
print("  STD:", STD)


# ============================================================
# 4. RESNET50 ARCHITECTURE
# ============================================================

class TransferLearningResNet(nn.Module):

    def __init__(
        self,
        num_classes=4,
        dropout_rate_1=0.3,
        dropout_rate_2=0.25
    ):

        super().__init__()

        # IMPORTANT:
        # Do NOT download ImageNet weights here.
        # Our trained weights are already inside the pickle.
        self.resnet = models.resnet50(
            weights=None
        )

        self.resnet.fc = nn.Sequential(

            nn.Linear(
                self.resnet.fc.in_features,
                256
            ),

            nn.ReLU(),

            nn.Dropout(
                dropout_rate_2
            ),

            nn.Linear(
                256,
                num_classes
            )
        )


    def forward(self, x):

        return self.resnet(x)


# ============================================================
# 5. RECONSTRUCT MODEL
# ============================================================

print("\nCreating ResNet50 model...")

model = TransferLearningResNet(
    num_classes=len(CLASS_NAMES)
)


# ============================================================
# 6. LOAD TRAINED WEIGHTS FROM PICKLE
# ============================================================

print("Loading trained weights...")

model.load_state_dict(
    bundle["model"]["state_dict"]
)

model = model.to(DEVICE)

model.eval()

print("Trained ResNet50 loaded successfully.")


# ============================================================
# 7. IMAGE PREPROCESSING
# ============================================================

transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        MEAN,
        STD
    )
])


# ============================================================
# 8. GRAD-CAM++ ACTIVATION STORAGE
# ============================================================

activations = {
    "value": None
}


def forward_hook(
    module,
    inputs,
    output
):
    """
    Store the feature maps from ResNet50 layer4.
    """

    activations["value"] = output


# Your original Colab code targets layer4.
target_layer = model.resnet.layer4

target_layer.register_forward_hook(
    forward_hook
)


# ============================================================
# 9. GRAD-CAM++ IMPLEMENTATION
# ============================================================

def generate_gradcam_plus_plus(
    image_tensor,
    target_class=None
):
    """
    Generate Grad-CAM++ for the selected class.

    The target layer is:
        model.resnet.layer4

    Returns:
        cam
        predicted_class_index
        probabilities
    """

    model.zero_grad(set_to_none=True)

    # --------------------------------------------------------
    # Forward pass
    # --------------------------------------------------------

    output = model(
        image_tensor
    )

    probabilities = torch.softmax(
        output,
        dim=1
    )

    predicted_class = torch.argmax(
        probabilities,
        dim=1
    ).item()


    if target_class is None:
        target_class = predicted_class


    # --------------------------------------------------------
    # Target score
    # --------------------------------------------------------

    score = output[
        0,
        target_class
    ]


    # --------------------------------------------------------
    # Get activations
    # --------------------------------------------------------

    activation = activations["value"]

    if activation is None:
        raise RuntimeError(
            "Grad-CAM++ activation was not captured."
        )


    # --------------------------------------------------------
    # First-order gradients
    #
    # create_graph=True is required because Grad-CAM++
    # uses higher-order gradient information.
    # --------------------------------------------------------

    gradients = torch.autograd.grad(
        outputs=score,
        inputs=activation,
        create_graph=True,
        retain_graph=True
    )[0]


    # --------------------------------------------------------
    # Gradient terms
    # --------------------------------------------------------

    gradients_2 = gradients ** 2

    gradients_3 = gradients ** 3


    # --------------------------------------------------------
    # Spatial dimensions
    # --------------------------------------------------------

    spatial_sum = torch.sum(
        activation * gradients_3,
        dim=(2, 3),
        keepdim=True
    )


    # --------------------------------------------------------
    # Alpha denominator
    # --------------------------------------------------------

    alpha_denominator = (
        2.0 * gradients_2
        +
        spatial_sum
    )


    # Prevent division by zero
    alpha_denominator = torch.where(
        alpha_denominator != 0.0,
        alpha_denominator,
        torch.ones_like(
            alpha_denominator
        )
    )


    # --------------------------------------------------------
    # Alpha coefficients
    # --------------------------------------------------------

    alpha = (
        gradients_2 /
        (
            alpha_denominator
            + 1e-7
        )
    )


    # --------------------------------------------------------
    # Positive gradients
    # --------------------------------------------------------

    positive_gradients = torch.relu(
        gradients
    )


    # --------------------------------------------------------
    # Grad-CAM++ weights
    # --------------------------------------------------------

    weights = torch.sum(
        alpha * positive_gradients,
        dim=(2, 3),
        keepdim=True
    )


    # --------------------------------------------------------
    # Weighted activation maps
    # --------------------------------------------------------

    cam = torch.sum(
        weights * activation,
        dim=1
    )


    # --------------------------------------------------------
    # ReLU
    # --------------------------------------------------------

    cam = torch.relu(
        cam
    )


    # --------------------------------------------------------
    # Normalize CAM
    # --------------------------------------------------------

    cam = cam[0]

    cam -= cam.min()

    if cam.max() > 0:
        cam /= cam.max()


    return (
        cam.detach().cpu().numpy(),

        predicted_class,

        probabilities
        .detach()
        .cpu()
        .numpy()[0]
    )


# ============================================================
# 10. HEAD / BRAIN REGION MASK
# ============================================================

def get_head_mask(
    original_image
):
    """
    Create a mask restricting visualization to the
    visible head/tissue region.
    """

    gray = np.array(
        original_image.convert("L"),
        dtype=np.float32
    )


    mask = (
        gray >
        HEAD_MASK_INTENSITY_THRESHOLD
    )


    # Fill internal holes
    mask = binary_fill_holes(
        mask
    )


    # Find connected components
    labeled, num_features = (
        ndi_label(mask)
    )


    if num_features > 0:

        sizes = ndi_sum(
            mask,
            labeled,
            index=range(
                1,
                num_features + 1
            )
        )


        largest_label = (
            int(np.argmax(sizes))
            + 1
        )


        mask = (
            labeled ==
            largest_label
        )


    # Smooth boundary
    mask = binary_closing(
        mask,
        structure=np.ones(
            (7, 7)
        )
    )


    return mask.astype(
        np.float32
    )


# ============================================================
# 11. REFINE GRAD-CAM++ HEATMAP
# ============================================================

def refine_heatmap(
    cam,
    predicted_idx,
    target_size,
    head_mask=None
):
    """
    Convert the small Grad-CAM++ activation map
    into a smooth full-resolution visualization.
    """

    predicted_class = (
        CLASS_NAMES[predicted_idx]
    )


    # --------------------------------------------------------
    # For no-tumor prediction
    #
    # We intentionally don't display a false tumor hotspot.
    # --------------------------------------------------------

    if predicted_class == NO_TUMOR_LABEL:

        return np.zeros(
            (
                target_size[1],
                target_size[0]
            ),
            dtype=np.float32
        )


    # --------------------------------------------------------
    # Upsample
    # --------------------------------------------------------

    cam_image = (
        Image
        .fromarray(
            np.uint8(cam * 255)
        )
        .resize(
            target_size,
            Image.Resampling.BICUBIC
        )
    )


    refined = (
        np.array(
            cam_image
        )
        .astype(np.float32)
        / 255.0
    )


    # --------------------------------------------------------
    # Smooth
    # --------------------------------------------------------

    refined = gaussian_filter(
        refined,
        sigma=HEATMAP_SMOOTHING_SIGMA
    )


    # --------------------------------------------------------
    # Threshold
    # --------------------------------------------------------

    threshold = np.percentile(
        refined,
        HEATMAP_THRESHOLD_PERCENTILE
    )


    refined = np.where(
        refined >= threshold,
        refined,
        0.0
    )


    # --------------------------------------------------------
    # Restrict to head region
    # --------------------------------------------------------

    if head_mask is not None:

        refined = (
            refined *
            head_mask
        )


    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    if refined.max() > 0:

        refined = (
            refined /
            refined.max()
        )


    return refined


# ============================================================
# 12. CREATE HEATMAP OVERLAY
# ============================================================

def overlay_gradcam(
    original_image,
    refined_heatmap,
    alpha=0.45
):
    """
    Blend the Grad-CAM++ heatmap with the original MRI.
    """

    heatmap = (
        plt.get_cmap("jet")(
            refined_heatmap
        )[:, :, :3]
    )


    original_array = (
        np.array(
            original_image
        )
        .astype(np.float32)
        / 255.0
    )


    overlay = (
        heatmap * alpha
        +
        original_array * (1 - alpha)
    )


    return np.clip(
        overlay,
        0,
        1
    )


# ============================================================
# 13. PREDICTION FUNCTION
# ============================================================

def predict_mri(image):
    """
    Main inference function used by Gradio.

    Input:
        MRI image

    Outputs:
        Prediction
        Class probabilities
        Grad-CAM++ heatmap
        MRI + Grad-CAM++ overlay
    """

    if image is None:

        return (
            "Please upload an MRI image.",
            {},
            None,
            None
        )


    # --------------------------------------------------------
    # Convert to RGB
    # --------------------------------------------------------

    original_image = (
        image.convert("RGB")
    )


    # --------------------------------------------------------
    # Preprocess
    # --------------------------------------------------------

    image_tensor = (
        transform(
            original_image
        )
        .unsqueeze(0)
        .to(DEVICE)
    )


    # --------------------------------------------------------
    # Grad-CAM++ prediction
    # --------------------------------------------------------

    cam, predicted_idx, probs = (
        generate_gradcam_plus_plus(
            image_tensor
        )
    )


    predicted_class = (
        CLASS_NAMES[predicted_idx]
    )


    confidence = (
        probs[predicted_idx]
        * 100.0
    )


    # --------------------------------------------------------
    # Head mask
    # --------------------------------------------------------

    head_mask = (
        get_head_mask(
            original_image
        )
    )


    # --------------------------------------------------------
    # Refine heatmap
    # --------------------------------------------------------

    refined = refine_heatmap(
        cam,
        predicted_idx,
        original_image.size,
        head_mask=head_mask
    )


    # --------------------------------------------------------
    # Overlay
    # --------------------------------------------------------

    overlay = overlay_gradcam(
        original_image,
        refined
    )


    # --------------------------------------------------------
    # Probability dictionary
    # --------------------------------------------------------

    probabilities = {

        name: float(prob)

        for name, prob in zip(
            CLASS_NAMES,
            probs
        )
    }


    # --------------------------------------------------------
    # Prediction text
    # --------------------------------------------------------

    prediction_text = (
        f"Prediction: "
        f"{predicted_class.upper()}\n\n"
        f"Confidence: "
        f"{confidence:.2f}%"
    )


    return (
        prediction_text,
        probabilities,
        refined,
        overlay
    )


# ============================================================
# 14. GRADIO USER INTERFACE
# ============================================================

with gr.Blocks(
    title="Brain Tumor Classification"
) as demo:

    gr.Markdown(
        """
        # 🧠 Brain Tumor Classification using ResNet50

        Upload a brain MRI image to classify it into:

        **Glioma • Meningioma • No Tumor • Pituitary**

        The application also provides **Grad-CAM++**
        visualizations for model interpretability.

        > **Important:** The prediction and heatmap are
        research/model outputs and are not a medical diagnosis.
        """
    )


    with gr.Row():

        with gr.Column():

            input_image = gr.Image(
                type="pil",
                label="Upload Brain MRI"
            )

            predict_button = gr.Button(
                "🔍 Analyze MRI",
                variant="primary"
            )


        with gr.Column():

            prediction_output = gr.Textbox(
                label="Prediction",
                lines=3
            )

            probability_output = gr.Label(
                label="Class Probabilities"
            )


    gr.Markdown(
        "## 🔬 Grad-CAM++ Visualization"
    )


    with gr.Row():

        heatmap_output = gr.Image(
            label="Grad-CAM++ Heatmap"
        )

        overlay_output = gr.Image(
            label="MRI + Grad-CAM++ Overlay"
        )


    predict_button.click(
        fn=predict_mri,
        inputs=input_image,
        outputs=[
            prediction_output,
            probability_output,
            heatmap_output,
            overlay_output
        ],
        api_name="predict"
    )


    input_image.change(
        fn=predict_mri,
        inputs=input_image,
        outputs=[
            prediction_output,
            probability_output,
            heatmap_output,
            overlay_output
        ],
        api_name="predict_on_upload"
    )


# ============================================================
# 15. LAUNCH
# ============================================================

if __name__ == "__main__":

    demo.launch()