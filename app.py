"""E-Waste Plastic Sorting: upload a photo, get the predicted plastic (resin) type."""
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms

MODEL_PATH = Path(__file__).parent / "plastic_classifier.pth"
LOW_CONFIDENCE = 0.60  # below this, tell the user the result is uncertain

# General guidance only. Local recycling rules differ, so the app says so.
RECYCLING = {
    "PE": {
        "name": "Polyethylene (PE)",
        "codes": "Resin codes 2 (HDPE) and 4 (LDPE)",
        "found": "Detergent and shampoo bottles, milk jugs, carrier bags, plastic film",
        "advice": (
            "Rigid HDPE items (code 2) are widely accepted for recycling. "
            "Thin film and bags (LDPE, code 4) are often not collected from the kerb "
            "and may need a dedicated drop-off point."
        ),
        "tip": "Empty and rinse containers before recycling.",
    },
    "PET": {
        "name": "Polyethylene terephthalate (PET)",
        "codes": "Resin code 1",
        "found": "Drink bottles, food jars, clear packaging trays",
        "advice": "One of the most widely recycled plastics. Bottles and jars are commonly accepted.",
        "tip": "Empty and rinse, and keep PET separate from other plastics where possible.",
    },
    "PP": {
        "name": "Polypropylene (PP)",
        "codes": "Resin code 5",
        "found": "Food containers, bottle caps, baby bottles, storage boxes, car parts",
        "advice": "Increasingly accepted, but not by every scheme. Check with your local recycler.",
        "tip": "Clean off food residue first; contaminated plastic is often rejected.",
    },
    "PS": {
        "name": "Polystyrene (PS)",
        "codes": "Resin code 6",
        "found": "Foam packaging, disposable cups and trays, CD cases, toys",
        "advice": (
            "Rarely accepted in household recycling, and foam (EPS) is bulky and light. "
            "Look for a specialist drop-off, or reduce use where you can."
        ),
        "tip": "Keep foam packaging clean and dry if a local programme collects it.",
    },
    "PVC": {
        "name": "Polyvinyl chloride (PVC)",
        "codes": "Resin code 3",
        "found": "Pipes and fittings, cable insulation, cards, window frames, some packaging",
        "advice": (
            "Rarely recycled through household collection, and it can contaminate "
            "other plastic recycling if mixed in. Use a specialist collection point."
        ),
        "tip": "Never burn PVC: it releases harmful fumes. Keep it out of the PET and PE bins.",
    },
}


@st.cache_resource
def load_model():
    ckpt = torch.load(MODEL_PATH, map_location="cpu")
    net = models.mobilenet_v3_large(weights=None)
    net.classifier[3] = nn.Linear(net.classifier[3].in_features, len(ckpt["classes"]))
    net.load_state_dict(ckpt["model_state"])
    net.eval()
    tf = transforms.Compose([
        transforms.Resize((ckpt["img_size"], ckpt["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(ckpt["mean"], ckpt["std"]),
    ])
    return net, ckpt["classes"], tf


def prepare(file):
    """Open an upload as RGB. Phone rotation is fixed, and transparent areas go on white."""
    im = ImageOps.exif_transpose(Image.open(file))
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def predict(image):
    net, classes, tf = load_model()
    with torch.no_grad():
        probs = torch.softmax(net(tf(image).unsqueeze(0)), dim=1)[0].numpy()
    return classes, probs


st.set_page_config(page_title="Plastic Sorting AI", page_icon="♻️")
st.title("♻️ E-Waste Plastic Sorting")
st.write(
    "Upload a photo of a plastic item. The model predicts its plastic (resin) type "
    "and shows general recycling guidance."
)

if not MODEL_PATH.exists():
    st.error("Model file plastic_classifier.pth was not found next to app.py.")
    st.stop()

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    try:
        image = prepare(uploaded)
    except Exception:
        st.error("That file could not be read as an image. Please try a different photo.")
        st.stop()

    classes, probs = predict(image)
    order = np.argsort(probs)[::-1]
    top, conf = classes[order[0]], float(probs[order[0]])
    info = RECYCLING[top]

    left, right = st.columns(2)
    with left:
        st.image(image, caption="Your photo")
    with right:
        st.subheader(f"Predicted: {top}")
        st.caption(info["name"])
        st.metric("Confidence", f"{conf:.1%}")
        for i in order:
            st.progress(float(probs[i]), text=f"{classes[i]}: {probs[i]:.1%}")

    if conf < LOW_CONFIDENCE:
        st.warning(
            "The model is not very confident about this photo. Try a clearer picture "
            "with the item centred on a plain background, and check the resin code on the item."
        )

    st.markdown("### Recycling guidance")
    st.write(f"**Typical marking:** {info['codes']}")
    st.write(f"**Often found in:** {info['found']}")
    st.write(info["advice"])
    st.info(info["tip"])
    st.caption(
        "Recycling rules vary by location, so check with your local recycler. "
        "Old electronics should go to an authorised e-waste collection point, not household bins."
    )

with st.expander("About this model and its limits"):
    st.write(
        """
- **Model:** MobileNetV3-Large (transfer learning), trained with PyTorch on a small public image dataset.
- **Classes:** PE, PET, PP, PS and PVC only. Every photo is forced into one of these five, so non-plastic objects or other plastics (for example ABS) still get a prediction.
- **Test result:** about 90% accuracy on 166 held-out images (macro-F1 0.88). The test set is small, so treat this as approximate.
- **Training photos** are mostly product shots and phone photos, so results on very different photos may be worse.
- **Identifying plastic from a photo is unreliable.** If the item has a resin code, trust the code over this tool.
"""
    )
