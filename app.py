"""E-Waste Plastic Sorting: upload a photo, get the predicted plastic (resin) type."""
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms

MODEL_PATH = Path(__file__).parent / "plastic_classifier.pth"

# Status colours: (text colour, soft background)
LEVELS = {
    "good": ("#16a34a", "rgba(22,163,74,0.14)"),
    "mixed": ("#d97706", "rgba(217,119,6,0.16)"),
    "poor": ("#dc2626", "rgba(220,38,38,0.14)"),
}

# General guidance only. Local recycling rules differ, and the page says so.
RECYCLING = {
    "PE": {
        "name": "Polyethylene (PE)",
        "color": "#2563eb",
        "codes": "Resin codes 2 (HDPE) and 4 (LDPE)",
        "status": "Rigid items widely accepted, film often not",
        "level": "mixed",
        "blurb": "One of the most common plastics in the world, valued for being tough, light and moisture resistant.",
        "found": [
            "Detergent, shampoo and cosmetic bottles",
            "Milk jugs, buckets and crates",
            "Carrier bags, cling film and other thin film",
            "Many bottle caps and toys",
        ],
        "how": [
            "Empty the container and rinse out any residue.",
            "Check whether your local scheme wants caps on or off.",
            "Keep bags and film separate from rigid containers.",
            "Thin film often needs a dedicated drop-off point rather than the household bin.",
        ],
        "know": [
            "HDPE (code 2) and LDPE (code 4) look alike, and this app cannot tell them apart.",
            "Recycled HDPE is commonly made into pipes, bins and new bottles.",
        ],
    },
    "PET": {
        "name": "Polyethylene terephthalate (PET)",
        "color": "#16a34a",
        "codes": "Resin code 1",
        "status": "Widely recycled",
        "level": "good",
        "blurb": "A clear, strong, lightweight plastic best known for drink bottles.",
        "found": [
            "Water and soft drink bottles",
            "Food jars and clear trays",
            "Some clear clamshell packaging",
            "Polyester fibre in clothing, once recycled",
        ],
        "how": [
            "Empty the bottle or jar and give it a quick rinse.",
            "Check local rules on caps and labels, since they are often a different plastic.",
            "Keep it out of the PVC pile, because even a little PVC can spoil a whole PET batch.",
        ],
        "know": [
            "One of the easiest plastics to recycle, and collected almost everywhere that recycles plastic.",
            "Recycled PET becomes new bottles, packaging and polyester fibre.",
        ],
    },
    "PP": {
        "name": "Polypropylene (PP)",
        "color": "#ea580c",
        "codes": "Resin code 5",
        "status": "Accepted in many places",
        "level": "mixed",
        "blurb": "A tough, heat-resistant plastic, often used where a container needs to survive the dishwasher or microwave.",
        "found": [
            "Food tubs and takeaway containers",
            "Bottle caps and lids",
            "Baby bottles and storage boxes",
            "Car parts such as bumpers and battery cases",
        ],
        "how": [
            "Scrape out and rinse off food residue.",
            "Greasy or food-soiled PP is often rejected, so clean it first.",
            "Check your local list, because acceptance varies from place to place.",
        ],
        "know": [
            "Caps are often PP even when the bottle itself is another plastic.",
            "Recycled PP is commonly turned into storage bins, brushes and car parts.",
        ],
    },
    "PS": {
        "name": "Polystyrene (PS)",
        "color": "#7c3aed",
        "codes": "Resin code 6",
        "status": "Rarely accepted",
        "level": "poor",
        "blurb": "A light, rigid plastic that comes hard and clear (like CD cases) or puffed up as foam (like packaging and cups).",
        "found": [
            "Foam packaging and takeaway boxes",
            "Disposable cups, plates and cutlery",
            "CD and DVD cases",
            "Toys and model kits",
        ],
        "how": [
            "Keep it clean and dry.",
            "Do not crush foam into small pieces, because it crumbles into beads that are hard to collect.",
            "Look for a specialist drop-off that takes foam or rigid polystyrene.",
        ],
        "know": [
            "Foam is mostly air, so collecting and transporting it is costly, which is a big reason it is rarely accepted.",
            "Reusing packaging or avoiding foam in the first place is often the best option.",
        ],
    },
    "PVC": {
        "name": "Polyvinyl chloride (PVC)",
        "color": "#dc2626",
        "codes": "Resin code 3",
        "status": "Rarely accepted",
        "level": "poor",
        "blurb": "A durable plastic used heavily in construction and cables, and one of the hardest common plastics to recycle.",
        "found": [
            "Pipes and fittings",
            "Cable and wire insulation",
            "Bank cards and ID cards",
            "Window frames, flooring and some blister packs",
        ],
        "how": [
            "Keep it out of household recycling bins.",
            "Leftover pipes, fittings and cables can often go to construction-waste or scrap facilities.",
            "Ask your local recycler whether any specialist PVC collection exists.",
        ],
        "know": [
            "Never burn PVC. It contains chlorine and releases harmful fumes.",
            "Even a small amount mixed into PET can spoil a whole batch of recycled plastic.",
        ],
    },
}

CSS = """
<style>
.block-container {max-width: 760px; padding-top: 2rem;}
footer {visibility: hidden;}
.hero {display:flex; align-items:center; gap:18px; padding:26px 28px; border-radius:22px;
  background:linear-gradient(135deg,#0f766e 0%,#16a34a 100%); color:#fff; margin-bottom:1.3rem;
  box-shadow:0 8px 24px rgba(15,118,110,.25);}
.hero-emoji {font-size:2.8rem; line-height:1;}
.hero h1 {color:#fff !important; margin:0 !important; padding:0 !important; font-size:1.9rem !important; line-height:1.2 !important;}
.hero p {margin:.35rem 0 0 0 !important; opacity:.92; font-size:1rem; color:#fff;}
.card {border:1px solid rgba(127,127,127,.25); background:rgba(127,127,127,.07); border-radius:18px; padding:20px 22px;}
.eyebrow {font-size:.78rem; text-transform:uppercase; letter-spacing:.08em; opacity:.6; margin-bottom:.4rem;}
.chip {display:inline-block; color:#fff; font-weight:700; font-size:1.7rem; letter-spacing:.02em;
  padding:6px 20px; border-radius:999px; margin-bottom:.6rem;}
.resin-name {font-size:1.05rem; font-weight:600; margin-bottom:1rem;}
.conf-label {font-weight:600; font-size:.95rem;}
.meter {height:8px; border-radius:999px; background:rgba(127,127,127,.25); overflow:hidden; margin-top:.45rem;}
.meter-fill {height:100%; border-radius:999px;}
.note {border-left:4px solid; border-radius:10px; padding:12px 16px; margin:1.1rem 0;
  background:rgba(127,127,127,.08); font-size:.95rem;}
.pill {display:inline-block; padding:4px 12px; border-radius:999px; font-weight:600; font-size:.85rem;}
[data-testid="stImage"] img {border-radius:16px;}
[data-testid="stFileUploaderDropzone"] {border:2px dashed rgba(22,163,74,.55); border-radius:16px;
  background:rgba(22,163,74,.05);}
</style>
"""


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


def confidence_view(conf, top, second):
    """Turn a probability into a plain-language label, a colour and a gentle note."""
    if conf >= 0.85:
        return (
            "High confidence", "#16a34a",
            "The model is quite sure about this one. That is not a guarantee, "
            "so check the resin code on the item if it has one.",
        )
    if conf >= 0.65:
        return (
            "Moderate confidence", "#d97706",
            f"This looks like {top}, but {second} is also possible. "
            "A sharper photo on a plain background can help.",
        )
    return (
        "Low confidence", "#ef6c4d",
        "This one is hard to call from the photo. Try better light, a plain background "
        "and the item centred, or look for a resin code (a number inside a triangle) on the item.",
    )


def bullets(items):
    st.markdown("\n".join(f"- {item}" for item in items))


st.set_page_config(page_title="Plastic Sorting AI", page_icon="♻️")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="hero"><div class="hero-emoji">♻️</div><div>'
    "<h1>Plastic Sorting AI</h1>"
    "<p>Upload a photo of a plastic item. The model suggests its plastic type "
    "and how to recycle it.</p></div></div>",
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists():
    st.error("Model file plastic_classifier.pth was not found next to app.py.")
    st.stop()

uploaded = st.file_uploader("Drop a photo here", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    try:
        image = prepare(uploaded)
    except Exception:
        st.error("That file could not be read as an image. Please try a different photo.")
        st.stop()

    with st.spinner("Taking a close look..."):
        classes, probs = predict(image)

    order = np.argsort(probs)[::-1]
    top, second = classes[order[0]], classes[order[1]]
    conf = float(probs[order[0]])
    info = RECYCLING[top]
    label, label_color, note = confidence_view(conf, top, second)

    left, right = st.columns([1, 1.1])
    with left:
        st.image(image)
    with right:
        st.markdown(
            '<div class="card">'
            '<div class="eyebrow">Looks like</div>'
            f'<div class="chip" style="background:{info["color"]}">{top}</div>'
            f'<div class="resin-name">{info["name"]}</div>'
            f'<div class="conf-label" style="color:{label_color}">{label}</div>'
            '<div class="meter">'
            f'<div class="meter-fill" style="width:{conf * 100:.0f}%;background:{label_color}"></div>'
            "</div></div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div class="note" style="border-left-color:{label_color}">{note}</div>',
        unsafe_allow_html=True,
    )

    with st.expander("See how the model scored each option"):
        for i in order:
            st.progress(float(probs[i]), text=f"{classes[i]}: {probs[i]:.0%}")
        st.caption(
            "These scores show how sure the model is, not how likely it is to be right. "
            "In testing, some wrong predictions were made with high confidence."
        )

    st.markdown("### Recycling guide")
    fg, bg = LEVELS[info["level"]]
    st.markdown(
        f'<span class="pill" style="color:{fg};background:{bg}">{info["status"]}</span>'
        f'<span style="margin-left:10px;opacity:.75;font-size:.9rem">{info["codes"]}</span>',
        unsafe_allow_html=True,
    )
    st.write("")
    st.write(info["blurb"])

    tab1, tab2, tab3 = st.tabs(["Where it's found", "How to recycle it", "Good to know"])
    with tab1:
        bullets(info["found"])
    with tab2:
        bullets(info["how"])
    with tab3:
        bullets(info["know"])

    st.caption(
        "Recycling rules vary by location, so check with your local recycler. "
        "Old electronics should go to an authorised e-waste collection point, not household bins."
    )

with st.expander("About this model and its limits"):
    st.markdown(
        """
- **Model:** MobileNetV3-Large (transfer learning), trained with PyTorch on a small public image dataset.
- **Classes:** PE, PET, PP, PS and PVC only. Every photo is forced into one of these five, so non-plastic objects or other plastics (for example ABS) still get a prediction.
- **Test result:** about 90% accuracy on 166 held-out images (macro-F1 0.88). The test set is small, so treat this as approximate.
- **Training photos** are mostly product shots and phone photos, so results on very different photos may be worse.
- **Identifying plastic from a photo is unreliable.** If the item has a resin code, trust the code over this tool.
"""
    )
