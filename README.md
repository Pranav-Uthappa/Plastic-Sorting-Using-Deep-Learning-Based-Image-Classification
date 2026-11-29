# E-Waste Plastic Sorting Using Deep Learning-Based Image Classification

A web app that predicts the plastic (resin) type of an item from a photo and shows general recycling guidance.

- **Model:** MobileNetV3-Large, transfer learning with a frozen backbone (PyTorch)
- **Classes:** PE, PET, PP, PS, PVC
- **Data:** public Kaggle plastic image dataset, cleaned to remove duplicate and near-duplicate images across train, validation and test
- **Test result:** 89.8% accuracy, macro-F1 0.88 on 166 held-out images
- **App:** Streamlit, deployed on Streamlit Community Cloud

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit app |
| `plastic_classifier.pth` | Trained model weights and class names |
| `requirements.txt` | Python dependencies |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations

- Only five resin types. Every photo is assigned to one of them, including non-plastic items.
- Small dataset, so results on photos unlike the training images may be worse.
- Resin identification from a photo is unreliable. Trust the resin code on the item when there is one.
