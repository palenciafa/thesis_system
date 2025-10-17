import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from facenet_pytorch import MTCNN
from torchvision import transforms
from PIL import Image, ImageDraw
import time
import os
import cv2
import numpy as np


# -------------------------
# Config
# -------------------------
st.set_page_config(page_title="SynthNet Detector", layout="wide")
st.title("CNN–ViT–MLP Fusion Lab: Face Verification Against Deepfakes and AI-Generated Faces")

MODEL_PATH = "convnext_best.pth"
CLASS_NAMES = ['real', 'ai generated', 'tampered', 'deepfake']
NUM_CLASSES = len(CLASS_NAMES)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
st.write(f"Using device: **{DEVICE}**")

# -------------------------
# Model definition (exact)
# -------------------------
class SynthNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = timm.create_model('convnext_base', pretrained=False, num_classes=0)
        self.vit = timm.create_model('vit_small_patch16_224', pretrained=False, num_classes=0)
        cnn_feat_dim = self.cnn.num_features
        vit_feat_dim = self.vit.num_features
        total_feat_dim = cnn_feat_dim + vit_feat_dim

        self.classifier = nn.Sequential(
            nn.LayerNorm(total_feat_dim),
            nn.Linear(total_feat_dim, total_feat_dim // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(total_feat_dim // 2, total_feat_dim // 4),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(total_feat_dim // 4, NUM_CLASSES)
        )

    def forward(self, x):
        cnn_features = self.cnn(x)
        vit_features = self.vit(x)
        fused_features = torch.cat([cnn_features, vit_features], dim=1)
        logits = self.classifier(fused_features)
        return logits


# -------------------------
# Deterministic inference transform
# -------------------------
infer_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


# -------------------------
# Load model
# -------------------------
@st.cache_resource
def load_model_and_report(model_path: str):
    start = time.time()
    model = SynthNet().to(DEVICE)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Checkpoint not found at {model_path}")
    state = torch.load(model_path, map_location=DEVICE)
    if isinstance(state, dict) and "model_state_dict" in state:
        state_dict = state["model_state_dict"]
    else:
        state_dict = state
    missing, unexpected = None, None
    try:
        model.load_state_dict(state_dict, strict=True)
        strict_msg = "strict=True load succeeded (perfect match)."
    except Exception as e:
        try:
            missing_unexp = model.load_state_dict(state_dict, strict=False)
            if isinstance(missing_unexp, tuple) or isinstance(missing_unexp, list):
                missing, unexpected = missing_unexp
            else:
                missing = getattr(missing_unexp, "missing_keys", None)
                unexpected = getattr(missing_unexp, "unexpected_keys", None)
            strict_msg = f"strict=True failed; loaded with strict=False."
        except Exception as e2:
            raise RuntimeError(f"Failed to load state_dict: {e2}") from e2
    load_time = time.time() - start
    missing_count = len(missing) if missing is not None else 0
    unexpected_count = len(unexpected) if unexpected is not None else 0
    return model.eval(), load_time, strict_msg, missing, unexpected, missing_count, unexpected_count


with st.spinner("Loading model and weights..."):
    try:
        model, load_time, strict_msg, missing_keys, unexpected_keys, mcount, ucount = load_model_and_report(MODEL_PATH)
        st.success(f"Model loaded in {load_time:.2f}s ({strict_msg})")
        if mcount or ucount:
            st.warning(f"Missing keys: {mcount} | Unexpected keys: {ucount}")
            if mcount:
                st.write("Example missing keys:", missing_keys[:10])
            if ucount:
                st.write("Example unexpected keys:", unexpected_keys[:10])
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        raise


# -------------------------
# MTCNN init (cached)
# -------------------------
@st.cache_resource
def get_mtcnn(device):
    return MTCNN(keep_all=True, device=device)

mtcnn = get_mtcnn(DEVICE)


# -------------------------
# Prediction helper
# -------------------------
def predict_from_pil(pil_img: Image.Image, crop_face=True):
    # Convert PIL image to numpy uint8 array for MTCNN input
    img_np = np.array(pil_img).astype(np.uint8)
    boxes, probs = mtcnn.detect(img_np)
    if boxes is None or len(boxes) != 1:
        return None, None, None, boxes, None, None, None, None
    x1, y1, x2, y2 = boxes[0]
    context_margin = 0.25
    w, h = x2 - x1, y2 - y1
    x1e = max(0, int(x1 - w * context_margin))
    y1e = max(0, int(y1 - h * context_margin))
    x2e = min(pil_img.width, int(x2 + w * context_margin))
    y2e = min(pil_img.height, int(y2 + h * context_margin))
    face = pil_img.crop((x1e, y1e, x2e, y2e)) if crop_face else pil_img
    input_tensor = infer_transform(face).unsqueeze(0).to(DEVICE)
    t0 = time.time()
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = F.softmax(outputs, dim=1)[0].cpu().numpy()
    t1 = time.time()
    pred_idx = int(probs.argmax())
    confidence = float(probs[pred_idx]) * 100.0
    return CLASS_NAMES[pred_idx], confidence, (t1 - t0), boxes, probs, input_tensor, pred_idx, face


# -------------------------
# Grad-CAM++ for ConvNeXt CNN
# -------------------------
def generate_gradcam_plus_plus(cnn_model, input_tensor, target_class_idx):
    cnn_model.eval()

    gradients = []
    activations = []

    def forward_hook(module, input, output):
        activations.append(output.detach())

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    # For timm ConvNeXt, last stage is stages[-1]
    target_layer = cnn_model.stages[-1]

    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_backward_hook(backward_hook)

    output = cnn_model(input_tensor)
    if output.shape[1] <= target_class_idx:
        score = output.mean()
    else:
        score = output[:, target_class_idx].mean()

    cnn_model.zero_grad()
    score.backward(retain_graph=True)

    forward_handle.remove()
    backward_handle.remove()

    grads = gradients[0]
    acts = activations[0]

    grads_np = grads.cpu().numpy()[0]
    acts_np = acts.cpu().numpy()[0]

    weights = np.mean(grads_np, axis=(1, 2))

    cam = np.zeros(acts_np.shape[1:], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * acts_np[i, :, :]

    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (input_tensor.size(3), input_tensor.size(2)))
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)

    cam_img = np.uint8(255 * cam)
    heatmap = cv2.applyColorMap(cam_img, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    image_np = input_tensor[0].cpu().permute(1, 2, 0).numpy()
    image_np = (image_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]))
    image_np = np.clip(image_np, 0, 1)
    image_np = np.uint8(255 * image_np)

    overlayed = heatmap * 0.4 + image_np * 0.6
    overlayed = np.uint8(overlayed)

    return overlayed


# -------------------------
# Attention capture helper for ViT
# -------------------------
class AttentionCapture:
    def __init__(self, model):
        self.model = model
        self.attentions = []
        self.handles = []
        self._register_hooks()

    def _get_attn_hook(self, module, input, output):
        print(f"Hook called on module: {module.__class__.__name__} with output shape: {output.shape}")
        self.attentions.append(output.detach().cpu())

    def _register_hooks(self):
        print("Registering hooks on ViT blocks...")
        for i, block in enumerate(self.model.blocks):
            # Try to hook attn_drop if it exists
            if hasattr(block.attn, 'attn_drop'):
                print(f"Registering hook on block {i} attn.attn_drop")
                self.handles.append(block.attn.attn_drop.register_forward_hook(self._get_attn_hook))
            else:
                # Fallback: register hook on the entire attn module
                print(f"attn_drop not found in block {i}.attn, hooking whole attn module")
                self.handles.append(block.attn.register_forward_hook(self._get_attn_hook))

    def clear(self):
        self.attentions = []

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []



# -------------------------
# Attention Rollout for ViT
# -------------------------
class AttentionCapture:
    def __init__(self, model):
        self.model = model
        self.attentions = []
        self.handles = []
        self._register_hooks()

    def _get_attn_hook(self, module, input, output):
        print(f"Hook called on: {module.__class__.__name__}, output shape: {getattr(output, 'shape', 'N/A')}")
        self.attentions.append(output.detach().cpu())

    def _register_hooks(self):
        print("Registering hooks on entire attention modules of every block...")
        for i, block in enumerate(self.model.blocks):
            print(f"Registering hook on block {i} attn module")
            self.handles.append(block.attn.register_forward_hook(self._get_attn_hook))


    def clear(self):
        self.attentions = []

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []



def generate_attention_rollout(vit_model, input_tensor):
    vit_model.eval()
    attn_capture = AttentionCapture(vit_model)
    attn_capture.clear()

    _ = vit_model(input_tensor)

    if len(attn_capture.attentions) == 0:
        print("Warning: No attention outputs captured by hooks!")
        attn_capture.remove()
        return None

    print(f"Captured {len(attn_capture.attentions)} attention tensors")

    attn_tensor = torch.stack(attn_capture.attentions)  # (num_layers, batch, heads, tokens, tokens)
    attn_capture.remove()

    for i, tensor in enumerate(attn_tensor):
        print(f"Layer {i} attention tensor shape: {tensor.shape}")

    if attn_tensor.dim() == 5:
        attn_tensor = attn_tensor[:, 0]  # Select batch 0
        attn_mean = attn_tensor.mean(dim=1)  # Average heads
    else:
        print("Unexpected attention tensor shape, cannot process.")
        return None

    identity = torch.eye(attn_mean.size(-1), device=attn_mean.device, dtype=attn_mean.dtype)
    residual_attn = attn_mean + identity
    residual_attn = residual_attn / residual_attn.sum(dim=-1, keepdim=True)

    rollout = residual_attn[0]
    for i in range(1, residual_attn.size(0)):
        rollout = torch.matmul(rollout, residual_attn[i])

    mask = rollout[0, 1:]  # CLS token to patches
    num_patches = mask.size(0)
    size = int(num_patches ** 0.5)
    mask_2d = mask.reshape(size, size).numpy()

    import cv2
    heatmap = cv2.resize(mask_2d, (input_tensor.size(3), input_tensor.size(2)))
    heatmap = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    image_np = input_tensor[0].cpu().permute(1, 2, 0).numpy()
    image_np = (image_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]))
    image_np = np.clip(image_np, 0, 1)
    image_np = np.uint8(255 * image_np)

    overlayed = heatmap_color * 0.4 + image_np * 0.6
    overlayed = np.uint8(overlayed)

    return overlayed



# -------------------------
# UI Section
# -------------------------
with open("styles.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.markdown("<h1 class='title'>🧠 CNN–ViT–MLP Fusion Lab</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Face Verification Against Deepfakes and AI-Generated Faces</p>", unsafe_allow_html=True)
st.markdown("---")

st.markdown("### 📤 Upload an Image")
st.info("Upload a clear image containing **exactly one face**. The system will classify it as *Real, AI-Generated, Deepfake,* or *Tampered*.")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="🖼 Uploaded Image", use_column_width=True)

    img_np = np.array(img).astype(np.uint8)
    boxes, _ = mtcnn.detect(img_np)
    if boxes is None or len(boxes) != 1:
        st.error("❌ No face detected or multiple faces detected — prediction skipped.")
        if boxes is not None:
            st.write(f"Faces detected: **{len(boxes)}** (preview shown below)")
            preview = img.copy()
            draw = ImageDraw.Draw(preview)
            for b in boxes:
                draw.rectangle(b.tolist(), outline="red", width=3)
            st.image(preview, caption="Detected Faces (Preview)", use_column_width=True)
    else:
        st.success("✅ Exactly one face detected — ready for prediction.")

        if st.button("🔍 Run Prediction", use_container_width=True, type="primary"):
            with st.spinner("Analyzing with CNN–ViT–MLP Fusion Model..."):
                label, conf, pred_time, boxes_ret, all_probs, input_tensor, pred_idx, face = predict_from_pil(img, crop_face=True)

                if label is None:
                    st.error("Unexpected: face detection failed on second pass.")
                else:
                    st.subheader("📊 Prediction Results")
                    st.markdown(f"**Predicted Class:** {label}")
                    st.markdown(f"**Confidence Score:** {conf:.2f}%")
                    st.markdown("#### 🔢 Class Probabilities:")
                    for cls_name, p in zip(CLASS_NAMES, all_probs):
                        st.markdown(f"- **{cls_name.capitalize()}** : {p * 100:.2f}%")

                    # Cropped face preview
                    x1, y1, x2, y2 = boxes_ret[0]
                    w, h = x2 - x1, y2 - y1
                    cm = 0.25
                    x1e = max(0, int(x1 - w * cm))
                    y1e = max(0, int(y1 - h * cm))
                    x2e = min(img.width, int(x2 + w * cm))
                    y2e = min(img.height, int(y2 + h * cm))
                    face_preview = img.crop((x1e, y1e, x2e, y2e))
                    st.image(face_preview, caption="🧩 Cropped Face (Model Input)", use_column_width=False, width=224)

                    # Grad-CAM++ heatmap
                    gradcam_img = generate_gradcam_plus_plus(model.cnn, input_tensor, pred_idx)
                    st.image(gradcam_img, caption="🔥 Grad-CAM++ (ConvNeXt CNN)", use_container_width=False, width=224)

                    # Attention Rollout heatmap
                    attn_rollout_img = generate_attention_rollout(model.vit, input_tensor)
                    if attn_rollout_img is None:
                        st.warning("✨ Attention Rollout heatmap could not be generated.")
                    else:
                        st.image(attn_rollout_img, caption="✨ Attention Rollout (ViT)", use_container_width=False, width=224)
