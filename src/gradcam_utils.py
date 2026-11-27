"""
gradcam_utils.py
----------------
Grad-CAM heatmaps showing which facial regions pushed the model towards a class.
Works with ResNet-50 / ResNet-18, EfficientNet-B0 and the Xception-style network.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from model import get_target_gradcam_layer


def generate_gradcam(model, image_rgb_224: np.ndarray, input_tensor: torch.Tensor,
                     device: torch.device, target_class=None):
    """
    Args:
        model:          trained classifier.
        image_rgb_224:  un-normalised RGB face (224x224, uint8) used as the overlay base.
        input_tensor:   normalised (1, 3, 224, 224) tensor.
        target_class:   class index to explain (0 = Real, 1 = Fake).
                        None -> explain the class the model actually predicted.

    Returns:
        (overlay_rgb_uint8, cam_0_to_1, explained_class)
    """
    model.eval()
    store = {}

    target_layer = get_target_gradcam_layer(model)

    def fwd_hook(_module, _inp, output):
        store["act"] = output.detach()
        # Tensor hook instead of a module backward hook: robust to in-place ReLUs.
        output.register_hook(lambda g: store.__setitem__("grad", g.detach()))

    handle = target_layer.register_forward_hook(fwd_hook)

    # Only the input needs a gradient; parameters are left exactly as they were.
    tensor = input_tensor.to(device).clone().detach().requires_grad_(True)

    try:
        with torch.enable_grad():
            logits = model(tensor)
            cls = int(logits.argmax(dim=1).item()) if target_class is None else int(target_class)
            model.zero_grad(set_to_none=True)
            logits[0, cls].backward()
    finally:
        handle.remove()

    if "act" not in store or "grad" not in store:
        return image_rgb_224, np.zeros((224, 224), dtype=np.float32), cls

    act, grad = store["act"], store["grad"]
    weights = grad.mean(dim=(2, 3), keepdim=True)          # alpha_k
    cam = F.relu((weights * act).sum(dim=1, keepdim=True))  # (1,1,h,w)
    cam = cam.squeeze().cpu().numpy()

    rng = cam.max() - cam.min()
    cam = (cam - cam.min()) / rng if rng > 1e-8 else np.zeros_like(cam)
    cam = cv2.resize(cam.astype(np.float32), (224, 224))

    heat_bgr = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    overlay = np.clip(0.55 * image_rgb_224.astype(np.float32) + 0.45 * heat_rgb, 0, 255).astype(np.uint8)
    return overlay, cam, cls
