from pathlib import Path
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms as T

from examples.image_jepa.eval import LinearProbe
from examples.image_jepa.main import ImageSSL, ResNet18

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]  

CKPT_PATH = (
    REPO_ROOT
    / "checkpoints/image_jepa"
    / "dev_2026-11-29_11-24/resnet_vicreg_proj_bs32_ep60_ph2048_po2048_std25.0_cov1.0_seed42"
    / "latest.pth.tar"
)

CLASS_NAMES = ["classe_0", "classe_1", "classe_2", "classe_3"]

def load_classifier(ckpt_path: Path, device: torch.device):
    backbone = ResNet18()
    model = ImageSSL(
        backbone=backbone,
        features_dim=backbone.features_dim,
        proj_hidden_dim=2048,
        proj_output_dim=2048,
    ).to(device)
    linear_probe = LinearProbe(
        feature_dim=backbone.features_dim,
        num_classes=len(CLASS_NAMES),
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    linear_probe.load_state_dict(ckpt["linear_probe_state_dict"])

    model.eval()
    linear_probe.eval()
    return model, linear_probe


def predict_image(img_path: str, model, linear_probe, device: torch.device, img_size: int = 128):
    transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    img = Image.open(img_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        features, _ = model(tensor)
        logits = linear_probe(features.float())
        probs = F.softmax(logits, dim=1).squeeze(0).cpu()
        pred_idx = int(probs.argmax().item())

    return {
        "pred_idx": pred_idx,
        "pred_name": CLASS_NAMES[pred_idx],
        "confidence": float(probs[pred_idx].item()),
        "probs": {CLASS_NAMES[i]: round(float(probs[i].item()), 4) for i in range(len(CLASS_NAMES))},
    }


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m, lp = load_classifier(CKPT_PATH, dev)

    img_path = Path("data/dataset_5k/val/images/patch_00000_c0_v02.png")
    print("Arquivo:", img_path.name)
    print("Resultado:", predict_image(str(img_path), m, lp, dev))