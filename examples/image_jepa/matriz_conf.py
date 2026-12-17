from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

from examples.image_jepa.eval import LinearProbe
from examples.image_jepa.main import ImageSSL, ResNet18
from examples.image_jepa.seismic_dataset import build_seismic_loaders

CLASS_NAMES = [
    "dead_trace",
    "ground_roll",
    "gaussian_noise",
    "multiples",
]

REPO_ROOT = Path(__file__).resolve().parents[2]  

CKPT_PATH = (
    REPO_ROOT
    / "checkpoints/image_jepa"
    / "dev_2026-11-29_11-24/resnet_vicreg_proj_bs32_ep60_ph2048_po2048_std25.0_cov1.0_seed42"
    / "latest.pth.tar"
)

DATA_ROOT = "./data/dataset_5k"
OUT_DIR = Path("./eval_outputs")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, val_loader = build_seismic_loaders(
        data_root=DATA_ROOT,
        img_size=128,
        batch_size=32,
        num_workers=0,
    )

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

    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    linear_probe.load_state_dict(ckpt["linear_probe_state_dict"])

    model.eval()
    linear_probe.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for data, target in val_loader:
            if isinstance(data, (list, tuple)):
                data = data[0]
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            features, _ = model(data)
            logits = linear_probe(features.float())
            preds = logits.argmax(dim=1)

            y_true.extend(target.cpu().numpy().tolist())
            y_pred.extend(preds.cpu().numpy().tolist())

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)

    cm = confusion_matrix(y_true_arr, y_pred_arr)
    print("\n=== Matriz de Confusao (Contagem Absoluta) ===")
    print(cm)

    print("\n=== Relatorio por Classe ===")
    print(
        classification_report(
            y_true_arr,
            y_pred_arr,
            target_names=CLASS_NAMES,
            digits=4,
        )
    )

    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=True)
    ax.set_title("Matriz de Confusao - Validacao (Linear Probe)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "confusion_matrix_counts.png", dpi=200)
    plt.close(fig)

    cm_norm = confusion_matrix(y_true_arr, y_pred_arr, normalize="true")
    fig, ax = plt.subplots(figsize=(7, 6))
    disp_norm = ConfusionMatrixDisplay(
        confusion_matrix=cm_norm, display_labels=CLASS_NAMES
    )
    disp_norm.plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=True)
    ax.set_title("Matriz de Confusao Normalizada - Validacao")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "confusion_matrix_norm.png", dpi=200)
    plt.close(fig)

    print(f"\nGraficos salvos em: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()