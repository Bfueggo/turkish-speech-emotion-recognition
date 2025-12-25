import matplotlib.pyplot as plt
import json
import os

def load_losses(path):
    with open(path, "r") as f:
        logs = json.load(f)["log_history"]

    train_loss = []
    train_epoch = []

    val_loss = []
    val_epoch = []

    for l in logs:
        if "loss" in l and "epoch" in l and "eval_loss" not in l:
            train_loss.append(l["loss"])
            train_epoch.append(l["epoch"])

        if "eval_loss" in l and "epoch" in l:
            val_loss.append(l["eval_loss"])
            val_epoch.append(l["epoch"])

    return train_epoch, train_loss, val_epoch, val_loss


os.makedirs("plots", exist_ok=True)

# HuBERT
te, tl, ve, vl = load_losses("outputs/baseline_hubert_turev/trainer_state.json")
plt.figure()
plt.plot(te, tl, label="Train Loss")
plt.plot(ve, vl, label="Validation Loss")
plt.title("HuBERT Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.savefig("plots/hubert_loss.png")
plt.close()

# Wav2Vec2
te, tl, ve, vl = load_losses("outputs/baseline_wav2vec2_turev/trainer_state.json")
plt.figure()
plt.plot(te, tl, label="Train Loss")
plt.plot(ve, vl, label="Validation Loss")
plt.title("Wav2Vec2 Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.savefig("plots/wav2vec2_loss.png")
plt.close()
