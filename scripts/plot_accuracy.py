import matplotlib.pyplot as plt
import json
import os

def load_accuracy(path):
    with open(path, "r") as f:
        logs = json.load(f)["log_history"]

    train_acc = []
    train_epoch = []

    val_acc = []
    val_epoch = []

    for l in logs:
        if "accuracy" in l and "epoch" in l and "eval_accuracy" not in l:
            train_acc.append(l["accuracy"])
            train_epoch.append(l["epoch"])

        if "eval_accuracy" in l and "epoch" in l:
            val_acc.append(l["eval_accuracy"])
            val_epoch.append(l["epoch"])

    return train_epoch, train_acc, val_epoch, val_acc


os.makedirs("plots", exist_ok=True)

# HuBERT
te, ta, ve, va = load_accuracy("outputs/baseline_hubert_turev/trainer_state.json")
plt.figure()
if len(ta) > 0:
    plt.plot(te, ta, label="Train Accuracy")
plt.plot(ve, va, label="Validation Accuracy")
plt.title("HuBERT Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.savefig("plots/hubert_accuracy.png")
plt.close()

# Wav2Vec2
te, ta, ve, va = load_accuracy("outputs/baseline_wav2vec2_turev/trainer_state.json")
plt.figure()
if len(ta) > 0:
    plt.plot(te, ta, label="Train Accuracy")
plt.plot(ve, va, label="Validation Accuracy")
plt.title("Wav2Vec2 Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.savefig("plots/wav2vec2_accuracy.png")
plt.close()
