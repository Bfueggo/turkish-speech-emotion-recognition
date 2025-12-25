import os
import csv
import random

AUDIO_DIR = "data/turev/audio"
OUTPUT_DIR = "data/turev"

EMOTION_MAP = {
    "hl": "sad",
    "mt": "happy",
    "sk": "calm",
    "kz": "angry"
}

random.seed(42)

samples = []

for filename in os.listdir(AUDIO_DIR):
    if not filename.endswith(".wav"):
        continue

    parts = filename.split("_")
    if len(parts) < 3:
        continue

    emotion_code = parts[1]
    if emotion_code not in EMOTION_MAP:
        continue

    emotion = EMOTION_MAP[emotion_code]
    path = f"{AUDIO_DIR}/{filename}"


    samples.append((path, emotion))

print(f"Toplam örnek: {len(samples)}")

random.shuffle(samples)

n_total = len(samples)
n_train = int(0.7 * n_total)
n_val = int(0.15 * n_total)

train_samples = samples[:n_train]
val_samples = samples[n_train:n_train + n_val]
test_samples = samples[n_train + n_val:]

def write_csv(filename, data):
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "emotion"])
        for path, emotion in data:
            writer.writerow([path, emotion])

os.makedirs(OUTPUT_DIR, exist_ok=True)

write_csv(os.path.join(OUTPUT_DIR, "train.csv"), train_samples)
write_csv(os.path.join(OUTPUT_DIR, "validation.csv"), val_samples)
write_csv(os.path.join(OUTPUT_DIR, "test.csv"), test_samples)

print("CSV dosyaları oluşturuldu:")
print("- train.csv")
print("- validation.csv")
print("- test.csv")

#HuBERT-base model 1
#Freeze = True
#Pooling = mean
#LR = 1e-4
#Epoch = 20
#Batch size = 8
