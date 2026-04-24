from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import pandas as pd
from sklearn.metrics import classification_report

# -------------------------
# Load model & tokenizer
# -------------------------
model_path = "model"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)
model.to(device)
model.eval()

# Label mapping
labels = {0: "Negative", 1: "Neutral", 2: "Positive"}

# -------------------------
# Load test dataset
# -------------------------
df = pd.read_csv("test.csv")

texts = df["text"].tolist()
true_labels = df["label"].tolist()

preds = []

# -------------------------
# Prediction loop
# -------------------------
for text in texts:
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)
        pred = torch.argmax(probs).item()

    preds.append(pred)

# -------------------------
# Evaluation
# -------------------------
print("\n📊 Classification Report:\n")
print(classification_report(true_labels, preds, target_names=["Negative", "Neutral", "Positive"]))

# -------------------------
# Sample Predictions (for understanding)
# -------------------------
print("\n🔍 Sample Predictions:\n")

for i in range(5):
    print(f"Text: {texts[i]}")
    print(f"True: {labels[true_labels[i]]} | Predicted: {labels[preds[i]]}")
    print("-" * 50)

def predict(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)
        pred = torch.argmax(probs).item()

    return labels[pred]

if __name__ == "__main__":
    tests = [
        "acha hai but expected better",
        "not bad but not great",
        "thik hai bas",
        "ye product thoda mehenga hai but acha hai",
        "bekar nahi hai"
    ]

    print("\nEdge Case Testing:\n")

    for t in tests:
        print(t, "→", predict(t))    
    