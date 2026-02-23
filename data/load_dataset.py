# ==========================================
# ANSI-X Load Programming Dataset (WORKING)
# ==========================================

from datasets import load_dataset


# This dataset is fully supported

dataset = load_dataset(

    "gsm8k",

    "main",

    split="train[:5000]"

)


texts = []


for item in dataset:

    question = item["question"]
    answer = item["answer"]

    texts.append(question.lower())
    texts.append(answer.lower())


# Save dataset

with open(

    "data/programming.txt",

    "w",

    encoding="utf-8"

) as f:

    for text in texts:

        f.write(text + "\n")


print("✅ Dataset saved successfully")

print("Total lines:", len(texts))