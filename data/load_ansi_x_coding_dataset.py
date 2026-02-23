# ==========================================
# ANSI-X Load CodeAlpaca Dataset (FIXED)
# ==========================================

from datasets import load_dataset


print("Loading CodeAlpaca...")


dataset = load_dataset(

    "HuggingFaceH4/CodeAlpaca_20K"

)


texts = []


# Use TRAIN split

for item in dataset["train"]:

    prompt = item.get("prompt")
    completion = item.get("completion")


    if prompt:
        texts.append(prompt.lower() + " <END>")


    if completion:
        texts.append(completion.lower() + " <END>")


# Save dataset

with open(

    "data/code_dataset.txt",

    "w",

    encoding="utf-8"

) as f:

    for text in texts:

        f.write(text + "\n")


print("✅ ANSI-X coding dataset saved")

print("Total lines:", len(texts))