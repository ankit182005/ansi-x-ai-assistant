# ==========================================
# ANSI-X AI Assistant Training (FINAL)
# ==========================================

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import torch
import torch.nn as nn
import torch.optim as optim

from model.transformer import AnsixTransformer
from tokenizer.tokenizer import AnsixTokenizer


# ==========================================
# Training Dataset
# ==========================================

texts = [

    "react is frontend library",
    "react uses components",
    "react uses virtual dom",
    "react is javascript library",

    "spring boot is backend framework",
    "spring boot uses java",
    "spring boot builds api",
    "spring boot is powerful",

    "transformer is ai model",
    "transformer uses attention",
    "transformer is powerful",

    "ai is future",
    "ai is technology",
    "ai builds intelligent systems",

    "ansi x builds ai platform",
    "ansi x is tech academy",
    "ansi x teaches programming"

]


# ==========================================
# Tokenizer
# ==========================================

tokenizer = AnsixTokenizer()

tokenizer.build_vocab(texts)

# ✅ SAVE TOKENIZER
tokenizer.save("tokenizer/vocab.json")

vocab_size = tokenizer.vocab_size

print("Vocab Size:", vocab_size)


# ==========================================
# Model
# ==========================================

model = AnsixTransformer(vocab_size)


# ==========================================
# Loss and Optimizer
# ==========================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(model.parameters(), lr=0.001)


# ==========================================
# Prepare Data with Padding
# ==========================================

inputs = []
targets = []

max_len = 0
encoded_texts = []

for text in texts:

    encoded = tokenizer.encode(text)

    encoded_texts.append(encoded)

    max_len = max(max_len, len(encoded))


PAD_ID = tokenizer.word2id["<PAD>"]


for encoded in encoded_texts:

    input_seq = encoded[:-1]
    target_seq = encoded[1:]

    input_seq += [PAD_ID] * (max_len - len(input_seq) - 1)
    target_seq += [PAD_ID] * (max_len - len(target_seq) - 1)

    inputs.append(input_seq)
    targets.append(target_seq)


inputs = torch.tensor(inputs)
targets = torch.tensor(targets)


print("Input Shape:", inputs.shape)


# ==========================================
# Training Loop
# ==========================================

epochs = 3


for epoch in range(epochs):

    optimizer.zero_grad()

    output = model(inputs)

    output = output.reshape(-1, vocab_size)

    targets_reshaped = targets.reshape(-1)

    loss = criterion(output, targets_reshaped)

    loss.backward()

    optimizer.step()


    if epoch % 20 == 0:

        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")


# ==========================================
# SAVE MODEL
# ==========================================

torch.save(

    model.state_dict(),

    "model/ansi_x_model.pt"

)

print("\n✅ Model and Tokenizer Saved Successfully!")