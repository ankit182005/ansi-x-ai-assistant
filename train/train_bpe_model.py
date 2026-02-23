# ==========================================
# ANSI-X GPT Training using BPE Tokenizer
# ==========================================

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import torch
import torch.nn as nn
import torch.optim as optim

from tokenizer.bpe_tokenizer import AnsixBPETokenizer
from model.transformer import AnsixTransformer


# Load dataset

texts = []

with open("data/programming.txt", encoding="utf-8") as f:

    for line in f:

        texts.append(line.strip())


# Load BPE tokenizer

tokenizer = AnsixBPETokenizer()

tokenizer.load("tokenizer/bpe.json")


vocab_size = tokenizer.tokenizer.get_vocab_size()

print("Vocab size:", vocab_size)


# Create model

model = AnsixTransformer(vocab_size)


criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(model.parameters(), lr=0.001)


# Encode data

inputs = []
targets = []

max_len = 50


PAD_ID = 0


for text in texts[:10000]:

    encoded = tokenizer.encode(text)


    if len(encoded) < 2:

        continue


    input_seq = encoded[:-1][:max_len]
    target_seq = encoded[1:][:max_len]


    input_seq += [PAD_ID] * (max_len - len(input_seq))
    target_seq += [PAD_ID] * (max_len - len(target_seq))


    inputs.append(input_seq)
    targets.append(target_seq)


inputs = torch.tensor(inputs)

targets = torch.tensor(targets)


# Training

epochs = 20


for epoch in range(epochs):

    optimizer.zero_grad()

    output = model(inputs)

    output = output.reshape(-1, vocab_size)

    targets_flat = targets.reshape(-1)

    loss = criterion(output, targets_flat)

    loss.backward()

    optimizer.step()


    print(f"Epoch {epoch}, Loss: {loss.item()}")


# Save

torch.save(

    model.state_dict(),

    "model/ansi_x_bpe_model.pt"

)

print("✅ BPE Model trained")