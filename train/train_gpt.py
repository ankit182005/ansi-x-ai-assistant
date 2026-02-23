# ==========================================
# ANSI-X GPT Training (CODING ASSISTANT)
# ==========================================

import sys, os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import torch
import torch.nn as nn
import torch.optim as optim

from tokenizer.bpe_tokenizer import AnsixBPETokenizer
from model.gpt import AnsixGPT


print("Loading tokenizer...")

tokenizer = AnsixBPETokenizer()
tokenizer.load("tokenizer/bpe.json")

vocab_size = tokenizer.tokenizer.get_vocab_size()

print("Vocab size:", vocab_size)


texts = open("data/code_dataset.txt", encoding="utf-8").readlines()

print("Total lines:", len(texts))


# GPT model

model = AnsixGPT(

    vocab_size,
    embed_size=256,
    heads=8,
    layers=4,
    max_length=64

)


optimizer = optim.Adam(model.parameters(), lr=0.0003)

loss_fn = nn.CrossEntropyLoss()


max_len = 64
batch_size = 8


data = []


for text in texts:

    tokens = tokenizer.encode(text)

    if len(tokens) < 2:
        continue

    inp = tokens[:-1][:max_len]
    tar = tokens[1:][:max_len]

    inp += [0]*(max_len-len(inp))
    tar += [0]*(max_len-len(tar))

    data.append((inp, tar))


print("Training samples:", len(data))


epochs = 5


for epoch in range(epochs):

    total_loss = 0

    for i in range(0, len(data), batch_size):

        batch = data[i:i+batch_size]

        inputs = torch.tensor([x[0] for x in batch])

        targets = torch.tensor([x[1] for x in batch])


        optimizer.zero_grad()

        out = model(inputs)

        loss = loss_fn(

            out.view(-1, vocab_size),

            targets.view(-1)

        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()


    print(f"Epoch {epoch} Loss {total_loss:.2f}")


os.makedirs("model", exist_ok=True)

torch.save(

    model.state_dict(),

    "model/ansi_x_gpt.pt"

)

print("✅ ANSI-X Coding Assistant Model Saved")