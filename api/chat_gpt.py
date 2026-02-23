# ==========================================
# ANSI-X Coding Assistant Chat
# ==========================================

import sys, os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import torch

from tokenizer.bpe_tokenizer import AnsixBPETokenizer
from model.gpt import AnsixGPT


tokenizer = AnsixBPETokenizer()
tokenizer.load("tokenizer/bpe.json")

vocab_size = tokenizer.tokenizer.get_vocab_size()


model = AnsixGPT(

    vocab_size,

    embed_size=256,
    heads=8,
    layers=4,
    max_length=64

)


model.load_state_dict(

    torch.load(

        "model/ansi_x_gpt.pt",

        map_location="cpu"

    )

)

model.eval()


def generate(text):

    tokens = tokenizer.encode(text)


    for _ in range(40):

        x = torch.tensor([tokens])

        out = model(x)

        logits = out[0, -1] / 0.7   # temperature

        probs = torch.softmax(logits, dim=0)

        next_token = torch.multinomial(probs, 1).item()

        tokens.append(next_token)


    return tokenizer.decode(tokens)


print("\nANSI-X Coding Assistant Ready\n")


while True:

    msg = input("You: ")

    print("ANSI-X:", generate(msg))

    print()