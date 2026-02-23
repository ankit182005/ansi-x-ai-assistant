import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import torch

from tokenizer.bpe_tokenizer import AnsixBPETokenizer
from model.transformer import AnsixTransformer


# Load tokenizer

tokenizer = AnsixBPETokenizer()

tokenizer.load("tokenizer/bpe.json")


vocab_size = tokenizer.tokenizer.get_vocab_size()


# Load model

model = AnsixTransformer(vocab_size)

model.load_state_dict(

    torch.load(

        "model/ansi_x_bpe_model.pt",

        map_location="cpu"

    )

)

model.eval()


def generate(text):

    tokens = tokenizer.encode(text)


    for _ in range(20):

        input_tensor = torch.tensor([tokens])

        output = model(input_tensor)

        next_token = output[0, -1].argmax().item()

        tokens.append(next_token)


    return tokenizer.decode(tokens)


# Chat

while True:

    msg = input("You: ")

    print("ANSI-X:", generate(msg))