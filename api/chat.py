# ==========================================
# ANSI-X AI Assistant Chat (FINAL)
# ==========================================

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import torch

from model.transformer import AnsixTransformer
from tokenizer.tokenizer import AnsixTokenizer


# ==========================================
# LOAD TOKENIZER (IMPORTANT)
# ==========================================

tokenizer = AnsixTokenizer()

tokenizer.load("tokenizer/vocab.json")

vocab_size = tokenizer.vocab_size


# ==========================================
# LOAD MODEL
# ==========================================

model = AnsixTransformer(vocab_size)

model.load_state_dict(

    torch.load(

        "model/ansi_x_model.pt",

        map_location=torch.device("cpu")

    )

)

model.eval()


# ==========================================
# GENERATE RESPONSE
# ==========================================

def generate_response(input_text, max_length=10):

    tokens = tokenizer.encode(input_text)


    for _ in range(max_length):

        input_tensor = torch.tensor([tokens])

        output = model(input_tensor)

        next_token = output[0, -1].argmax().item()


        if next_token == tokenizer.word2id["<PAD>"]:

            break


        tokens.append(next_token)


    response = tokenizer.decode(tokens)

    response = response.replace("<PAD>", "")

    return response


# ==========================================
# CHAT LOOP
# ==========================================

print("\n================================")

print("✅ ANSI-X AI Assistant Ready")

print("Type 'exit' to quit")

print("================================\n")


while True:

    user_input = input("You: ")


    if user_input.lower() == "exit":

        print("\nANSI-X: Goodbye!\n")

        break


    response = generate_response(user_input)

    print("ANSI-X:", response)

    print()