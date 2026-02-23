# ==========================================
# ANSI-X Train BPE Tokenizer (CODING DATASET)
# ==========================================

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from tokenizer.bpe_tokenizer import AnsixBPETokenizer


print("Loading coding dataset...")

tokenizer = AnsixBPETokenizer()

tokenizer.train(["data/code_dataset.txt"])


os.makedirs("tokenizer", exist_ok=True)

tokenizer.save("tokenizer/bpe.json")


print("✅ BPE Tokenizer trained successfully")