# ==========================================
# ANSI-X GPT Decoder Model
# ==========================================

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------
# Causal Self Attention
# ------------------------------------------

class CausalSelfAttention(nn.Module):

    def __init__(self, embed_size, heads):

        super().__init__()

        self.heads = heads
        self.head_dim = embed_size // heads

        self.query = nn.Linear(embed_size, embed_size)
        self.key = nn.Linear(embed_size, embed_size)
        self.value = nn.Linear(embed_size, embed_size)

        self.fc = nn.Linear(embed_size, embed_size)


    def forward(self, x):

        B, T, C = x.shape

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        q = q.view(B, T, self.heads, self.head_dim).transpose(1,2)
        k = k.view(B, T, self.heads, self.head_dim).transpose(1,2)
        v = v.view(B, T, self.heads, self.head_dim).transpose(1,2)


        scores = (q @ k.transpose(-2,-1)) / (self.head_dim ** 0.5)


        # Causal mask

        mask = torch.tril(torch.ones(T,T)).to(x.device)

        scores = scores.masked_fill(mask==0, float("-inf"))

        attn = F.softmax(scores, dim=-1)

        out = attn @ v

        out = out.transpose(1,2).contiguous().view(B,T,C)

        return self.fc(out)


# ------------------------------------------
# Transformer Block
# ------------------------------------------

class Block(nn.Module):

    def __init__(self, embed_size, heads):

        super().__init__()

        self.attn = CausalSelfAttention(embed_size, heads)

        self.ln1 = nn.LayerNorm(embed_size)

        self.ff = nn.Sequential(

            nn.Linear(embed_size, 4*embed_size),

            nn.ReLU(),

            nn.Linear(4*embed_size, embed_size)

        )

        self.ln2 = nn.LayerNorm(embed_size)


    def forward(self, x):

        x = x + self.attn(self.ln1(x))

        x = x + self.ff(self.ln2(x))

        return x


# ------------------------------------------
# GPT Model
# ------------------------------------------

class AnsixGPT(nn.Module):

    def __init__(

        self,

        vocab_size,

        embed_size=256,

        heads=8,

        layers=6,

        max_length=128

    ):

        super().__init__()

        self.token_embedding = nn.Embedding(vocab_size, embed_size)

        self.position_embedding = nn.Embedding(max_length, embed_size)

        self.blocks = nn.Sequential(

            *[Block(embed_size, heads) for _ in range(layers)]

        )

        self.ln = nn.LayerNorm(embed_size)

        self.fc = nn.Linear(embed_size, vocab_size)


    def forward(self, x):

        B, T = x.shape

        pos = torch.arange(0,T).unsqueeze(0).to(x.device)

        x = self.token_embedding(x) + self.position_embedding(pos)

        x = self.blocks(x)

        x = self.ln(x)

        logits = self.fc(x)

        return logits