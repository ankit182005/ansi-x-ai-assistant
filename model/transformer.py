import torch
import torch.nn as nn


class AnsixTransformer(nn.Module):

    def __init__(
        self,
        vocab_size,
        embed_size=256,
        num_heads=8,
        num_layers=6,
        forward_expansion=256,
        max_length=100
    ):

        super().__init__()


        self.embedding = nn.Embedding(
            vocab_size,
            embed_size
        )


        self.position_embedding = nn.Embedding(
            max_length,
            embed_size
        )


        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_size,
            nhead=num_heads,
            dim_feedforward=forward_expansion,
            batch_first=True
        )


        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )


        self.fc_out = nn.Linear(
            embed_size,
            vocab_size
        )


        self.embed_size = embed_size


    def forward(self, x):

        batch_size, seq_length = x.shape


        positions = torch.arange(
            0,
            seq_length,
            device=x.device
        ).expand(
            batch_size,
            seq_length
        )


        out = self.embedding(x) + self.position_embedding(positions)

        out = self.transformer(out)

        out = self.fc_out(out)

        return out