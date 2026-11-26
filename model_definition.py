
import torch
import torch.nn as nn


class SmallTransformer(nn.Module):

    def __init__(self, vocab_size, max_length):

        super().__init__()

        # Convert word numbers into vectors
        self.embedding = nn.Embedding(
            vocab_size, 16, padding_idx=0
        )

        # Add information about word positions
        self.position_embedding = nn.Embedding(
            max_length, 16
        )

        # Create the Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=16,
            nhead=2,
            dim_feedforward=32,
            dropout=0.1,
            batch_first=True
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=1
        )

        # Produce two output values
        self.classifier = nn.Linear(16, 2)


    def forward(self, input_ids):

        # Create word embeddings
        word_embeddings = self.embedding(input_ids)

        # Create positional information
        positions = torch.arange(
            input_ids.size(1),
            device=input_ids.device
        ).unsqueeze(0)

        position_vectors = self.position_embedding(positions)

        # Combine word and position embeddings
        embeddings = word_embeddings + position_vectors

        # Identify padding tokens
        padding_mask = (input_ids == 0)

        # Pass embeddings through the Transformer
        encoded_output = self.transformer_encoder(
            embeddings,
            src_key_padding_mask=padding_mask
        )

        # Perform masked mean pooling
        mask = (~padding_mask).unsqueeze(-1).float()

        pooled_output = (
            encoded_output * mask
        ).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

        # Produce final predictions
        output = self.classifier(pooled_output)

        return output
