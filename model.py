import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import ResNet50_Weights
import math

class ResNetFeatureExtractor(nn.Module):
    def __init__(self, freeze_backbone=True):
        super().__init__()
        base_model = models.resnet50(weights=ResNet50_Weights.DEFAULT)
        self.feature_extractor = nn.Sequential(*list(base_model.children())[:-1]) 

        if freeze_backbone:
            for param in self.feature_extractor.parameters():
                param.requires_grad = False

    def forward(self, x):
        x = self.feature_extractor(x) 
        x = x.view(x.size(0), -1)      
        return x

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_length=1000):
        super().__init__()
        self.d_model = d_model

        pe = torch.zeros(max_length, d_model)
        position = torch.arange(0, max_length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)

        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(1), :].transpose(0, 1)
        return x

class VideoTransformerClassifier(nn.Module):
    def __init__(self, input_dim, num_heads, num_layers, hidden_dim, dropout):
        super().__init__()

        self.input_projection = nn.Linear(input_dim, input_dim)

        self.pos_encoding = PositionalEncoding(input_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            activation='relu',
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.attention_pooling = nn.MultiheadAttention(
            input_dim, num_heads=4, dropout=dropout, batch_first=True
        )

        # Classifier head
        # self.classifier = nn.Sequential(
        #     nn.Linear(input_dim, 512),
        #     nn.LayerNorm(512),
        #     nn.GELU(),
        #     nn.Dropout(dropout),
        #     nn.Linear(512, 256),
        #     nn.LayerNorm(256),
        #     nn.GELU(),
        #     nn.Dropout(dropout),
        #     nn.Linear(256, 1)
        # )

        self.classifier = nn.Sequential(
        nn.Linear(input_dim, 512),
        nn.ReLU(),
        nn.Dropout(dropout * 1.5),
        nn.Linear(512, 1)
    )

        self.dropout = nn.Dropout(dropout)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)

    def create_padding_mask(self, x):
        mask = (x.sum(dim=-1) == 0) 
        return mask

    def forward(self, x):
        batch_size, seq_len, _ = x.shape

        x = self.input_projection(x)

        x = self.pos_encoding(x)
        x = self.dropout(x)

        padding_mask = self.create_padding_mask(x)

        x = self.transformer(x, src_key_padding_mask=padding_mask)

        query = x.mean(dim=1, keepdim=True)  
        attended_features, _ = self.attention_pooling(query, x, x, key_padding_mask=padding_mask)
        x = attended_features.squeeze(1)  

        x = self.classifier(x)  
        x = x.squeeze(1)        

        return x
