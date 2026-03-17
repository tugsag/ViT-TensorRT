import torch
import torch.nn as nn




class PatchEmbedding(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_channels=3, embed_dim=64):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2

        self.patch_embed = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches + 1, embed_dim))

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)                     # (B, D, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)            # (B, N, D)
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, D)
        x = torch.cat((cls_tokens, x), dim=1)       # (B, N+1, D) Concatinate CLS token at the beginning
        x = x + self.pos_embed                      # Positional encoding
        return x # (B, N+1, D)


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim=64, num_heads=8):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        assert (
            self.head_dim * num_heads == embed_dim
        ), "embed_dim must be divisible by num_heads"

        self.qkv_proj = nn.Linear(embed_dim, embed_dim * 3)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, return_attention=False): # takes in embeddings of shpape (B, N + 1, D)
        B, N, D = x.shape # (B, N+1, D)
        qkv = self.qkv_proj(x)                                     # (B, N+1, 3*D)
        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim)  # (B, N+1, 3, H, D/H)
        qkv = qkv.permute(2, 0, 3, 1, 4)                           # (3, B, H, N+1, D/H)
        q, k, v = qkv[0], qkv[1], qkv[2]                           # Split Q, K, V

        attn_scores = torch.einsum("bhnd,bhmd->bhnm", q / (self.head_dim ** 0.5), k) # (B, H, N+1, N+1)
        attn_weights = torch.softmax(attn_scores, dim=-1) # (B, H, N+1, N+1)
        attn_output = torch.einsum("bhnm,bhmd->bhnd", attn_weights, v) # (B, H, N+1, D/H)
        attn_output = attn_output.transpose(1, 2).reshape(B, N, D)  # (B, H, N+1, D/H) --> (B, N+1, H, D/H) --> (B, N+1, D)
        
        if return_attention:
            return self.out_proj(attn_output), attn_weights

        return self.out_proj(attn_output)


class Encoder(nn.Module):  
    def __init__(self, embed_dim=64):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim) # Normalization layer for attn
        self.norm2 = nn.LayerNorm(embed_dim) # Normalization layer for lin

        self.attn = MultiHeadAttention(embed_dim=embed_dim)
        
        self.lin = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))   # (B, N+1, D)
        x = x + self.lin(self.norm2(x))   # (B, N+1, D)
        return x


class ViT(nn.Module):  
    def __init__(self, num_classes=10, 
                 block_num=6, 
                 img_size=32, 
                 patch_size=4, 
                 in_channels=3, 
                 embed_dim=64):
        super().__init__()

        self.embedding = PatchEmbedding(img_size,
                                      patch_size,
                                      in_channels, 
                                      embed_dim)
        self.encoder_layers = nn.ModuleList([  
            Encoder(embed_dim) for _ in range(block_num)
        ])
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.embedding(x)  # (B, N+1, D)
        for encoder in self.encoder_layers:
            x = encoder(x)
        cls_token = x[:, 0]  # Extract CLS token
        return self.classifier(cls_token)  # (B, num_classes)