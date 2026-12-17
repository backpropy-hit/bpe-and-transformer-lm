import math
import torch
import torch.nn as nn
from einops import einsum, rearrange


class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, device=None, dtype=None):
        super().__init__()
        # Named `weight` so state_dict keys match `*.weight` automatically
        self.weight = nn.Parameter(
            torch.empty((out_features, in_features), device=device, dtype=dtype)
        )
        std = math.sqrt(2.0 / (in_features + out_features))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einsum(x, self.weight, "... d_in, d_out d_in -> ... d_out")


class Embedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty((num_embeddings, embedding_dim), device=device, dtype=dtype)
        )
        nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        # Mean square across the last dimension (d_model)
        rms = torch.sqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (x_fp32 / rms) * self.weight.to(torch.float32)
        return out.to(in_dtype)


def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int | None = None, device=None, dtype=None):
        super().__init__()
        if d_ff is None:
            d_ff = int(round((8 * d_model / 3) / 64) * 64)
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Gate branch: SiLU(W1 x), Value branch: W3 x, Down-projection: W2(...)
        return self.w2(silu(self.w1(x)) * self.w3(x))
    
    
class RotaryPositionalEmbedding(nn.Module):
    def __init__(self,theta : float,d_k: int, max_seq_len: int, device=None):
        super().__init__()
        
        k = torch.arange(0, d_k, 2, device=device,dtype=torch.float32)
        inv_freq = 1.0 / (theta ** (k / d_k))
        positions = torch.arange(max_seq_len, device=device,dtype=torch.float32)
        
        angles = einsum(positions, inv_freq, "seq, half_d -> seq half_d")
        self.register_buffer("cos_cached", torch.cos(angles),persistent=False)
        self.register_buffer("sin_cached", torch.sin(angles),persistent=False)

    
    def forward(self, x: torch.Tensor, token_positions : torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        # slice cached taables -> shape (..., seq_len, d_k//2)
        cos = self.cos_cached[token_positions]
        sin = self.sin_cached[token_positions]
        
        x_fp32 = x.to(torch.float32)
        x_even = x_fp32[...,0 ::2]
        x_odd = x_fp32[..., 1::2]        
        
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos
        
        out = torch.stack([out_even, out_odd], dim=-1).flatten(-2)
        return out.to(in_dtype)
    
def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    # Subtract max for numerical stability
    max_vals = x.max(dim=dim, keepdim=True).values
    exp_x = torch.exp(x - max_vals)
    return exp_x / exp_x.sum(dim=dim, keepdim=True)

def scaled_dot_product_attention(Q: torch.Tensor, 
                                 K: torch.Tensor,
                                 V: torch.Tensor,
                                 mask: torch.Tensor | None = None,  
                                ) -> torch.Tensor:
    d_k = Q.shape[-1]
    scores = einsum(Q, K, "... q d_k, ... k d_k -> ... q k") / math.sqrt(d_k)
    if mask is not None:    
        scores = scores.masked_fill(mask == 0, float("-inf"))
    attn_weights = softmax(scores, dim=-1)
    output = einsum(attn_weights, V, "... q k, ... k d_v -> ... q d_v")
    return output


class CausalMultiHeadSelfAttention(nn.Module):
    def __init__ (
        self,
        d_model: int,
        num_heads: int,
        max_seq_len: int | None = None,
        device=None,
        dtype=None,
        theta: float | None = None
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        
        if max_seq_len is not None and theta is not None:
            self.rope = RotaryPositionalEmbedding(theta, self.d_head, max_seq_len, device=device)
        else:
            self.rope = None
            
    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        seq_len = x.shape[-2]
        
        # 1. Project and split heads: (..., seq_len, d_model) -> (..., num_heads, seq_len, d_head)
        q = rearrange(self.q_proj(x), "... seq (h d) -> ... h seq d", h=self.num_heads)
        k = rearrange(self.k_proj(x), "... seq (h d) -> ... h seq d", h=self.num_heads)
        v = rearrange(self.v_proj(x), "... seq (h d) -> ... h seq d", h=self.num_heads)

        # 2. Apply RoPE to Q and K only (never V)
        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(seq_len, device=x.device)
            # Unsqueeze head dim so token_positions broadcasts cleanly with (..., num_heads, seq_len)
            pos = token_positions.unsqueeze(-2)
            q = self.rope(q, pos)
            k = self.rope(k, pos)

        # 3. Causal mask (True = attend, False = block future tokens)
        causal_mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device))

        # 4. Scaled dot-product attention & merge heads back
        attn_out = scaled_dot_product_attention(q, k, v, mask=causal_mask)
        merged = rearrange(attn_out, "... h seq d -> ... seq (h d)")
        return self.output_proj(merged)
    
class TransformerBlock(nn.Module):
    def  __init__(self,
                  d_model: int,
                  num_heads: int,
                  d_ff: int,
                  max_seq_len: int | None = None,
                  theta: float | None = None,
                  device=None,
                  dtype=None):
        super().__init__()
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.attn = CausalMultiHeadSelfAttention(d_model, num_heads, max_seq_len = max_seq_len, device=device, dtype=dtype, theta=theta)
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model=d_model, d_ff=d_ff, device=device, dtype=dtype)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x
    
class TransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_layers: int,
        rope_theta: float,
        device=None,
        dtype=None
    ):
        super().__init__()
        
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    max_seq_len=context_length,
                    theta=rope_theta,
                    device=device,
                    dtype=dtype
                )
                for _ in range(num_layers)
            ]
        )
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)
        
    def forward(self, in_indices : torch.Tensor) -> torch.Tensor:
        x = self.token_embeddings(in_indices)
        for layer in self.layers:
            x = layer(x)
        x = self.ln_final(x)
        logits = self.lm_head(x)
        return logits