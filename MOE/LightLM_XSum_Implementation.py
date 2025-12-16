"""
LightLM Implementation for XSum Dataset
Based on: https://medium.com/@bogdan.su/in-this-article-we-will-build-our-llm-which-i-called-lightlm-from-scratch-choose-the-optimal-c1e1839668db

Features:
- RoPE (Rotary Positional Embedding)
- Grouped Query Attention (GQA)
- SwiGLU activation
- RMSNorm
- Weight tying for embeddings
- MoE with load balancing
- Optimized for 12GB VRAM
"""

import os
import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from dataclasses import dataclass
from typing import Optional, Tuple
import wandb
from tqdm import tqdm
import argparse
import hashlib

# Dataset and tokenizer
from datasets import load_dataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

# ============================================================================
# 1. CONFIGURATION
# ============================================================================

@dataclass
class ModelConfig:
    # Model architecture (optimized for 12GB VRAM)
    vocab_size: int = 32100
    num_dims: int = 384          # Reduced for memory efficiency
    num_heads: int = 8           # Query heads
    num_kv_heads: int = 2        # KV heads (GQA - 4x reduction)
    num_layers: int = 8          # Reduced layers
    ffn_hidden_dims: int = 1536  # 4x hidden dims (384 * 4)
    max_seq_len: int = 512       # Maximum sequence length
    
    # MoE configuration
    use_moe: bool = True
    num_experts: int = 4         # Reduced for memory
    moe_active_experts: int = 2  # Top-k routing
    moe_aux_loss_coef: float = 0.01
    routing_strategy: str = "topk"  # "topk" or "hash"
    
    # GQA configuration
    use_gqa: bool = True         # Enable/disable Grouped Query Attention
    
    # RoPE configuration
    rope_theta: float = 10000.0
    
    # Normalization
    rmsnorm_eps: float = 1e-6
    
    # Training configuration
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    batch_size: int = 2          # Small batch for 12GB VRAM
    gradient_accumulation_steps: int = 8  # Effective batch size = 16
    num_epochs: int = 3
    warmup_steps: int = 500
    
    # Dataset configuration
    max_input_length: int = 256
    max_target_length: int = 64
    
    # Memory optimization
    use_gradient_checkpointing: bool = True
    use_mixed_precision: bool = True

# ============================================================================
# 2. ROTARY POSITIONAL EMBEDDING (RoPE)
# ============================================================================

class RotaryEmbedding(nn.Module):
    """RoPE implementation from LightLM"""
    
    def __init__(self, dim: int, max_seq_len: int = 2048, theta: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        
        # Compute inverse frequencies
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq, persistent=False)
        
    def forward(self, x: torch.Tensor, seq_dim: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor [batch, seq_len, ...]
            seq_dim: Which dimension is the sequence length
        Returns:
            cos, sin: Cosine and sine values for RoPE
        """
        seq_len = x.shape[seq_dim]
        device = x.device
        
        # Create position indices
        pos = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        
        # Compute frequencies for each position
        freqs = torch.einsum("i,j->ij", pos, self.inv_freq)  # [seq_len, dim//2]
        
        # Duplicate to match head dimension
        emb = torch.cat((freqs, freqs), dim=-1)  # [seq_len, dim]
        
        return torch.cos(emb), torch.sin(emb)

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half of the hidden dims of the input."""
    half = x.shape[-1] // 2
    first_half, second_half = x[..., :half], x[..., half:]
    return torch.cat([-second_half, first_half], dim=-1)

def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to query and key tensors."""
    q_rot = q * cos + rotate_half(q) * sin
    k_rot = k * cos + rotate_half(k) * sin
    return q_rot, k_rot

# ============================================================================
# 3. RMS NORMALIZATION
# ============================================================================

class RMSNorm(nn.Module):
    """RMS Normalization as used in modern LLMs"""
    
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute RMS
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x

# ============================================================================
# 4. GROUPED QUERY ATTENTION (GQA)
# ============================================================================

def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat key/value heads for grouped query attention"""
    batch_size, seq_len, n_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return x[:, :, :, None, :].expand(batch_size, seq_len, n_kv_heads, n_rep, head_dim).reshape(
        batch_size, seq_len, n_kv_heads * n_rep, head_dim
    )

class MultiHeadAttention(nn.Module):
    """Multi-Head Attention (standard or grouped query attention)"""
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.num_heads = config.num_heads
        self.head_dim = config.num_dims // config.num_heads
        self.use_gqa = config.use_gqa
        
        if self.use_gqa:
            # Grouped Query Attention
            self.num_kv_heads = config.num_kv_heads
            assert self.num_heads % self.num_kv_heads == 0
            self.num_rep = self.num_heads // self.num_kv_heads
            print(f"🔀 Using GQA: {self.num_heads} Q heads, {self.num_kv_heads} KV heads")
        else:
            # Standard Multi-Head Attention
            self.num_kv_heads = self.num_heads
            self.num_rep = 1
            print(f"🔀 Using standard MHA: {self.num_heads} heads")
        
        # Linear projections
        self.wq = nn.Linear(config.num_dims, config.num_dims, bias=False)
        self.wk = nn.Linear(config.num_dims, self.num_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(config.num_dims, self.num_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(config.num_dims, config.num_dims, bias=False)
        
        # Dropout
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, 
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        
        # Linear projections
        q = self.wq(x)  # [batch, seq_len, num_dims]
        k = self.wk(x)  # [batch, seq_len, num_kv_heads * head_dim]
        v = self.wv(x)  # [batch, seq_len, num_kv_heads * head_dim]
        
        # Reshape for attention
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        
        # Apply RoPE
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        
        # Repeat k,v for GQA (only if using GQA)
        if self.use_gqa and self.num_rep > 1:
            k = repeat_kv(k.transpose(1, 2), self.num_rep).transpose(1, 2)  # [batch, num_heads, seq_len, head_dim]
            v = repeat_kv(v.transpose(1, 2), self.num_rep).transpose(1, 2)  # [batch, num_heads, seq_len, head_dim]
        
        # Compute attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # Apply causal mask
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Softmax and dropout
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        out = torch.matmul(attn_weights, v)  # [batch, num_heads, seq_len, head_dim]
        
        # Reshape and project
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        return self.wo(out)

# ============================================================================
# 5. SWIGLU FEEDFORWARD
# ============================================================================

class SwiGLUFeedForward(nn.Module):
    """SwiGLU activation feedforward network"""
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.w1 = nn.Linear(config.num_dims, config.ffn_hidden_dims, bias=False)
        self.w2 = nn.Linear(config.ffn_hidden_dims, config.num_dims, bias=False)
        self.w3 = nn.Linear(config.num_dims, config.ffn_hidden_dims, bias=False)
        self.act = nn.SiLU()  # Swish activation
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.act(self.w1(x)) * self.w3(x))

# ============================================================================
# 6. MIXTURE OF EXPERTS (MoE) WITH MULTIPLE ROUTING STRATEGIES
# ============================================================================

class HashRouter(nn.Module):
    """Hash-based routing for MoE"""
    
    def __init__(self, num_experts: int, num_active_experts: int):
        super().__init__()
        self.num_experts = num_experts
        self.num_active_experts = num_active_experts
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Hash-based routing that assigns tokens to experts based on hash function
        
        Args:
            x: Input tensor [batch*seq, dim]
            
        Returns:
            expert_indices: [batch*seq, num_active_experts] - assigned expert indices
            expert_weights: [batch*seq, num_active_experts] - uniform weights
        """
        batch_seq, dim = x.shape
        device = x.device
        
        # Create hash-based expert assignment
        # Use token position and some features for deterministic but distributed routing
        token_hashes = []
        for i in range(batch_seq):
            # Simple hash based on token index and first few dimensions
            token_repr = x[i, :min(4, dim)].cpu().numpy()
            hash_input = f"{i}_{token_repr.sum():.4f}"
            hash_val = int(hashlib.md5(hash_input.encode()).hexdigest(), 16)
            token_hashes.append(hash_val)
        
        # Assign experts based on hash
        expert_indices = torch.zeros(batch_seq, self.num_active_experts, dtype=torch.long, device=device)
        expert_weights = torch.ones(batch_seq, self.num_active_experts, device=device) / self.num_active_experts
        
        for i, hash_val in enumerate(token_hashes):
            # Use hash to select experts (ensures distribution)
            base_expert = hash_val % self.num_experts
            selected_experts = [(base_expert + j) % self.num_experts for j in range(self.num_active_experts)]
            expert_indices[i] = torch.tensor(selected_experts, device=device)
        
        return expert_indices, expert_weights

class TopKRouter(nn.Module):
    """Top-K routing for MoE"""
    
    def __init__(self, num_dims: int, num_experts: int, num_active_experts: int):
        super().__init__()
        self.num_experts = num_experts
        self.num_active_experts = num_active_experts
        self.gate = nn.Linear(num_dims, num_experts, bias=False)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Top-K routing based on learned gating
        
        Args:
            x: Input tensor [batch*seq, dim]
            
        Returns:
            expert_indices: [batch*seq, num_active_experts] - top-k expert indices
            expert_weights: [batch*seq, num_active_experts] - normalized weights
        """
        # Compute routing logits
        logits = self.gate(x)  # [batch*seq, num_experts]
        
        # Top-K selection
        topk_weights, topk_indices = torch.topk(logits, self.num_active_experts, dim=-1)
        
        # Normalize weights
        topk_weights = F.softmax(topk_weights, dim=-1)
        
        return topk_indices, topk_weights

class MoEFeedForward(nn.Module):
    """MoE implementation with multiple routing strategies"""
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.num_experts = config.num_experts
        self.moe_active_experts = config.moe_active_experts
        self.moe_aux_loss_coef = config.moe_aux_loss_coef
        self.routing_strategy = config.routing_strategy
        
        # Initialize router based on strategy
        if self.routing_strategy == "topk":
            self.router = TopKRouter(config.num_dims, self.num_experts, self.moe_active_experts)
            print(f"🔀 Using Top-K routing with {self.moe_active_experts} active experts")
        elif self.routing_strategy == "hash":
            self.router = HashRouter(self.num_experts, self.moe_active_experts)
            print(f"🔀 Using Hash routing with {self.moe_active_experts} active experts")
        else:
            raise ValueError(f"Unknown routing strategy: {self.routing_strategy}")
        
        # Experts
        self.experts = nn.ModuleList([
            SwiGLUFeedForward(config) for _ in range(self.num_experts)
        ])
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, dim = x.shape
        x_flat = x.view(-1, dim)  # [batch*seq, dim]
        
        # Route through selected strategy
        expert_indices, expert_weights = self.router(x_flat)
        
        # Initialize output
        output = torch.zeros_like(x_flat)
        
        # Process through experts
        for i in range(self.moe_active_experts):
            current_expert_indices = expert_indices[:, i]
            current_expert_weights = expert_weights[:, i]
            
            for expert_id in range(self.num_experts):
                mask = (current_expert_indices == expert_id)
                if mask.sum() == 0:
                    continue
                    
                expert_input = x_flat[mask]
                expert_output = self.experts[expert_id](expert_input)
                expert_weight = current_expert_weights[mask].unsqueeze(-1)
                
                output[mask] += expert_weight * expert_output
        
        # Auxiliary loss for load balancing (only for Top-K routing)
        if self.routing_strategy == "topk":
            aux_loss = self._compute_aux_loss_topk(expert_indices, expert_weights)
        else:
            # Hash routing has inherent load balancing
            aux_loss = torch.tensor(0.0, device=x.device)
        
        return output.view(batch_size, seq_len, dim), aux_loss
    
    def _compute_aux_loss_topk(self, expert_indices: torch.Tensor, expert_weights: torch.Tensor) -> torch.Tensor:
        """Compute auxiliary loss for load balancing in Top-K routing"""
        # Count tokens per expert
        expert_counts = torch.zeros(self.num_experts, device=expert_indices.device)
        for i in range(self.num_experts):
            expert_counts[i] = (expert_indices == i).float().sum()
        
        # Normalize to get load distribution
        total_tokens = expert_indices.numel()
        expert_loads = expert_counts / total_tokens if total_tokens > 0 else expert_counts
        
        # Mean expert weight per expert
        expert_weight_means = torch.zeros(self.num_experts, device=expert_weights.device)
        for i in range(self.num_experts):
            mask = (expert_indices == i)
            if mask.sum() > 0:
                expert_weight_means[i] = expert_weights[mask].mean()
        
        # Auxiliary loss
        aux_loss = self.moe_aux_loss_coef * torch.sum(expert_loads * expert_weight_means) * self.num_experts
        return aux_loss

# ============================================================================
# 7. TRANSFORMER BLOCK
# ============================================================================

class TransformerBlock(nn.Module):
    """Transformer block with modern components"""
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        # Attention
        self.attention = MultiHeadAttention(config)
        self.attention_norm = RMSNorm(config.num_dims, config.rmsnorm_eps)
        
        # FFN or MoE
        if config.use_moe:
            self.ffn = MoEFeedForward(config)
        else:
            self.ffn = SwiGLUFeedForward(config)
        self.ffn_norm = RMSNorm(config.num_dims, config.rmsnorm_eps)
        
    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Pre-norm attention
        attn_out = self.attention(self.attention_norm(x), cos, sin, mask)
        x = x + attn_out
        
        # Pre-norm FFN
        if self.config.use_moe:
            ffn_out, aux_loss = self.ffn(self.ffn_norm(x))
        else:
            ffn_out = self.ffn(self.ffn_norm(x))
            aux_loss = torch.tensor(0.0, device=x.device)
        
        x = x + ffn_out
        return x, aux_loss

# ============================================================================
# 8. LIGHTLM MODEL
# ============================================================================

class LightLM(nn.Module):
    """LightLM: Optimized transformer for XSum summarization"""
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        # Embeddings
        self.token_embedding = nn.Embedding(config.vocab_size, config.num_dims)
        
        # RoPE
        self.rotary_emb = RotaryEmbedding(
            config.num_dims // config.num_heads, 
            config.max_seq_len, 
            config.rope_theta
        )
        
        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.num_layers)
        ])
        
        # Output
        self.norm = RMSNorm(config.num_dims, config.rmsnorm_eps)
        self.lm_head = nn.Linear(config.num_dims, config.vocab_size, bias=False)
        
        # Weight tying (share input and output embeddings)
        self.lm_head.weight = self.token_embedding.weight
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        """Initialize weights following LightLM guidelines"""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None) -> dict:
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # Embeddings
        x = self.token_embedding(input_ids)  # [batch, seq_len, num_dims]
        
        # RoPE
        cos, sin = self.rotary_emb(x, seq_dim=1)  # [seq_len, head_dim]
        
        # Causal mask for decoder-only architecture
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        mask = mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, seq_len]
        mask = (mask == 0)  # True where attention is allowed
        
        # Transformer layers
        total_aux_loss = torch.tensor(0.0, device=device)
        for layer in self.layers:
            if self.config.use_gradient_checkpointing and self.training:
                x, aux_loss = torch.utils.checkpoint.checkpoint(layer, x, cos, sin, mask, use_reentrant=False)
            else:
                x, aux_loss = layer(x, cos, sin, mask)
            total_aux_loss += aux_loss
        
        # Output
        x = self.norm(x)
        logits = self.lm_head(x)  # [batch, seq_len, vocab_size]
        
        # Loss computation
        loss = None
        if labels is not None:
            # Shift for next token prediction
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
            lm_loss = loss_fn(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            loss = lm_loss + total_aux_loss
        
        return {
            'logits': logits,
            'loss': loss,
            'aux_loss': total_aux_loss
        }

# ============================================================================
# 9. DATA PROCESSING
# ============================================================================

class XSumDataProcessor:
    """Data processor for XSum dataset"""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained("t5-small")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def load_data(self):
        """Load XSum dataset"""
        dataset = load_dataset("EdinburghNLP/xsum")
        
        # For 12GB VRAM, use smaller subsets
        train_size = min(50000, len(dataset["train"]))  # Limit training size
        val_size = min(5000, len(dataset["validation"]))
        
        self.train_dataset = dataset["train"].select(range(train_size))
        self.val_dataset = dataset["validation"].select(range(val_size))
        
        return self.train_dataset, self.val_dataset
    
    def preprocess_function(self, examples):
        """Tokenize examples for seq2seq"""
        # Add prefix for summarization
        inputs = ["summarize: " + doc for doc in examples["document"]]
        targets = examples["summary"]
        
        # Tokenize inputs
        model_inputs = self.tokenizer(
            inputs,
            max_length=self.config.max_input_length,
            truncation=True,
            padding=False
        )
        
        # Tokenize targets
        with self.tokenizer.as_target_tokenizer():
            labels = self.tokenizer(
                targets,
                max_length=self.config.max_target_length,
                truncation=True,
                padding=False
            )
        
        # Combine input and target for causal LM
        # Format: <input> <eos> <target> <eos>
        combined_sequences = []
        for i in range(len(model_inputs["input_ids"])):
            input_ids = model_inputs["input_ids"][i]
            target_ids = labels["input_ids"][i]
            
            # Create sequence: input + eos + target + eos
            combined = input_ids + [self.tokenizer.eos_token_id] + target_ids + [self.tokenizer.eos_token_id]
            combined_sequences.append(combined)
        
        return {"input_ids": combined_sequences}
    
    def get_dataloaders(self):
        """Create data loaders"""
        train_data, val_data = self.load_data()
        
        # Preprocess
        train_data = train_data.map(
            self.preprocess_function,
            batched=True,
            remove_columns=train_data.column_names
        )
        
        val_data = val_data.map(
            self.preprocess_function,
            batched=True,
            remove_columns=val_data.column_names
        )
        
        # Collate function
        def collate_fn(batch):
            input_ids = [item["input_ids"] for item in batch]
            
            # Pad sequences
            max_len = min(max(len(seq) for seq in input_ids), self.config.max_seq_len)
            
            padded_inputs = []
            labels = []
            
            for seq in input_ids:
                # Truncate if too long
                if len(seq) > max_len:
                    seq = seq[:max_len]
                
                # Pad
                padded_seq = seq + [self.tokenizer.pad_token_id] * (max_len - len(seq))
                
                # Labels are the same as inputs for causal LM (shifted internally)
                label_seq = seq + [-100] * (max_len - len(seq))
                
                padded_inputs.append(padded_seq)
                labels.append(label_seq)
            
            return {
                "input_ids": torch.tensor(padded_inputs),
                "labels": torch.tensor(labels)
            }
        
        train_loader = DataLoader(
            train_data,
            batch_size=self.config.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_data,
            batch_size=self.config.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            pin_memory=True
        )
        
        return train_loader, val_loader

# ============================================================================
# 10. TRAINER
# ============================================================================

class LightLMTrainer:
    """Trainer for LightLM"""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Model
        self.model = LightLM(config).to(self.device)
        
        # Data
        self.data_processor = XSumDataProcessor(config)
        self.train_loader, self.val_loader = self.data_processor.get_dataloaders()
        
        # Optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.95)
        )
        
        # Scheduler
        total_steps = len(self.train_loader) * config.num_epochs // config.gradient_accumulation_steps
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=config.warmup_steps,
            num_training_steps=total_steps
        )
        
        # Mixed precision
        self.scaler = torch.cuda.amp.GradScaler() if config.use_mixed_precision else None
        
        # Metrics
        self.global_step = 0
        
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"Training steps: {total_steps}")
        
    def train(self, exp_name: str = "lightlm-xsum"):
        """Training loop"""
        # Initialize wandb
        wandb.init(
            project="lightlm-xsum",
            name=exp_name,
            config=self.config.__dict__
        )
        
        self.model.train()
        
        for epoch in range(self.config.num_epochs):
            print(f"\nEpoch {epoch + 1}/{self.config.num_epochs}")
            
            epoch_loss = 0
            epoch_aux_loss = 0
            
            progress_bar = tqdm(self.train_loader, desc="Training")
            
            for batch_idx, batch in enumerate(progress_bar):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                # Forward pass with mixed precision
                if self.config.use_mixed_precision:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(**batch)
                        loss = outputs["loss"]
                else:
                    outputs = self.model(**batch)
                    loss = outputs["loss"]
                
                # Scale loss for gradient accumulation
                loss = loss / self.config.gradient_accumulation_steps
                
                # Backward pass
                if self.config.use_mixed_precision:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()
                
                # Update weights
                if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                    if self.config.use_mixed_precision:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        self.optimizer.step()
                    
                    self.scheduler.step()
                    self.optimizer.zero_grad()
                    self.global_step += 1
                
                # Metrics
                epoch_loss += outputs["loss"].item()
                epoch_aux_loss += outputs["aux_loss"].item()
                
                progress_bar.set_postfix({
                    "loss": f"{outputs['loss'].item():.4f}",
                    "aux_loss": f"{outputs['aux_loss'].item():.4f}",
                    "lr": f"{self.scheduler.get_last_lr()[0]:.2e}"
                })
                
                # Log to wandb
                if self.global_step % 100 == 0:
                    wandb.log({
                        "train/loss": outputs["loss"].item(),
                        "train/aux_loss": outputs["aux_loss"].item(),
                        "train/learning_rate": self.scheduler.get_last_lr()[0],
                        "train/global_step": self.global_step
                    })
                
                # Memory cleanup
                if batch_idx % 50 == 0:
                    torch.cuda.empty_cache()
            
            # Epoch summary
            avg_loss = epoch_loss / len(self.train_loader)
            avg_aux_loss = epoch_aux_loss / len(self.train_loader)
            
            print(f"Epoch {epoch + 1} - Loss: {avg_loss:.4f}, Aux Loss: {avg_aux_loss:.4f}")
            
            wandb.log({
                "epoch": epoch + 1,
                "train/epoch_loss": avg_loss,
                "train/epoch_aux_loss": avg_aux_loss
            })
            
            # Save checkpoint
            self.save_checkpoint(f"epoch_{epoch + 1}")
        
        wandb.finish()
        print("Training completed!")
    
    def save_checkpoint(self, name: str):
        """Save model checkpoint"""
        checkpoint_dir = f"./checkpoints/{name}"
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Save model
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'global_step': self.global_step,
            'config': self.config
        }, f"{checkpoint_dir}/checkpoint.pt")
        
        print(f"Checkpoint saved: {checkpoint_dir}")

# ============================================================================
# 11. MAIN EXECUTION
# ============================================================================

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="LightLM Training with Multiple Routing Strategies")
    
    # Routing strategy
    parser.add_argument("--routing", choices=["topk", "hash"], default="topk",
                       help="Routing strategy: 'topk' for learned top-k routing, 'hash' for hash-based routing")
    
    # GQA configuration
    parser.add_argument("--use-gqa", action="store_true", default=True,
                       help="Use Grouped Query Attention (default: True)")
    parser.add_argument("--no-gqa", dest="use_gqa", action="store_false",
                       help="Disable Grouped Query Attention")
    
    # Model configuration
    parser.add_argument("--num-experts", type=int, default=4,
                       help="Number of experts in MoE layers")
    parser.add_argument("--active-experts", type=int, default=2,
                       help="Number of active experts per token")
    parser.add_argument("--num-heads", type=int, default=8,
                       help="Number of attention heads")
    parser.add_argument("--num-kv-heads", type=int, default=2,
                       help="Number of key-value heads for GQA")
    parser.add_argument("--num-layers", type=int, default=8,
                       help="Number of transformer layers")
    parser.add_argument("--num-dims", type=int, default=384,
                       help="Model dimension")
    
    # Training configuration
    parser.add_argument("--batch-size", type=int, default=2,
                       help="Training batch size")
    parser.add_argument("--learning-rate", type=float, default=3e-4,
                       help="Learning rate")
    parser.add_argument("--num-epochs", type=int, default=3,
                       help="Number of training epochs")
    
    # MoE configuration
    parser.add_argument("--disable-moe", action="store_true",
                       help="Disable MoE and use standard FFN")
    parser.add_argument("--aux-loss-coef", type=float, default=0.01,
                       help="Auxiliary loss coefficient for load balancing")
    
    # Optimization
    parser.add_argument("--no-mixed-precision", action="store_true",
                       help="Disable mixed precision training")
    parser.add_argument("--no-gradient-checkpointing", action="store_true",
                       help="Disable gradient checkpointing")
    
    # Experiment name
    parser.add_argument("--exp-name", type=str, default="",
                       help="Experiment name for logging")
    
    return parser.parse_args()

def main():
    """Main training function with configurable routing strategies"""
    args = parse_args()
    
    print("=" * 60)
    print("🚀 LightLM Training for XSum Summarization")
    print("=" * 60)
    
    # Configuration
    config = ModelConfig()
    
    # Apply command line arguments
    config.routing_strategy = args.routing
    config.use_gqa = args.use_gqa
    config.num_experts = args.num_experts
    config.moe_active_experts = args.active_experts
    config.num_heads = args.num_heads
    config.num_kv_heads = args.num_kv_heads
    config.num_layers = args.num_layers
    config.num_dims = args.num_dims
    config.batch_size = args.batch_size
    config.learning_rate = args.learning_rate
    config.num_epochs = args.num_epochs
    config.use_moe = not args.disable_moe
    config.moe_aux_loss_coef = args.aux_loss_coef
    config.use_mixed_precision = not args.no_mixed_precision
    config.use_gradient_checkpointing = not args.no_gradient_checkpointing
    
    # Update FFN hidden dims based on model dimension
    config.ffn_hidden_dims = config.num_dims * 4
    
    # Print configuration
    print(f"🔧 Model Configuration:")
    print(f"  - Architecture: {config.num_layers} layers, {config.num_dims} dims")
    print(f"  - Attention: {'GQA' if config.use_gqa else 'MHA'} - {config.num_heads} Q heads" + 
          (f", {config.num_kv_heads} KV heads" if config.use_gqa else ""))
    print(f"  - MoE: {'Enabled' if config.use_moe else 'Disabled'}")
    if config.use_moe:
        print(f"    - Routing: {config.routing_strategy.upper()}")
        print(f"    - Experts: {config.num_experts} total, {config.moe_active_experts} active")
    print(f"  - Training: batch_size={config.batch_size}, lr={config.learning_rate}")
    print(f"  - Optimization: mixed_precision={config.use_mixed_precision}, gradient_checkpointing={config.use_gradient_checkpointing}")
    
    # Experiment name for logging
    exp_name = args.exp_name or f"lightlm_{config.routing_strategy}_{'gqa' if config.use_gqa else 'mha'}_experts{config.num_experts}"
    
    # Memory info
    if torch.cuda.is_available():
        print(f"🖥️ GPU: {torch.cuda.get_device_name()}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
    
    print("=" * 60)
    
    # Training
    trainer = LightLMTrainer(config)
    trainer.train(exp_name)

if __name__ == "__main__":
    main()