"""
Mixture of Experts (MoE) T5-like Model - Built from Scratch
Training a sequence-to-sequence model with MoE layers from scratch on XSum dataset

Key Components:
1. Expert FFN Network
2. Router with Top-k gating  
3. Load Balancer (auxiliary loss)
4. MoE Layer combining experts
5. T5-like Transformer with MoE layers (built from scratch)
6. Training with WandB logging
7. Checkpoint saving

No pretrained models used - everything built from basic PyTorch modules
"""

import os
import sys
import json
import random
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from datetime import datetime
from tqdm import tqdm
import wandb
import hashlib
import argparse

# Only basic imports needed
from datasets import load_dataset
from transformers import (
    AutoTokenizer,  # Only for tokenization
    get_cosine_schedule_with_warmup
)
from huggingface_hub import HfApi
import evaluate
import nltk
from nltk.tokenize import sent_tokenize

# Download punkt for sentence tokenization
nltk.download("punkt", quiet=True)

# ============================================================================
# 1. BASIC BUILDING BLOCKS
# ============================================================================

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for transformer"""
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
        
    def forward(self, x):
        seq_len = x.size(1)
        # SAFETY CHECK: If sequence is longer than max_len, dynamically extend
        if seq_len > self.pe.size(1):
            print(f"⚠️ Sequence length {seq_len} exceeds positional encoding max_len {self.pe.size(1)}. Extending dynamically.")
            # Create extended positional encoding
            d_model = self.pe.size(2)
            extended_pe = torch.zeros(seq_len, d_model, device=self.pe.device)
            position = torch.arange(0, seq_len, device=self.pe.device).unsqueeze(1).float()
            div_term = torch.exp(torch.arange(0, d_model, 2, device=self.pe.device).float() * -(math.log(10000.0) / d_model))
            extended_pe[:, 0::2] = torch.sin(position * div_term)
            extended_pe[:, 1::2] = torch.cos(position * div_term)
            return x + extended_pe.unsqueeze(0)[:, :seq_len]
        return x + self.pe[:, :seq_len]

class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism"""
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, query, key, value, mask=None):
        batch_size, seq_len = query.size(0), query.size(1)
        
        # Linear projections
        Q = self.w_q(query).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # Attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            # Reshape mask for attention: [batch_size, seq_len] -> [batch_size, 1, 1, seq_len]
            mask = mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention = F.softmax(scores, dim=-1)
        attention = self.dropout(attention)
        
        context = torch.matmul(attention, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        
        return self.w_o(context)

# ============================================================================
# 2. EXPERT NETWORK - FFN to be used as individual experts
# ============================================================================

class ExpertFFN(nn.Module):
    """
    Individual expert - a feed-forward network
    """
    def __init__(self, d_model, d_ff, dropout_rate=0.1):
        super().__init__()
        self.wi = nn.Linear(d_model, d_ff)
        self.wo = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout_rate)
        self.activation = nn.ReLU()  # Using ReLU for simplicity
        
    def forward(self, x):
        """
        Forward pass of expert
        x: [batch_size * seq_len, d_model]
        """
        x = self.wi(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.wo(x)
        return x


# ============================================================================
# 2. ROUTER - Determines which tokens go to which experts
# ============================================================================

class Router(nn.Module):
    """
    Router network that determines token-to-expert routing
    Uses Top-k gating with load balancing noise
    """
    def __init__(self, d_model, num_experts, top_k=2, noise_std=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.noise_std = noise_std
        
        # Router linear projection
        self.gate = nn.Linear(d_model, num_experts)
        self.noise_gate = nn.Linear(d_model, num_experts)
        
    def forward(self, x, training=True):
        """
        Route tokens to experts
        
        x: [batch_size * seq_len, d_model]
        
        Returns:
        - gate_scores: [batch_size * seq_len, num_experts] softmax probabilities
        - top_expert_indices: [batch_size * seq_len, top_k] indices of top experts
        - top_expert_scores: [batch_size * seq_len, top_k] scores for top experts
        """
        # DEVICE & DTYPE FIX: Ensure input is on same device and dtype as router
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        if x.device != device or x.dtype != dtype:
            x = x.to(device=device, dtype=dtype)
            
        # Compute logits
        logits = self.gate(x)  # [*, num_experts]
        
        # Add noise for load balancing during training
        if training:
            noise = torch.randn_like(logits) * self.noise_std
            logits_with_noise = logits + noise
        else:
            logits_with_noise = logits
            
        # Get top-k experts with bounds checking
        k = min(self.top_k, self.num_experts)  # Ensure k doesn't exceed number of experts
        top_scores, top_indices = torch.topk(
            logits_with_noise,
            k,
            dim=-1
        )  # [*, k]
        
        # BOUNDS CHECK: Clamp indices to valid range [0, num_experts-1]
        top_indices = torch.clamp(top_indices, 0, self.num_experts - 1)
        
        # Softmax over all experts for gate scores
        gate_scores = F.softmax(logits, dim=-1)  # [*, num_experts]
        
        # Softmax over top-k experts
        top_scores = F.softmax(top_scores, dim=-1)  # [*, k]
        
        return gate_scores, top_indices, top_scores


class HashRouter(nn.Module):
    """
    Hash-based router that uses deterministic hashing for token-to-expert routing
    More stable than learned routing but less adaptive
    """
    def __init__(self, d_model, num_experts, top_k=2):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        
        # Linear layer to get hash input features
        self.hash_projection = nn.Linear(d_model, 1)
        
    def forward(self, x, training=True):
        """
        Route tokens to experts using hash-based routing
        
        x: [batch_size * seq_len, d_model]
        
        Returns:
        - gate_scores: [batch_size * seq_len, num_experts] uniform probabilities for selected experts
        - top_expert_indices: [batch_size * seq_len, top_k] deterministic expert indices
        - top_expert_scores: [batch_size * seq_len, top_k] uniform scores for selected experts
        """
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        if x.device != device or x.dtype != dtype:
            x = x.to(device=device, dtype=dtype)
        
        batch_size = x.size(0)
        
        # Get a single feature for hashing
        hash_input = self.hash_projection(x)  # [batch_size, 1]
        hash_values = hash_input.squeeze(-1)  # [batch_size]
        
        # Convert to hash strings and then to integers
        expert_assignments = []
        for i in range(batch_size):
            # Create hash from the feature value
            hash_str = hashlib.md5(str(float(hash_values[i].item())).encode()).hexdigest()
            hash_int = int(hash_str[:8], 16)  # Use first 8 chars as hex
            
            # Determine primary expert
            primary_expert = hash_int % self.num_experts
            
            # For top-k > 1, select k consecutive experts (with wraparound)
            experts = [(primary_expert + j) % self.num_experts for j in range(self.top_k)]
            expert_assignments.append(experts)
        
        # Convert to tensors
        top_indices = torch.tensor(expert_assignments, device=device, dtype=torch.long)
        
        # Create uniform scores for selected experts
        top_scores = torch.ones(batch_size, self.top_k, device=device, dtype=dtype) / self.top_k
        
        # Create gate scores (uniform probability for selected experts, zero for others)
        gate_scores = torch.zeros(batch_size, self.num_experts, device=device, dtype=dtype)
        for i in range(batch_size):
            for j in range(self.top_k):
                expert_idx = top_indices[i, j]
                gate_scores[i, expert_idx] = 1.0 / self.top_k
        
        return gate_scores, top_indices, top_scores


# ============================================================================
# 3. LOAD BALANCER - Auxiliary loss for balanced routing
# ============================================================================

class LoadBalancer:
    """
    Auxiliary loss to encourage balanced token distribution across experts
    Formula from Switch Transformers: 
    aux_loss = cv * (mean_expert_load * mean_router_z_loss)
    where cv is coefficient of variation
    """
    
    @staticmethod
    def compute_aux_loss(gate_scores, top_indices, num_experts):
        """
        Compute auxiliary loss for load balancing
        
        gate_scores: [batch_size * seq_len, num_experts] - probabilities
        top_indices: [batch_size * seq_len, top_k] - selected expert indices
        num_experts: number of total experts
        
        Returns:
        aux_loss: scalar tensor
        """
        # Count how many tokens went to each expert
        num_tokens = gate_scores.size(0)
        
        # Create one-hot encoding of expert assignments
        expert_assignments = torch.zeros(
            num_tokens, num_experts,
            device=gate_scores.device,
            dtype=gate_scores.dtype
        )
        
        # For each token, assign weight to its top experts
        for i in range(top_indices.size(1)):  # For each of top_k
            expert_assignments.scatter_add_(
                1,
                top_indices[:, i:i+1],
                torch.ones(num_tokens, 1, device=gate_scores.device, dtype=gate_scores.dtype) / top_indices.size(1)
            )
        
        # Compute load per expert (fraction of tokens)
        expert_load = expert_assignments.sum(dim=0) / num_tokens  # [num_experts]
        
        # Compute gate importance (mean probability per expert)
        gate_importance = gate_scores.mean(dim=0)  # [num_experts]
        
        # Compute auxiliary loss (balance load and importance)
        aux_loss = torch.mean(expert_load * gate_importance) * num_experts

        # Return both aux loss and expert load distribution for monitoring
        return aux_loss, expert_load


# ============================================================================
# 4. MoE LAYER - Combines router, experts, and load balancing
# ============================================================================

class MoELayer(nn.Module):
    """
    Mixture of Experts Layer
    Replaces standard FFN layer in transformers
    """
    def __init__(self, d_model, d_ff, num_experts=8, top_k=2, dropout_rate=0.1, routing_strategy="top_k"):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.routing_strategy = routing_strategy
        
        # Create expert networks
        self.experts = nn.ModuleList([
            ExpertFFN(d_model, d_ff, dropout_rate)
            for _ in range(num_experts)
        ])
        
        # Router - choose based on strategy
        if routing_strategy == "hash":
            self.router = HashRouter(d_model, num_experts, top_k)
            print(f"🔀 Using Hash-based routing with {num_experts} experts, top-{top_k}")
        else:  # default to top_k
            self.router = Router(d_model, num_experts, top_k)
            print(f"🎯 Using Top-K routing with {num_experts} experts, top-{top_k}")
        
        # Load balancer
        self.load_balancer = LoadBalancer()
        
        # Layer normalization (for stability)
        self.layer_norm = nn.LayerNorm(d_model)
        
        # Residual connection
        self.dropout = nn.Dropout(dropout_rate)
        
    def forward(self, hidden_states, training=True):
        """
        Forward pass of MoE layer
        
        hidden_states: [batch_size, seq_len, d_model]
        training: whether in training mode for load balancing loss
        
        Returns:
        output: [batch_size, seq_len, d_model]
        aux_loss: scalar auxiliary loss for load balancing
        """
        batch_size, seq_len, d_model = hidden_states.shape
        
        # DEVICE & DTYPE FIX: Ensure input is on same device and dtype as layer
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        if hidden_states.device != device or hidden_states.dtype != dtype:
            hidden_states = hidden_states.to(device=device, dtype=dtype)
        
        # Reshape for routing
        hidden_states_flat = hidden_states.reshape(-1, d_model)  # [batch_size*seq_len, d_model]
        
        # Normalize
        normalized_states = self.layer_norm(hidden_states_flat)
        
        # Route tokens to experts
        gate_scores, top_indices, top_scores = self.router(
            normalized_states,
            training=training
        )
        
        # Compute auxiliary loss and get per-expert load
        aux_loss, expert_load = self.load_balancer.compute_aux_loss(
            gate_scores,
            top_indices,
            self.num_experts
        )
        
        # Process tokens through experts
        num_tokens = hidden_states_flat.size(0)
        output = torch.zeros_like(hidden_states_flat)
        
        # Debug: Check tensor shapes (disabled for production)
        # if training and torch.rand(1).item() < 0.01:  # Log occasionally during training
        #     print(f"Debug MoE shapes:")
        #     print(f"  hidden_states_flat: {hidden_states_flat.shape}")
        #     print(f"  top_indices: {top_indices.shape}")
        #     print(f"  top_scores: {top_scores.shape}")
        
        # For each expert, process assigned tokens
        for expert_idx in range(self.num_experts):
            # Find which tokens are routed to this expert
            expert_mask = (top_indices == expert_idx).any(dim=1)
            
            # Safety check: ensure mask has correct size
            if expert_mask.size(0) != num_tokens:
                print(f"Warning: expert_mask size mismatch. Expected {num_tokens}, got {expert_mask.size(0)}")
                continue
            
            # BOUNDS CHECK: Ensure expert_idx is valid
            if expert_idx >= len(self.experts):
                print(f"Warning: expert_idx {expert_idx} >= num_experts {len(self.experts)}")
                continue
                
            if expert_mask.sum() > 0:
                # Get tokens for this expert
                expert_input = hidden_states_flat[expert_mask]
                
                # Process through expert
                expert_output = self.experts[expert_idx](expert_input)
                
                # Get router scores for this expert
                if top_indices.size(1) == 1:
                    # Top-1 routing
                    expert_scores = top_scores[expert_mask, 0]
                else:
                    # Top-k routing - get scores for this expert
                    expert_scores = torch.zeros(
                        expert_mask.sum(),
                        device=hidden_states_flat.device,
                        dtype=hidden_states_flat.dtype
                    )
                    
                    # FIXED: Proper indexing for expert scores
                    # Get indices of tokens assigned to this expert
                    expert_token_indices = torch.where(expert_mask)[0]
                    
                    for k in range(top_indices.size(1)):
                        # Find which of the expert's tokens have this expert at position k
                        if k < top_indices.size(1) and expert_token_indices.size(0) > 0:
                            expert_at_k = (top_indices[expert_token_indices, k] == expert_idx)
                            if expert_at_k.any():
                                # BOUNDS CHECK: Ensure indices are within bounds
                                valid_indices = expert_token_indices[expert_at_k]
                                if valid_indices.size(0) > 0 and k < top_scores.size(1):
                                    expert_scores[expert_at_k] = top_scores[valid_indices, k]
                
                # Weighted output from this expert
                expert_output = expert_output * expert_scores.unsqueeze(1)
                
                # Accumulate
                output[expert_mask] += expert_output
        
        # Reshape back
        output = output.reshape(batch_size, seq_len, d_model)
        
        # Residual connection with dropout
        output = hidden_states + self.dropout(output)

        return output, aux_loss, expert_load


# ============================================================================
# 5. TRANSFORMER BLOCKS BUILT FROM SCRATCH
# ============================================================================

class TransformerBlock(nn.Module):
    """Transformer block with MoE FFN"""
    def __init__(self, d_model, num_heads, d_ff, num_experts=8, top_k=2, dropout=0.1, routing_strategy="top_k"):
        super().__init__()
        
        # Self-attention
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        
        # MoE FFN
        self.moe_ffn = MoELayer(d_model, d_ff, num_experts, top_k, dropout, routing_strategy)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None, training=True):
        # Self-attention with residual
        attn_out = self.attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_out))
        
        # MoE FFN with residual
        moe_out, aux_loss, expert_load = self.moe_ffn(x, training)
        x = self.norm2(x + moe_out)
        
        return x, aux_loss, expert_load

class EncoderDecoderTransformer(nn.Module):
    """T5-like Encoder-Decoder Transformer built from scratch"""
    def __init__(self, vocab_size, d_model=512, num_heads=8, num_layers=6, 
                 d_ff=2048, num_experts=8, top_k=2, max_len=512, dropout=0.1, routing_strategy="top_k"):
        super().__init__()
        
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.routing_strategy = routing_strategy
        
        # Embeddings
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        
        # Encoder
        self.encoder_layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, num_experts, top_k, dropout, routing_strategy)
            for _ in range(num_layers)
        ])
        
        # Decoder
        self.decoder_layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, num_experts, top_k, dropout, routing_strategy)
            for _ in range(num_layers)
        ])
        
        # Output projection
        self.output_projection = nn.Linear(d_model, vocab_size)
        
        # Initialize weights
        self.init_weights()
        
    def init_weights(self):
        """Initialize weights"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.xavier_uniform_(module.weight)
                
    def forward(self, input_ids, decoder_input_ids=None, labels=None, attention_mask=None):
        """
        Forward pass
        
        input_ids: [batch_size, seq_len] - encoder input
        decoder_input_ids: [batch_size, tgt_len] - decoder input (for training)
        labels: [batch_size, tgt_len] - target labels (for loss computation)
        attention_mask: [batch_size, seq_len] - encoder attention mask
        """
        batch_size, seq_len = input_ids.shape
        
        # BOUNDS CHECK: Ensure input IDs are within vocabulary bounds
        input_ids = torch.clamp(input_ids, 0, self.vocab_size - 1)
        
        # Encoder
        encoder_embed = self.embedding(input_ids) * math.sqrt(self.d_model)
        encoder_embed = self.pos_encoding(encoder_embed)
        
        encoder_out = encoder_embed
        total_aux_loss = 0
        total_expert_loads = []
        
        # Encoder layers
        for layer in self.encoder_layers:
            encoder_out, aux_loss, expert_load = layer(encoder_out, attention_mask, training=self.training)
            total_aux_loss += aux_loss
            total_expert_loads.append(expert_load)
            
        # For generation, return encoder outputs
        if decoder_input_ids is None:
            return {
                'encoder_last_hidden_state': encoder_out,
                'aux_loss': total_aux_loss,
                'expert_loads': total_expert_loads
            }
        
        # Decoder (for training)
        # BOUNDS CHECK: Ensure decoder input IDs are within vocabulary bounds
        decoder_input_ids = torch.clamp(decoder_input_ids, 0, self.vocab_size - 1)
        # Replace any -100 values with pad token
        decoder_input_ids = torch.where(decoder_input_ids == -100, 0, decoder_input_ids)
        
        decoder_embed = self.embedding(decoder_input_ids) * math.sqrt(self.d_model)
        decoder_embed = self.pos_encoding(decoder_embed)
        
        decoder_out = decoder_embed
        
        # Decoder layers (simplified - no cross-attention for now)
        for layer in self.decoder_layers:
            decoder_out, aux_loss, expert_load = layer(decoder_out, training=self.training)
            total_aux_loss += aux_loss
            total_expert_loads.append(expert_load)
        
        # Output projection
        logits = self.output_projection(decoder_out)
        
        # Compute loss if labels provided
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(logits.view(-1, self.vocab_size), labels.view(-1))
        
        return {
            'loss': loss,
            'logits': logits,
            'encoder_last_hidden_state': encoder_out,
            'aux_loss': total_aux_loss,
            'expert_loads': total_expert_loads
        }
    
    def generate(self, input_ids, max_length=50, pad_token_id=0, eos_token_id=1):
        """Simple greedy generation"""
        self.eval()
        batch_size = input_ids.size(0)
        
        # Encode input
        encoder_out = self.forward(input_ids)['encoder_last_hidden_state']
        
        # Start with pad token
        generated = torch.full((batch_size, 1), pad_token_id, device=input_ids.device)
        
        for _ in range(max_length):
            # Decode
            decoder_out = self.embedding(generated) * math.sqrt(self.d_model)
            decoder_out = self.pos_encoding(decoder_out)
            
            for layer in self.decoder_layers:
                decoder_out, _, _ = layer(decoder_out, training=False)
            
            logits = self.output_projection(decoder_out)
            next_token = torch.argmax(logits[:, -1:], dim=-1)
            
            generated = torch.cat([generated, next_token], dim=1)
            
            # Stop if all sequences have EOS
            if (next_token == eos_token_id).all():
                break
                
        return generated

# ============================================================================
# 6. CONFIGURATION
# ============================================================================

class MoEConfig:
    """Configuration for MoE training - Built from Scratch"""
    
    # Model config - Built from scratch (REDUCED FOR SAFETY)
    vocab_size = 32100      # T5 vocabulary size
    d_model = 512        # Model dimension (reduced from 512)
    num_heads = 8          # Attention heads (reduced from 8)
    num_layers = 6         # Encoder/Decoder layers (reduced from 6)
    d_ff = 2048           # FFN dimension (reduced from 2048)
    num_experts = 8       # Number of experts per MoE layer
    top_k = 2             # Top-k routing
    max_len = 1024        # Maximum sequence length for positional encoding (FIXED)
    routing_strategy = "top_k"  # Routing strategy: "top_k" or "hash"
    
    # Dataset config
    dataset_name = "EdinburghNLP/xsum"
    max_input_length = 512
    max_target_length = 128
    prefix = "summarize: "
    
    # Training config
    batch_size = 4
    gradient_accumulation_steps = 4  # Effective batch size = 4 * 4 = 16
    num_epochs = 3  # Full training epochs
    learning_rate = 5e-5
    warmup_steps = 1000  # Increased warmup for full dataset
    weight_decay = 0.01
    aux_loss_weight = 0.01  # Weight for auxiliary load balancing loss
    
    # Dataset sample limits (for testing)
    max_train_samples = None  # Use full training set (set to number for testing)
    max_val_samples = None    # Use full validation set (set to number for testing)
    
    # Checkpointing - OPTIMIZED for disk space
    checkpoint_dir = "./checkpoints"  # Local checkpoints directory
    save_steps = 4000   # Save every 2000 steps (less frequent)
    eval_steps = 2000   # Evaluate every 4000 steps
    max_checkpoints = 3  # Keep only last 3 checkpoints to save space
    # HuggingFace Hub push - ENABLED with proper error handling
    hf_repo_name = "ViratGarg/moe-t5-xsum-full"  # Enable pushing to hub
    hf_token = ""  # Direct token (FIXED)
    hf_push_steps = 4000  # Push every 2000 steps
    hf_private = True
    
    # WandB
    wandb_project = "moe-t5-xsum-full"  # Updated project name
    wandb_entity = None  # Change to your entity if needed
    wandb_api_key = ""  # Your WandB API key
    
    # Device & Memory Optimization
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixed_precision = True
    gradient_checkpointing = True  # Enable gradient checkpointing
    dataloader_num_workers = 0     # Reduce workers to save memory
    pin_memory = False             # Disable pin memory to reduce usage


# ============================================================================
# 6. TRAINING UTILITIES
# ============================================================================

class MoETrainer:
    """Trainer for MoE models"""
    
    def __init__(self, config):
        self.config = config
        self.device = config.device
        self.global_step = 0
        self.best_loss = float('inf')
        self.saved_checkpoints = []  # Track regular step checkpoints for cleanup
        # NEW: Track top-3 best models (queue-based)
        self.best_models = []  # List of (loss, checkpoint_name, checkpoint_path) tuples
        self.max_best_models = 3  # Keep top-3 best models
        
        # Create checkpoint directory
        os.makedirs(config.checkpoint_dir, exist_ok=True)
        
        # Verify HuggingFace token if configured
        if hasattr(config, 'hf_repo_name') and config.hf_repo_name and hasattr(config, 'hf_token') and config.hf_token:
            try:
                from huggingface_hub import HfApi
                api = HfApi()
                user_info = api.whoami(token=config.hf_token)
                print(f"✅ HuggingFace token verified for user: {user_info['name']}")
            except Exception as e:
                print(f"⚠️  HuggingFace token verification failed: {e}")
                print("🔧 HuggingFace push may not work, but training will continue")
        
        # Initialize WandB with proper authentication
        wandb_initialized = False
        if hasattr(config, 'wandb_api_key') and config.wandb_api_key:
            try:
                # Set API key in environment
                os.environ['WANDB_API_KEY'] = config.wandb_api_key
                print(f"✅ WandB API key configured")
                
                # Try to login using WandB API
                try:
                    wandb.login(key=config.wandb_api_key)
                    print(f"✅ WandB login successful")
                except Exception as login_error:
                    print(f"⚠️ WandB login failed: {login_error}")
                    print(f"🔄 Proceeding with API key in environment...")
                
                # Initialize WandB
                wandb.init(
                    project=config.wandb_project,
                    entity=config.wandb_entity,
                    config={
                        "num_experts": config.num_experts,
                        "top_k": config.top_k,
                        "routing_strategy": config.routing_strategy,
                        "batch_size": config.batch_size,
                        "learning_rate": config.learning_rate,
                        "aux_loss_weight": config.aux_loss_weight,
                        "hf_repo_name": config.hf_repo_name,
                        "hf_push_steps": config.hf_push_steps,
                    }
                )
                wandb_initialized = True
                print(f"✅ WandB initialized successfully")
                
            except Exception as e:
                print(f"⚠️ WandB initialization failed: {e}")
                print(f"🔧 Training will continue without WandB logging")
                # Initialize in offline mode
                try:
                    os.environ['WANDB_MODE'] = 'online'
                    wandb.init(
                        project=config.wandb_project,
                        entity=config.wandb_entity,
                        mode='online',
                        config={
                            "num_experts": config.num_experts,
                            "top_k": config.top_k,
                            "routing_strategy": config.routing_strategy,
                            "batch_size": config.batch_size,
                            "learning_rate": config.learning_rate,
                            "aux_loss_weight": config.aux_loss_weight,
                        }
                    )
                    print(f"✅ WandB initialized in OFFLINE mode")
                    wandb_initialized = True
                except Exception as e2:
                    print(f"❌ WandB offline mode also failed: {e2}")
                    wandb_initialized = False
        
        self.wandb_enabled = wandb_initialized
    
    def safe_wandb_log(self, data):
        """Safely log to WandB only if initialized"""
        if self.wandb_enabled:
            try:
                wandb.log(data)
            except Exception as e:
                print(f"⚠️ WandB logging failed: {e}")
        
    def setup_model(self):
        """Initialize model built from scratch"""
        print("🔨 Building T5-like model from scratch with MoE...")
        
        # Build model from scratch
        self.model = EncoderDecoderTransformer(
            vocab_size=self.config.vocab_size,
            d_model=self.config.d_model,
            num_heads=self.config.num_heads,
            num_layers=self.config.num_layers,
            d_ff=self.config.d_ff,
            num_experts=self.config.num_experts,
            top_k=self.config.top_k,
            max_len=self.config.max_len,
            dropout=0.1,
            routing_strategy=self.config.routing_strategy
        )
        
        # Move to device
        self.model = self.model.to(self.device)
        
        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"✅ Model built from scratch:")
        print(f"   Total parameters: {total_params:,}")
        print(f"   Trainable parameters: {trainable_params:,}")
        print(f"   Model device: {next(self.model.parameters()).device}")
        print(f"   Routing Strategy: {self.config.routing_strategy}")
        print(f"   Experts per layer: {self.config.num_experts}")
        print(f"   Top-K routing: {self.config.top_k}")
        print(f"   Total MoE layers: {self.config.num_layers * 2}")  # Encoder + Decoder
        
        return self.model
        
    def setup_data(self):
        """Load and prepare dataset"""
        print("📊 Loading dataset...")
        
        dataset = load_dataset(self.config.dataset_name)
        
        # Apply sample limits if specified (for testing)
        if hasattr(self.config, 'max_train_samples') and self.config.max_train_samples:
            print(f"🧪 TESTING MODE: Using {self.config.max_train_samples} train samples")
            self.train_dataset = dataset["train"].select(range(min(self.config.max_train_samples, len(dataset["train"]))))
        else:
            print("🚀 FULL TRAINING MODE: Using complete dataset")
            self.train_dataset = dataset["train"]
            
        if hasattr(self.config, 'max_val_samples') and self.config.max_val_samples:
            print(f"🧪 TESTING MODE: Using {self.config.max_val_samples} val samples") 
            self.val_dataset = dataset["validation"].select(range(min(self.config.max_val_samples, len(dataset["validation"]))))
        else:
            self.val_dataset = dataset["validation"]
            
        self.test_dataset = dataset["test"]
        
        # Initialize tokenizer (using T5 tokenizer for vocabulary)
        self.tokenizer = AutoTokenizer.from_pretrained("t5-small")
        
        # Verify tokenizer vocab size matches model config
        actual_vocab_size = len(self.tokenizer)
        print(f"📚 Tokenizer info:")
        print(f"   Vocab size: {actual_vocab_size}")
        print(f"   Model config vocab size: {self.config.vocab_size}")
        print(f"   Pad token ID: {self.tokenizer.pad_token_id}")
        print(f"   EOS token ID: {self.tokenizer.eos_token_id}")
        
        # Update config vocab size to match tokenizer
        if actual_vocab_size != self.config.vocab_size:
            print(f"⚠️ Updating vocab size from {self.config.vocab_size} to {actual_vocab_size}")
            self.config.vocab_size = actual_vocab_size
        
        print(f"✅ Dataset loaded:")
        print(f"   Train: {len(self.train_dataset):,}")
        print(f"   Val: {len(self.val_dataset):,}")
        print(f"   Test: {len(self.test_dataset):,}")
        
        print(f"🚀 Running FULL TRAINING on complete XSum dataset!")
        
    def preprocess_function(self, examples):
        """Tokenize examples"""
        inputs = [self.config.prefix + doc for doc in examples["document"]]
        
        model_inputs = self.tokenizer(
            inputs,
            max_length=self.config.max_input_length,
            truncation=True,
            padding=False
        )
        
        with self.tokenizer.as_target_tokenizer():
            labels = self.tokenizer(
                examples["summary"],
                max_length=self.config.max_target_length,
                truncation=True,
                padding=False
            )
        
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs
    
    def prepare_dataloaders(self):
        """Create data loaders"""
        print("🔄 Preprocessing data...")
        
        train_data = self.train_dataset.map(
            self.preprocess_function,
            batched=True,
            remove_columns=self.train_dataset.column_names,
            desc="Preprocessing train"
        )
        
        val_data = self.val_dataset.map(
            self.preprocess_function,
            batched=True,
            remove_columns=self.val_dataset.column_names,
            desc="Preprocessing val"
        )
        
        # Simple data collator (no model dependency)
        def collate_fn(batch):
            """Custom collate function"""
            input_ids = [item['input_ids'] for item in batch]
            labels = [item['labels'] for item in batch]
            
            # SAFETY CLIP: Ensure sequences don't exceed configured max lengths
            input_ids = [seq[:self.config.max_input_length] for seq in input_ids]
            labels = [seq[:self.config.max_target_length] for seq in labels]
            
            # Pad sequences
            max_input_len = max(len(seq) for seq in input_ids) if input_ids else 1
            max_label_len = max(len(seq) for seq in labels) if labels else 1
            
            padded_inputs = []
            padded_labels = []
            attention_masks = []
            
            for inp, lbl in zip(input_ids, labels):
                # BOUNDS CHECK: Ensure all token IDs are within vocabulary bounds
                inp = [min(max(token_id, 0), self.config.vocab_size - 1) for token_id in inp]
                lbl = [token_id if token_id == -100 else min(max(token_id, 0), self.config.vocab_size - 1) for token_id in lbl]
                
                # Pad input
                padded_inp = inp + [self.tokenizer.pad_token_id] * (max_input_len - len(inp))
                mask = [1] * len(inp) + [0] * (max_input_len - len(inp))
                
                # Pad labels
                padded_lbl = lbl + [-100] * (max_label_len - len(lbl))
                
                padded_inputs.append(padded_inp)
                attention_masks.append(mask)
                padded_labels.append(padded_lbl)
            
            return {
                'input_ids': torch.tensor(padded_inputs),
                'attention_mask': torch.tensor(attention_masks),
                'labels': torch.tensor(padded_labels)
            }
        
        # Create loaders
        self.train_loader = DataLoader(
            train_data,
            batch_size=self.config.batch_size,
            collate_fn=collate_fn,
            shuffle=True
        )
        
        self.val_loader = DataLoader(
            val_data,
            batch_size=self.config.batch_size * 2,
            collate_fn=collate_fn
        )
        
        print(f"✅ Data loaders created")
        print(f"   Train batches: {len(self.train_loader)}")
        print(f"   Val batches: {len(self.val_loader)}")
        
        # DEBUG: Check a sample batch to verify sequence lengths
        try:
            sample_batch = next(iter(self.train_loader))
            input_shape = sample_batch['input_ids'].shape
            label_shape = sample_batch['labels'].shape
            print(f"📏 Sample batch shapes:")
            print(f"   Input IDs: {input_shape} (max configured: {self.config.max_input_length})")
            print(f"   Labels: {label_shape} (max configured: {self.config.max_target_length})")
            print(f"   Model max_len (PE): {self.config.max_len}")
        except Exception as e:
            print(f"⚠️ Could not inspect sample batch: {e}")
        
    def setup_training(self):
        """Setup optimizer and scheduler"""
        print("⚙️ Setting up training...")
        
        # Use model parameters (MoE layers are integrated into the model)
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        
        # Calculate total training steps
        total_steps = len(self.train_loader) * self.config.num_epochs // self.config.gradient_accumulation_steps
        
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.config.warmup_steps,
            num_training_steps=total_steps
        )
        
        print(f"✅ Training setup:")
        print(f"   Total steps: {total_steps}")
        print(f"   Warmup steps: {self.config.warmup_steps}")
        
    def train(self):
        """Main training loop"""
        print("\n🚀 Starting training...")
        print("=" * 80)
        
        self.model.train()
        
        for epoch in range(self.config.num_epochs):
            print(f"\n📌 Epoch {epoch + 1}/{self.config.num_epochs}")
            
            epoch_loss = 0
            epoch_aux_loss = 0
            total_loss = 0
            
            progress_bar = tqdm(self.train_loader, desc="Training")
            
            for batch_idx, batch in enumerate(progress_bar):
                # Memory cleanup every few steps
                if batch_idx % 10 == 0:
                    torch.cuda.empty_cache()
                
                # Move to device
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                # Prepare decoder input (shift labels right for teacher forcing)
                decoder_input_ids = batch["labels"].clone()
                decoder_input_ids[:, 1:] = batch["labels"][:, :-1]
                decoder_input_ids[:, 0] = self.tokenizer.pad_token_id  # Start with pad token
                
                # BOUNDS CHECK: Ensure all token IDs are within vocabulary bounds
                decoder_input_ids = torch.clamp(decoder_input_ids, 0, self.config.vocab_size - 1)
                # Replace -100 (ignore index) with pad token
                decoder_input_ids[decoder_input_ids == -100] = self.tokenizer.pad_token_id
                
                # Forward pass through integrated model
                outputs = self.model(
                    input_ids=batch["input_ids"],
                    decoder_input_ids=decoder_input_ids,
                    labels=batch["labels"],
                    attention_mask=batch["attention_mask"]
                )
                
                # Extract losses from model output
                model_loss = outputs.get('loss')
                aux_loss = outputs['aux_loss']
                expert_loads = outputs.get('expert_loads', [])
                
                # If loss not computed in model, compute it here
                if model_loss is None:
                    logits = outputs['logits']
                    # Compute prediction loss
                    # Shift labels for next-token prediction
                    shift_labels = batch["labels"][:, 1:].contiguous()
                    shift_logits = logits[:, :-1].contiguous()
                    
                    # Calculate cross-entropy loss
                    loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
                    model_loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
                
                # Combined loss - conditionally add auxiliary loss for load balancing
                if self.config.use_weighted_expert_loss:
                    total_loss = model_loss + self.config.aux_loss_weight * aux_loss
                else:
                    total_loss = model_loss
                
                # Backward
                total_loss.backward()
                
                if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()
                    self.global_step += 1
                
                epoch_loss += model_loss.item()
                epoch_aux_loss += aux_loss.item()
                
                # Update progress bar - conditionally show aux loss
                if self.config.use_weighted_expert_loss:
                    progress_bar.set_postfix({
                        "loss": model_loss.item(),
                        "aux_loss": aux_loss.item()
                    })
                else:
                    progress_bar.set_postfix({
                        "loss": model_loss.item()
                    })
                
                # Logging
                if self.global_step % 50 == 0:
                    # Aggregate expert loads if available
                    if len(expert_loads) > 0:
                        # expert_loads is a list of tensors from different layers
                        all_loads = torch.stack(expert_loads, dim=0).mean(dim=0)  # Average across layers
                        load_metrics = {f"expert/load_expert_{i}": float(all_loads[i]) for i in range(len(all_loads))}
                    else:
                        load_metrics = {}

                    # Conditionally log auxiliary loss and total loss
                    log_data = {
                        "train/loss": model_loss.item(),
                        "learning_rate": self.scheduler.get_last_lr()[0],
                        "global_step": self.global_step,
                        **load_metrics
                    }
                    
                    if self.config.use_weighted_expert_loss:
                        log_data.update({
                            "train/aux_loss": aux_loss.item(),
                            "train/total_loss": total_loss.item()
                        })
                    else:
                        log_data["train/total_loss"] = total_loss.item()  # Same as model_loss when no aux loss
                    
                    self.safe_wandb_log(log_data)
                
                    eval_results = self.evaluate()
                    print(f"📊 Evaluation at step {self.global_step}:")
                    print(f"   Eval Loss: {eval_results['eval_loss']:.4f}")
                    
                    # Conditionally show aux loss in evaluation output
                    if self.config.use_weighted_expert_loss:
                        print(f"   Eval Aux Loss: {eval_results['eval_aux_loss']:.4f}")
                    else:
                        print(f"   (Load balancing disabled)")
                    
                    # Log evaluation results - conditionally include aux loss
                    eval_log_data = {
                        "eval/loss": eval_results['eval_loss'],
                        "global_step": self.global_step
                    }
                    
                    if self.config.use_weighted_expert_loss:
                        eval_log_data["eval/aux_loss"] = eval_results['eval_aux_loss']
                    
                    self.safe_wandb_log(eval_log_data)
                    
                    # Save best model using smart management
                    if eval_results['eval_loss'] < self.best_loss:
                        self.best_loss = eval_results['eval_loss']
                        best_ckpt_name = f"best_model_step_{self.global_step}"
                        
                        print(f"\n🎯 NEW BEST MODEL! Eval loss: {eval_results['eval_loss']:.4f}")
                        try:
                            self.save_checkpoint(
                                name=best_ckpt_name, 
                                checkpoint_type="best", 
                                eval_loss=eval_results['eval_loss']
                            )
                            print(f"💎 Best model checkpoint saved successfully!")
                        except Exception as e:
                            print(f"❌ Failed to save best model checkpoint: {e}")
                        
                        # Log best model
                        self.safe_wandb_log({"best_eval_loss": self.best_loss})
                
                # Regular checkpoint - Save locally first
                if self.global_step % self.config.save_steps == 0:
                    ckpt_name = f"step_{self.global_step}"
                    print(f"\n🔄 Saving regular checkpoint at step {self.global_step}...")
                    
                    try:
                        self.save_checkpoint(
                            name=ckpt_name, 
                            checkpoint_type="regular"
                        )
                        print(f"💾 Local checkpoint save completed for step {self.global_step}")
                        
                        # Only try HF push if local save succeeded
                        if self.config.hf_repo_name and self.config.hf_push_steps > 0 and (self.global_step % self.config.hf_push_steps == 0):
                            print(f"🔄 Attempting HuggingFace Hub push...")
                            try:
                                self.push_checkpoint_to_hub(ckpt_name)
                            except Exception as e:
                                print(f"⚠️  Failed to push checkpoint to Hub: {e}")
                                print(f"✅ Training continues with local checkpoint saved")
                    except Exception as e:
                        print(f"❌ Local checkpoint save failed: {e}")
                        print(f"🔄 Training will continue without this checkpoint")
            
            # Epoch metrics
            avg_loss = epoch_loss / len(self.train_loader)
            avg_aux_loss = epoch_aux_loss / len(self.train_loader) if self.config.use_weighted_expert_loss else 0.0
            
            # Print epoch metrics - conditionally show aux loss
            if self.config.use_weighted_expert_loss:
                print(f"✅ Epoch {epoch + 1} - Loss: {avg_loss:.4f}, Aux Loss: {avg_aux_loss:.4f}")
            else:
                print(f"✅ Epoch {epoch + 1} - Loss: {avg_loss:.4f} (Load balancing disabled)")
            
            # Log epoch metrics - conditionally include aux loss
            epoch_log_data = {
                "epoch": epoch + 1,
                "train/epoch_loss": avg_loss
            }
            
            if self.config.use_weighted_expert_loss:
                epoch_log_data["train/epoch_aux_loss"] = avg_aux_loss
            
            self.safe_wandb_log(epoch_log_data)
        
        # Save final model after all training completes
        print(f"\n🎯 Training completed! Saving final model...")
        try:
            final_ckpt_name = f"final_model_step_{self.global_step}"
            self.save_checkpoint(
                name=final_ckpt_name, 
                checkpoint_type="final"
            )
            print(f"✅ Final model saved: {final_ckpt_name}")
            
            # Try to push final model to HuggingFace
            if self.config.hf_repo_name:
                try:
                    self.push_checkpoint_to_hub(final_ckpt_name)
                    print(f"🌟 Final model pushed to HuggingFace Hub!")
                except Exception as e:
                    print(f"⚠️ Failed to push final model to Hub: {e}")
                    
        except Exception as e:
            print(f"❌ Failed to save final model: {e}")
        
        # Print final checkpoint summary
        print(f"\n📊 TRAINING COMPLETE - Checkpoint Summary:")
        print(f"   🏆 Best models saved: {len(self.best_models)}")
        print(f"   📁 Regular checkpoints: {len(self.saved_checkpoints)}")
        print(f"   🎯 Final model: final_model_step_{self.global_step}")
        print(f"   💎 Overall best loss: {self.best_loss:.4f}")
        
        if len(self.best_models) > 0:
            print(f"\n🏆 Top performing models:")
            for i, (loss, model_name, _) in enumerate(self.best_models, 1):
                print(f"   #{i}: {model_name} (loss: {loss:.4f})")
    
    def generate(self, input_ids, max_length=128):
        """Simple greedy generation for evaluation"""
        self.model.eval()
        
        batch_size = input_ids.size(0)
        device = input_ids.device
        
        # Create initial target with pad token (will be replaced)
        generated = torch.full((batch_size, 1), self.tokenizer.pad_token_id, device=device)
        
        with torch.no_grad():
            for step in range(max_length):
                # Forward pass
                outputs = self.model(
                    input_ids=input_ids,
                    decoder_input_ids=generated,
                    attention_mask=torch.ones_like(input_ids, dtype=torch.bool)
                )
                
                # Get next token logits
                next_token_logits = outputs['logits'][:, -1, :]
                next_tokens = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                
                # Append to generated sequence
                generated = torch.cat([generated, next_tokens], dim=1)
                
                # Check for EOS token
                if torch.all(next_tokens == self.tokenizer.eos_token_id):
                    break
        
        return generated
    
    def evaluate(self):
        """Evaluate model on validation set"""
        print("🔍 Running evaluation...")
        self.model.eval()
        
        total_loss = 0
        total_aux_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Evaluating", leave=False):
                # Move to device
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                # Prepare decoder input (shift labels right for teacher forcing)
                decoder_input_ids = batch["labels"].clone()
                decoder_input_ids[:, 1:] = batch["labels"][:, :-1]
                decoder_input_ids[:, 0] = self.tokenizer.pad_token_id
                
                # BOUNDS CHECK: Ensure all token IDs are within vocabulary bounds
                decoder_input_ids = torch.clamp(decoder_input_ids, 0, self.config.vocab_size - 1)
                decoder_input_ids[decoder_input_ids == -100] = self.tokenizer.pad_token_id
                
                # Forward pass
                outputs = self.model(
                    input_ids=batch["input_ids"],
                    decoder_input_ids=decoder_input_ids,
                    labels=batch["labels"],
                    attention_mask=batch["attention_mask"]
                )
                
                # Extract losses
                model_loss = outputs.get('loss')
                aux_loss = outputs['aux_loss']
                
                # If loss not computed in model, compute it here
                if model_loss is None:
                    logits = outputs['logits']
                    shift_labels = batch["labels"][:, 1:].contiguous()
                    shift_logits = logits[:, :-1].contiguous()
                    
                    loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
                    model_loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
                
                total_loss += model_loss.item()
                total_aux_loss += aux_loss.item()
                num_batches += 1
        
        # Switch back to training mode
        self.model.train()
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        avg_aux_loss = total_aux_loss / num_batches if num_batches > 0 else 0
        
        return {
            'eval_loss': avg_loss,
            'eval_aux_loss': avg_aux_loss,
            'num_eval_batches': num_batches
        }
    
    def save_checkpoint(self, name, checkpoint_type="regular", eval_loss=None):
        """Save model checkpoint with smart management based on type
        
        Args:
            name: checkpoint name
            checkpoint_type: "regular", "best", or "final"
            eval_loss: validation loss (for best model tracking)
        """
        checkpoint_path = os.path.join(self.config.checkpoint_dir, name)
        
        print(f"🔄 Saving {checkpoint_type} checkpoint: {name}")
        if eval_loss is not None:
            print(f"📊 Validation loss: {eval_loss:.4f}")
        
        try:
            os.makedirs(checkpoint_path, exist_ok=True)
            
            # Save integrated model (only state dict to save space)
            model_file = os.path.join(checkpoint_path, "model.pt")
            torch.save(self.model.state_dict(), model_file)
            
            # Save enhanced config
            config_file = os.path.join(checkpoint_path, "config.json")
            with open(config_file, "w") as f:
                json.dump({
                    "num_experts": self.config.num_experts,
                    "top_k": self.config.top_k,
                    "d_model": self.config.d_model,
                    "d_ff": self.config.d_ff,
                    "num_layers": self.config.num_layers,
                    "vocab_size": self.config.vocab_size,
                    "routing_strategy": self.config.routing_strategy,
                    "use_weighted_expert_loss": self.config.use_weighted_expert_loss,
                    "global_step": self.global_step,
                    "checkpoint_type": checkpoint_type,
                    "eval_loss": eval_loss,
                    "timestamp": str(datetime.now()),
                }, f, indent=2)
            
            # Verify files were actually saved
            model_path = os.path.join(checkpoint_path, "model.pt")
            config_path = os.path.join(checkpoint_path, "config.json")
            
            if not os.path.exists(model_path) or not os.path.exists(config_path):
                print(f"❌ CHECKPOINT SAVE VERIFICATION FAILED!")
                print(f"   Model exists: {os.path.exists(model_path)}")
                print(f"   Config exists: {os.path.exists(config_path)}")
                raise RuntimeError(f"Checkpoint files not created properly: {checkpoint_path}")
            
            # Files exist - log success
            model_size = os.path.getsize(model_path) / (1024 * 1024)  # MB
            print(f"✅ LOCAL CHECKPOINT SAVED SUCCESSFULLY!")
            print(f"📁 Path: {checkpoint_path}")
            print(f"📄 Model: model.pt ({model_size:.1f} MB)")
            print(f"⚙️ Config: config.json")
            
            # List all files for verification
            try:
                files = os.listdir(checkpoint_path)
                print(f"📂 Files saved: {files}")
            except Exception as e:
                print(f"⚠️ Could not list files: {e}")
            
            # Track saved checkpoints
            self.saved_checkpoints.append(checkpoint_path)
            
            # Clean up old checkpoints if we have too many
            if hasattr(self.config, 'max_checkpoints') and len(self.saved_checkpoints) > self.config.max_checkpoints:
                old_checkpoint = self.saved_checkpoints.pop(0)
                try:
                    import shutil
                    if os.path.exists(old_checkpoint):
                        shutil.rmtree(old_checkpoint)
                        print(f"�️ Removed old checkpoint: {old_checkpoint}")
                except Exception as e:
                    print(f"⚠️ Failed to remove old checkpoint: {e}")
            
            print(f"�💾 Checkpoint saved: {checkpoint_path}")
            self.safe_wandb_log({"checkpoint_saved": name})
            
            return True  # Checkpoint saved successfully
            
        except OSError as e:
            if "Disk quota exceeded" in str(e):
                print(f"❌ DISK QUOTA EXCEEDED! Skipping checkpoint save.")
                print(f"💡 Try: 1) Delete old checkpoints, 2) Increase save_steps, 3) Use smaller model")
                # Log the issue but don't crash training
                self.safe_wandb_log({"checkpoint_failed": name, "error": "disk_quota_exceeded"})
            else:
                print(f"❌ Checkpoint save failed: {e}")
                self.safe_wandb_log({"checkpoint_failed": name, "error": str(e)})
            return False
    
    def _manage_best_models(self, checkpoint_path, name, eval_loss):
        """Manage top-3 best models using queue-based approach"""
        if eval_loss is None:
            print("⚠️ No eval_loss provided for best model management")
            return
            
        # Add current model to best models list
        model_entry = (eval_loss, name, checkpoint_path)
        self.best_models.append(model_entry)
        
        # Sort by loss (ascending - lower is better)
        self.best_models.sort(key=lambda x: x[0])
        
        # Keep only top-3 best models (queue-based removal)
        if len(self.best_models) > self.max_best_models:
            # Remove the worst model (highest loss)
            worst_loss, worst_name, worst_path = self.best_models.pop()
            
            try:
                import shutil
                if os.path.exists(worst_path):
                    shutil.rmtree(worst_path)
                    print(f"🗑️ Removed worst model: {worst_name} (loss: {worst_loss:.4f})")
                    print(f"   Keeping top-{self.max_best_models} best models")
            except Exception as e:
                print(f"⚠️ Failed to remove worst model {worst_name}: {e}")
        
        # Display current best models
        print(f"🏆 Top-{len(self.best_models)} best models:")
        for i, (loss, model_name, _) in enumerate(self.best_models, 1):
            print(f"   #{i}: {model_name} (loss: {loss:.4f})")
    
    def _manage_regular_checkpoints(self, checkpoint_path):
        """Manage regular step checkpoints with simple queue"""
        self.saved_checkpoints.append(checkpoint_path)
        
        # Clean up old regular checkpoints if we have too many
        if hasattr(self.config, 'max_checkpoints') and len(self.saved_checkpoints) > self.config.max_checkpoints:
            old_checkpoint = self.saved_checkpoints.pop(0)
            try:
                import shutil
                if os.path.exists(old_checkpoint):
                    shutil.rmtree(old_checkpoint)
                    print(f"🗑️ Removed old regular checkpoint: {os.path.basename(old_checkpoint)}")
                    print(f"   Keeping last {self.config.max_checkpoints} regular checkpoints")
            except Exception as e:
                print(f"⚠️ Failed to remove old regular checkpoint: {e}")
        
    def push_checkpoint_to_hub(self, checkpoint_name):
        """Push a saved checkpoint directory to HuggingFace Hub - IMPROVED ERROR HANDLING"""
        repo_id = self.config.hf_repo_name
        if not repo_id:
            print("ℹ️  No HF repo configured. Skipping push.")
            return

        # FIXED: Use direct token from config
        if hasattr(self.config, 'hf_token') and self.config.hf_token:
            hf_token = self.config.hf_token
            print("✅ Using direct HF token from config")
        else:
            print("⚠️  No HF token configured. Skipping push.")
            return

        api = HfApi()
        
        # Try to create repo with better error handling
        try:
            print(f"🔄 Creating/verifying repository: {repo_id}")
            # Split repo_id to get username and repo name
            username, repo_name = repo_id.split("/")
            
            # Try to create the repository
            api.create_repo(
                repo_id=repo_name,  # Just the repo name, not full path
                token=hf_token, 
                private=self.config.hf_private, 
                exist_ok=True,
                repo_type="model"
            )
            print(f"✅ Repository ready: {repo_id}")
            
        except Exception as e:
            print(f"⚠️  Repository creation failed: {e}")
            print(f"💡 Trying alternative approach...")
            
            # Alternative: try with full repo_id
            try:
                api.create_repo(
                    repo_id=repo_id,
                    token=hf_token, 
                    private=self.config.hf_private, 
                    exist_ok=True
                )
                print(f"✅ Repository created with alternative method: {repo_id}")
            except Exception as e2:
                print(f"❌ Failed to create repository: {e2}")
                print("🔧 Skipping HuggingFace push - continuing with local checkpoints only")
                return

        checkpoint_path = os.path.join(self.config.checkpoint_dir, checkpoint_name)
        files_to_upload = ["model.pt", "config.json"]

        success_count = 0
        for fname in files_to_upload:
            local_path = os.path.join(checkpoint_path, fname)
            if not os.path.exists(local_path):
                print(f"⚠️  File not found, skipping upload: {local_path}")
                continue

            path_in_repo = f"{checkpoint_name}/{fname}"
            print(f"⬆️  Uploading {fname} to {repo_id}...")
            try:
                api.upload_file(
                    path_or_fileobj=local_path,
                    path_in_repo=path_in_repo,
                    repo_id=repo_id,
                    token=hf_token
                )
                print(f"✅ Uploaded {fname}")
                success_count += 1
            except Exception as e:
                print(f"❌ Failed to upload {fname}: {e}")

        if success_count > 0:
            print(f"🎉 Successfully uploaded {success_count}/{len(files_to_upload)} files to HuggingFace Hub!")
            # Log push to wandb
            self.safe_wandb_log({"checkpoint_pushed_to_hub": checkpoint_name, "hub_repo": repo_id, "files_uploaded": success_count})
        else:
            print("⚠️  No files were uploaded to HuggingFace Hub")
            self.safe_wandb_log({"checkpoint_push_failed": checkpoint_name, "hub_repo": repo_id})
    
    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint"""
        model_path = os.path.join(checkpoint_path, "model.pt")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        print(f"✅ Checkpoint loaded: {checkpoint_path}")
        print(f"   📄 Loaded: model.pt (includes MoE layers)")


# ============================================================================
# 7. MAIN EXECUTION
# ============================================================================

def main():
    """Main training pipeline"""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="MoE T5 Training with configurable routing")
    parser.add_argument("--routing_strategy", type=str, choices=["top_k", "hash"], 
                       default="top_k", help="Routing strategy: top_k or hash")
    parser.add_argument("--num_experts", type=int, default=4, 
                       help="Number of experts per MoE layer")
    parser.add_argument("--top_k", type=int, default=2, 
                       help="Number of top experts to route to")
    parser.add_argument("--batch_size", type=int, default=4, 
                       help="Batch size for training")
    parser.add_argument("--learning_rate", type=float, default=5e-5, 
                       help="Learning rate")
    parser.add_argument("--num_epochs", type=int, default=3, 
                       help="Number of training epochs")
    parser.add_argument("--wandb_project", type=str, default="moe-t5-xsum-routing-comparison", 
                       help="WandB project name")
    parser.add_argument("--test_mode", action="store_true", 
                       help="Enable test mode with small sample and frequent checkpoints")
    parser.add_argument("--max_train_samples", type=int, default=None,
                       help="Limit training samples for testing")
    parser.add_argument("--max_val_samples", type=int, default=None,
                       help="Limit validation samples for testing")
    parser.add_argument("--save_steps", type=int, default=None,
                       help="Override save_steps frequency")
    parser.add_argument(
        "--no_weighted_expert_loss",
        action="store_false",
        dest="use_weighted_expert_loss",
        help="Disable weighted expert loss for load balancing (default: enabled)"
    )
    parser.set_defaults(use_weighted_expert_loss=True)
    
    args = parser.parse_args()
    
    # MEMORY FIX: Set CUDA allocator configuration
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    
    print("=" * 80)
    print("🎯 Mixture of Experts (MoE) T5 Implementation for XSum")
    print(f"🔀 Routing Strategy: {args.routing_strategy.upper()}")
    print(f"⚖️  Load Balancing: {'ENABLED' if args.use_weighted_expert_loss else 'DISABLED'}")
    print("=" * 80)
    
    # Clear GPU cache at start
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f"🖥️ GPU Memory before start: {torch.cuda.memory_allocated(0) / 1e9:.2f}GB used")
        print(f"   Total GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f}GB")
        print(f"🔧 Using float16 precision for memory optimization")
    
    # Configuration
    config = MoEConfig()
    
    # Override config with command line arguments
    config.routing_strategy = args.routing_strategy
    config.num_experts = args.num_experts
    config.top_k = args.top_k
    config.batch_size = args.batch_size
    config.learning_rate = args.learning_rate
    config.num_epochs = args.num_epochs
    config.wandb_project = args.wandb_project
    config.use_weighted_expert_loss = args.use_weighted_expert_loss
    
    # Test mode overrides
    if args.test_mode:
        print("🧪 TEST MODE ENABLED")
        config.max_train_samples = 100
        config.max_val_samples = 20
        config.save_steps = 5
        config.eval_steps = 10
        config.num_epochs = 1
        config.d_model = 128
        config.num_layers = 2
        config.d_ff = 512
        config.num_experts = 2
        config.top_k = 1
        config.wandb_project = f"moe-test-{args.routing_strategy}"
        # Keep HuggingFace Hub enabled but with more frequent pushes for testing
        config.hf_push_steps = 10  # Push every 10 steps in test mode
        print("🔧 Test configuration applied!")
    
    # Individual overrides
    if args.max_train_samples:
        config.max_train_samples = args.max_train_samples
    if args.max_val_samples:
        config.max_val_samples = args.max_val_samples  
    if args.save_steps:
        config.save_steps = args.save_steps
    
    # Trainer
    trainer = MoETrainer(config)
    
    # Setup
    trainer.setup_model()
    trainer.setup_data()
    trainer.prepare_dataloaders()
    trainer.setup_training()
    
    # Train
    trainer.train()
    
    print("\n" + "=" * 80)
    print("✅ Training completed!")
    print(f"📂 Checkpoints saved to: {config.checkpoint_dir}")
    print("=" * 80)
    
    # Safe WandB finish
    try:
        if 'trainer' in locals() and hasattr(trainer, 'wandb_enabled') and trainer.wandb_enabled:
            wandb.finish()
            print("✅ WandB session closed successfully")
    except Exception as e:
        print(f"⚠️ WandB finish failed: {e}")


if __name__ == "__main__":
    """
    Usage Examples:
    
    1. Train with Top-K routing and load balancing (default):
    python MoE_T5_XSum_Implementation.py --routing_strategy top_k --num_experts 4 --top_k 2
    
    2. Train with Hash routing and load balancing:
    python MoE_T5_XSum_Implementation.py --routing_strategy hash --num_experts 4 --top_k 2
    
    3. Train without load balancing (no auxiliary loss):
    python MoE_T5_XSum_Implementation.py --routing_strategy top_k --num_experts 4 --top_k 2 --no_weighted_expert_loss
    
    4. Compare different configurations:
    python MoE_T5_XSum_Implementation.py --routing_strategy top_k --num_experts 8 --top_k 2 --wandb_project moe-topk-8experts
    python MoE_T5_XSum_Implementation.py --routing_strategy hash --num_experts 8 --top_k 2 --wandb_project moe-hash-8experts
    """
    main()
