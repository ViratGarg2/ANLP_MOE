#!/usr/bin/env python3
"""
MoE T5 Model Evaluation Script
Evaluates the trained MoE T5 model on XSum test set and computes ROUGE scores
Saves detailed results including queries, model responses, and expected responses
"""

import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import argparse
from datetime import datetime
from tqdm import tqdm
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer
from huggingface_hub import HfApi
import nltk
from rouge_score import rouge_scorer
import re
from collections import Counter

# Download required NLTK data
try:
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    nltk.download("stopwords", quiet=True)
except Exception as e:
    print(f"Warning: Could not download NLTK data: {e}")

# Try importing additional metrics with graceful fallbacks
try:
    import sacrebleu
    BLEU_AVAILABLE = True
    print("✅ BLEU (sacrebleu) available")
except ImportError:
    BLEU_AVAILABLE = False
    print("⚠️ sacrebleu not available - BLEU scores will be skipped")

try:
    from bert_score import score as bert_score
    BERT_SCORE_AVAILABLE = True
    print("✅ BERTScore available")
except ImportError:
    BERT_SCORE_AVAILABLE = False
    print("⚠️ bert-score not available - BERTScore will be skipped")

try:
    import spacy
    # Try to load English model
    nlp = spacy.load("en_core_web_sm")
    SPACY_AVAILABLE = True
    print("✅ SpaCy available")
except (ImportError, OSError):
    SPACY_AVAILABLE = False
    print("⚠️ SpaCy not available - advanced extractiveness analysis will use basic fallback")

# Import the model classes from your implementation
# (Copy the essential classes here to avoid import issues)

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

class ExpertFFN(nn.Module):
    """Individual expert - a feed-forward network"""
    def __init__(self, d_model, d_ff, dropout_rate=0.1):
        super().__init__()
        self.wi = nn.Linear(d_model, d_ff)
        self.wo = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout_rate)
        self.activation = nn.ReLU()
        
    def forward(self, x):
        x = self.wi(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.wo(x)
        return x

class Router(nn.Module):
    """Router network that determines token-to-expert routing"""
    def __init__(self, d_model, num_experts, top_k=2, noise_std=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.noise_std = noise_std
        
        self.gate = nn.Linear(d_model, num_experts)
        self.noise_gate = nn.Linear(d_model, num_experts)
        
    def forward(self, x, training=True):
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        if x.device != device or x.dtype != dtype:
            x = x.to(device=device, dtype=dtype)
            
        logits = self.gate(x)
        
        if training:
            noise = torch.randn_like(logits) * self.noise_std
            logits_with_noise = logits + noise
        else:
            logits_with_noise = logits
            
        k = min(self.top_k, self.num_experts)
        top_scores, top_indices = torch.topk(logits_with_noise, k, dim=-1)
        top_indices = torch.clamp(top_indices, 0, self.num_experts - 1)
        
        gate_scores = F.softmax(logits, dim=-1)
        top_scores = F.softmax(top_scores, dim=-1)
        
        return gate_scores, top_indices, top_scores

class LoadBalancer:
    """Auxiliary loss to encourage balanced token distribution across experts"""
    @staticmethod
    def compute_aux_loss(gate_scores, top_indices, num_experts):
        num_tokens = gate_scores.size(0)
        
        expert_assignments = torch.zeros(
            num_tokens, num_experts,
            device=gate_scores.device,
            dtype=gate_scores.dtype
        )
        
        for i in range(top_indices.size(1)):
            expert_assignments.scatter_add_(
                1,
                top_indices[:, i:i+1],
                torch.ones(num_tokens, 1, device=gate_scores.device, dtype=gate_scores.dtype) / top_indices.size(1)
            )
        
        expert_load = expert_assignments.sum(dim=0) / num_tokens
        gate_importance = gate_scores.mean(dim=0)
        aux_loss = torch.mean(expert_load * gate_importance) * num_experts

        return aux_loss, expert_load

class MoELayer(nn.Module):
    """Mixture of Experts Layer"""
    def __init__(self, d_model, d_ff, num_experts=8, top_k=2, dropout_rate=0.1, routing_strategy="top_k"):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.routing_strategy = routing_strategy
        
        self.experts = nn.ModuleList([
            ExpertFFN(d_model, d_ff, dropout_rate)
            for _ in range(num_experts)
        ])
        
        self.router = Router(d_model, num_experts, top_k)
        self.load_balancer = LoadBalancer()
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout_rate)
        
    def forward(self, hidden_states, training=True):
        batch_size, seq_len, d_model = hidden_states.shape
        
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        if hidden_states.device != device or hidden_states.dtype != dtype:
            hidden_states = hidden_states.to(device=device, dtype=dtype)
        
        hidden_states_flat = hidden_states.reshape(-1, d_model)
        normalized_states = self.layer_norm(hidden_states_flat)
        
        gate_scores, top_indices, top_scores = self.router(normalized_states, training=training)
        aux_loss, expert_load = self.load_balancer.compute_aux_loss(gate_scores, top_indices, self.num_experts)
        
        num_tokens = hidden_states_flat.size(0)
        output = torch.zeros_like(hidden_states_flat)
        
        for expert_idx in range(self.num_experts):
            expert_mask = (top_indices == expert_idx).any(dim=1)
            
            if expert_mask.sum() > 0:
                expert_input = hidden_states_flat[expert_mask]
                expert_output = self.experts[expert_idx](expert_input)
                
                if top_indices.size(1) == 1:
                    expert_scores = top_scores[expert_mask, 0]
                else:
                    expert_scores = torch.zeros(
                        expert_mask.sum(),
                        device=hidden_states_flat.device,
                        dtype=hidden_states_flat.dtype
                    )
                    
                    expert_token_indices = torch.where(expert_mask)[0]
                    
                    for k in range(top_indices.size(1)):
                        if k < top_indices.size(1) and expert_token_indices.size(0) > 0:
                            expert_at_k = (top_indices[expert_token_indices, k] == expert_idx)
                            if expert_at_k.any():
                                valid_indices = expert_token_indices[expert_at_k]
                                if valid_indices.size(0) > 0 and k < top_scores.size(1):
                                    expert_scores[expert_at_k] = top_scores[valid_indices, k]
                
                expert_output = expert_output * expert_scores.unsqueeze(1)
                output[expert_mask] += expert_output
        
        output = output.reshape(batch_size, seq_len, d_model)
        output = hidden_states + self.dropout(output)

        return output, aux_loss, expert_load

class TransformerBlock(nn.Module):
    """Transformer block with MoE FFN"""
    def __init__(self, d_model, num_heads, d_ff, num_experts=8, top_k=2, dropout=0.1, routing_strategy="top_k"):
        super().__init__()
        
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        
        self.moe_ffn = MoELayer(d_model, d_ff, num_experts, top_k, dropout, routing_strategy)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None, training=True):
        attn_out = self.attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_out))
        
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
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        
        self.encoder_layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, num_experts, top_k, dropout, routing_strategy)
            for _ in range(num_layers)
        ])
        
        self.decoder_layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, num_experts, top_k, dropout, routing_strategy)
            for _ in range(num_layers)
        ])
        
        self.output_projection = nn.Linear(d_model, vocab_size)
        
        self.init_weights()
        
    def init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.xavier_uniform_(module.weight)
                
    def forward(self, input_ids, decoder_input_ids=None, labels=None, attention_mask=None):
        batch_size, seq_len = input_ids.shape
        
        input_ids = torch.clamp(input_ids, 0, self.vocab_size - 1)
        
        encoder_embed = self.embedding(input_ids) * math.sqrt(self.d_model)
        encoder_embed = self.pos_encoding(encoder_embed)
        
        encoder_out = encoder_embed
        total_aux_loss = 0
        total_expert_loads = []
        
        for layer in self.encoder_layers:
            encoder_out, aux_loss, expert_load = layer(encoder_out, attention_mask, training=self.training)
            total_aux_loss += aux_loss
            total_expert_loads.append(expert_load)
            
        if decoder_input_ids is None:
            return {
                'encoder_last_hidden_state': encoder_out,
                'aux_loss': total_aux_loss,
                'expert_loads': total_expert_loads
            }
        
        decoder_input_ids = torch.clamp(decoder_input_ids, 0, self.vocab_size - 1)
        decoder_input_ids = torch.where(decoder_input_ids == -100, 0, decoder_input_ids)
        
        decoder_embed = self.embedding(decoder_input_ids) * math.sqrt(self.d_model)
        decoder_embed = self.pos_encoding(decoder_embed)
        
        decoder_out = decoder_embed
        
        for layer in self.decoder_layers:
            decoder_out, aux_loss, expert_load = layer(decoder_out, training=self.training)
            total_aux_loss += aux_loss
            total_expert_loads.append(expert_load)
        
        logits = self.output_projection(decoder_out)
        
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
    
    def generate(self, input_ids, max_length=50, pad_token_id=0, eos_token_id=1, tokenizer=None):
        """Simple greedy generation - EXACT copy from original MoE T5 implementation"""
        self.eval()
        batch_size = input_ids.size(0)
        
        # Encode input
        encoder_out = self.forward(input_ids)['encoder_last_hidden_state']
        
        # Start with pad token - EXACTLY as in original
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

class MoEEvaluator:
    """Evaluator for MoE models"""
    
    def __init__(self, model_config, checkpoint_path=None, hf_repo=None, device=None):
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_config = model_config
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained("t5-small")
        
        # Load model
        self.model = self.load_model(checkpoint_path, hf_repo)
        
        # Initialize ROUGE scorer with comprehensive metrics
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL', 'rougeLsum'], use_stemmer=True)
        
        print(f"✅ MoE Evaluator initialized")
        print(f"   Device: {self.device}")
        print(f"   Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
    def load_model(self, checkpoint_path=None, hf_repo=None):
        """Load model from local checkpoint or HuggingFace"""
        
        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"📂 Loading model from local checkpoint: {checkpoint_path}")
            # Load config
            config_path = os.path.join(checkpoint_path, "config.json")
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    config_data = json.load(f)
                    print(f"✅ Loaded config: {config_data}")
            
            # Initialize model
            model = EncoderDecoderTransformer(
                vocab_size=self.model_config.get('vocab_size', len(self.tokenizer)),
                d_model=self.model_config.get('d_model', 512),
                num_heads=self.model_config.get('num_heads', 8),
                num_layers=self.model_config.get('num_layers', 6),
                d_ff=self.model_config.get('d_ff', 2048),
                num_experts=self.model_config.get('num_experts', 4),
                top_k=self.model_config.get('top_k', 2),
                max_len=self.model_config.get('max_len', 1024),
                dropout=0.1,
                routing_strategy=self.model_config.get('routing_strategy', "top_k")
            )
            
            # Load state dict
            model_path = os.path.join(checkpoint_path, "model.pt")
            state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
            model.load_state_dict(state_dict)
            print(f"✅ Model loaded from {model_path}")
            
            # Debug model info
            total_params = sum(p.numel() for p in model.parameters())
            print(f"📊 Model parameters: {total_params:,}")
            
        elif hf_repo:
            print(f"🤗 Loading model from HuggingFace: {hf_repo}")
            
            try:
                from huggingface_hub import hf_hub_download, list_repo_files
                
                # List available files in the repo
                try:
                    repo_files = list_repo_files(hf_repo)
                    print(f"📁 Available files in repo: {repo_files}")
                    
                    # Look for checkpoint directories
                    checkpoint_dirs = [f for f in repo_files if '/' in f and f.endswith('.pt')]
                    if not checkpoint_dirs:
                        checkpoint_dirs = [f for f in repo_files if 'model.pt' in f]
                    
                    print(f"🎯 Found model files: {checkpoint_dirs}")
                    
                except Exception as e:
                    print(f"⚠️ Could not list repo files: {e}")
                    checkpoint_dirs = []
                
                # Try to find the best checkpoint or latest
                best_checkpoint_dir = "step_4000"
                if checkpoint_dirs:
                    # Look for best model first
                    best_files = [f for f in checkpoint_dirs if 'best_model' in f or 'step_4000' in f]
                    if best_files:
                        best_checkpoint_dir = best_files[0].split('/')[0] if '/' in best_files[0] else None
                    else:
                        # Use the first available
                        best_checkpoint_dir = checkpoint_dirs[0].split('/')[0] if '/' in checkpoint_dirs[0] else None
                
                if not best_checkpoint_dir:
                    # Try common checkpoint directory names
                    for common_name in ['step_4000','best_model_step_4000', 'best_model_step_2000', 'final_model']:
                        try:
                            # Try to download config.json to see if this checkpoint exists
                            config_file = hf_hub_download(
                                repo_id=hf_repo,
                                filename=f"{common_name}/config.json",
                                cache_dir="./hf_cache"
                            )
                            best_checkpoint_dir = common_name
                            print(f"✅ Found checkpoint: {common_name}")
                            break
                        except Exception:
                            continue
                
                if not best_checkpoint_dir:
                    raise ValueError(f"No valid checkpoints found in {hf_repo}")
                
                # Download model files
                print(f"📥 Downloading model files from {best_checkpoint_dir}...")
                
                # Download model.pt
                model_file = hf_hub_download(
                    repo_id=hf_repo,
                    filename=f"{best_checkpoint_dir}/model.pt",
                    cache_dir="./hf_cache"
                )
                
                # Download config.json  
                config_file = hf_hub_download(
                    repo_id=hf_repo,
                    filename=f"{best_checkpoint_dir}/config.json",
                    cache_dir="./hf_cache"
                )
                
                # Load config
                with open(config_file, 'r') as f:
                    config_data = json.load(f)
                    print(f"✅ Loaded config from HF: {config_data}")
                
                # Update model config with checkpoint data
                if config_data:
                    self.model_config.update({
                        'num_experts': config_data.get('num_experts', self.model_config.get('num_experts', 4)),
                        'top_k': config_data.get('top_k', self.model_config.get('top_k', 2)),
                        'd_model': config_data.get('d_model', self.model_config.get('d_model', 512)),
                        'd_ff': config_data.get('d_ff', self.model_config.get('d_ff', 2048)),
                        'num_layers': config_data.get('num_layers', self.model_config.get('num_layers', 6)),
                        'vocab_size': config_data.get('vocab_size', self.model_config.get('vocab_size', len(self.tokenizer))),
                        'routing_strategy': config_data.get('routing_strategy', self.model_config.get('routing_strategy', "top_k")),
                    })
                
                # Initialize model with updated config
                model = EncoderDecoderTransformer(
                    vocab_size=self.model_config['vocab_size'],
                    d_model=self.model_config['d_model'],
                    num_heads=self.model_config['num_heads'],
                    num_layers=self.model_config['num_layers'],
                    d_ff=self.model_config['d_ff'],
                    num_experts=self.model_config['num_experts'],
                    top_k=self.model_config['top_k'],
                    max_len=self.model_config['max_len'],
                    dropout=0.1,
                    routing_strategy=self.model_config['routing_strategy']
                )
                
                # Load state dict
                state_dict = torch.load(model_file, map_location=self.device, weights_only=True)
                model.load_state_dict(state_dict)
                print(f"✅ Model loaded from HuggingFace: {hf_repo}/{best_checkpoint_dir}")
                
                # Debug model info
                total_params = sum(p.numel() for p in model.parameters())
                print(f"📊 Model parameters: {total_params:,}")
                
            except Exception as e:
                print(f"❌ Failed to load from HuggingFace: {e}")
                print(f"💡 Make sure the repo exists and contains valid checkpoints")
                raise e
        else:
            raise ValueError("Either checkpoint_path or hf_repo must be provided")
        
        model = model.to(self.device)
        model.eval()
        return model
    
    def preprocess_batch(self, documents, summaries=None, max_input_length=512, max_target_length=128):
        """Preprocess a batch of documents"""
        
        # Add prefix
        inputs = [f"summarize: {doc}" for doc in documents]
        
        # Tokenize inputs
        model_inputs = self.tokenizer(
            inputs,
            max_length=max_input_length,
            truncation=True,
            padding=True,
            return_tensors="pt"
        )
        
        result = {
            'input_ids': model_inputs['input_ids'].to(self.device),
            'attention_mask': model_inputs['attention_mask'].to(self.device)
        }
        
        # Tokenize targets if provided
        if summaries:
            targets = self.tokenizer(
                summaries,
                max_length=max_target_length,
                truncation=True,
                padding=True,
                return_tensors="pt"
            )
            result['target_ids'] = targets['input_ids'].to(self.device)
        
        return result
    
    def generate_summaries(self, input_ids, attention_mask, max_length=128):
        """Generate summaries using the model - matching original MoE T5 implementation"""
        
        print(f"🔄 Generating summaries for batch of size {input_ids.size(0)}...")
        
        try:
            # Use the model's built-in generate method (matches original implementation)
            with torch.no_grad():
                generated_ids = self.model.generate(
                    input_ids=input_ids,
                    max_length=max_length,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
                
            print(f"✅ Generation completed using model.generate(). Shape: {generated_ids.shape}")
                
        except Exception as e:
            print(f"⚠️ Model generate method failed: {e}")
            print(f"🔄 Falling back to manual generation...")
            
            # Fallback: manual generation matching original style
            generated_ids = self._manual_generate_original_style(input_ids, max_length)
        
        # Decode generated summaries
        summaries = []
        for i, ids in enumerate(generated_ids):
            # Remove pad tokens and decode
            ids = ids[ids != self.tokenizer.pad_token_id]
            summary = self.tokenizer.decode(ids, skip_special_tokens=True)
            
            # Debug: log first few summaries
            if i < 3:
                print(f"📝 Sample {i}: '{summary[:100]}{'...' if len(summary) > 100 else ''}'")
            
            summaries.append(summary)
        
        print(f"✅ Decoded {len(summaries)} summaries")
        return summaries
    
    def _manual_generate_original_style(self, input_ids, max_length=128):
        """Manual generation matching original MoE T5 implementation"""
        self.model.eval()
        batch_size = input_ids.size(0)
        device = input_ids.device
        
        # Encode input - get encoder outputs first
        with torch.no_grad():
            # Get encoder outputs using forward pass
            encoder_outputs = self.model.forward(input_ids)
            if isinstance(encoder_outputs, dict):
                encoder_out = encoder_outputs.get('encoder_last_hidden_state', encoder_outputs)
            else:
                encoder_out = encoder_outputs
        
        # Start with pad token (matching original)
        generated = torch.full((batch_size, 1), self.tokenizer.pad_token_id, device=device)
        
        with torch.no_grad():
            for step in range(max_length):
                try:
                    # Decode using embedding and positional encoding
                    decoder_embed = self.model.embedding(generated) * math.sqrt(self.model.d_model)
                    decoder_out = self.model.pos_encoding(decoder_embed)
                    
                    # Pass through decoder layers
                    for layer in self.model.decoder_layers:
                        decoder_out, _, _ = layer(decoder_out, training=False)
                    
                    # Get logits from output projection
                    logits = self.model.output_projection(decoder_out)
                    
                    # Get next token (greedy decoding)
                    next_token_logits = logits[:, -1, :]
                    next_tokens = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                    
                    # Append to generated sequence
                    generated = torch.cat([generated, next_tokens], dim=1)
                    
                    # Check for EOS token (early stopping)
                    if torch.all(next_tokens == self.tokenizer.eos_token_id):
                        print(f"✅ Manual generation: EOS reached at step {step}")
                        break
                        
                except Exception as e:
                    print(f"⚠️ Manual generation error at step {step}: {e}")
                    break
                    
        return generated
    
    def compute_rouge_scores(self, generated_summaries, reference_summaries):
        """Compute ROUGE scores including ROUGE-N, ROUGE-L, and ROUGE-LSum"""
        
        scores = {
            'rouge1': {'precision': [], 'recall': [], 'fmeasure': []},
            'rouge2': {'precision': [], 'recall': [], 'fmeasure': []},
            'rougeL': {'precision': [], 'recall': [], 'fmeasure': []},
            'rougeLsum': {'precision': [], 'recall': [], 'fmeasure': []}
        }
        
        # Initialize ROUGE scorer with additional metrics
        rouge_scorer_extended = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL', 'rougeLsum'], 
            use_stemmer=True
        )
        
        for gen, ref in zip(generated_summaries, reference_summaries):
            try:
                rouge_scores = rouge_scorer_extended.score(ref, gen)
                
                for rouge_type in scores:
                    if rouge_type in rouge_scores:
                        scores[rouge_type]['precision'].append(rouge_scores[rouge_type].precision)
                        scores[rouge_type]['recall'].append(rouge_scores[rouge_type].recall)
                        scores[rouge_type]['fmeasure'].append(rouge_scores[rouge_type].fmeasure)
                    else:
                        # Fallback for missing scores
                        scores[rouge_type]['precision'].append(0.0)
                        scores[rouge_type]['recall'].append(0.0)
                        scores[rouge_type]['fmeasure'].append(0.0)
                        
            except Exception as e:
                print(f"⚠️ ROUGE computation failed for one sample: {e}")
                # Add zero scores for failed computation
                for rouge_type in scores:
                    scores[rouge_type]['precision'].append(0.0)
                    scores[rouge_type]['recall'].append(0.0)
                    scores[rouge_type]['fmeasure'].append(0.0)
        
        # Compute averages
        avg_scores = {}
        for rouge_type in scores:
            avg_scores[rouge_type] = {
                'precision': np.mean(scores[rouge_type]['precision']),
                'recall': np.mean(scores[rouge_type]['recall']),
                'fmeasure': np.mean(scores[rouge_type]['fmeasure'])
            }
        
        return avg_scores, scores
    
    def compute_bleu_scores(self, generated_summaries, reference_summaries):
        """Compute BLEU scores using sacrebleu"""
        if not BLEU_AVAILABLE:
            return {'bleu': 0.0, 'bleu_1': 0.0, 'bleu_2': 0.0, 'bleu_3': 0.0, 'bleu_4': 0.0}
        
        try:
            # Compute corpus-level BLEU
            bleu_score = sacrebleu.corpus_bleu(generated_summaries, [reference_summaries])
            
            # Compute individual n-gram BLEU scores
            bleu_1 = sacrebleu.corpus_bleu(generated_summaries, [reference_summaries], force=True, max_ngram_order=1)
            bleu_2 = sacrebleu.corpus_bleu(generated_summaries, [reference_summaries], force=True, max_ngram_order=2)
            bleu_3 = sacrebleu.corpus_bleu(generated_summaries, [reference_summaries], force=True, max_ngram_order=3)
            bleu_4 = sacrebleu.corpus_bleu(generated_summaries, [reference_summaries], force=True, max_ngram_order=4)
            
            return {
                'bleu': bleu_score.score,
                'bleu_1': bleu_1.score,
                'bleu_2': bleu_2.score,
                'bleu_3': bleu_3.score,
                'bleu_4': bleu_4.score
            }
            
        except Exception as e:
            print(f"⚠️ BLEU computation failed: {e}")
            return {'bleu': 0.0, 'bleu_1': 0.0, 'bleu_2': 0.0, 'bleu_3': 0.0, 'bleu_4': 0.0}
    
    def compute_bert_scores(self, generated_summaries, reference_summaries):
        """Compute BERTScore"""
        if not BERT_SCORE_AVAILABLE:
            return {'bert_precision': 0.0, 'bert_recall': 0.0, 'bert_f1': 0.0}
        
        try:
            P, R, F1 = bert_score(generated_summaries, reference_summaries, lang="en", verbose=False)
            
            return {
                'bert_precision': P.mean().item(),
                'bert_recall': R.mean().item(),
                'bert_f1': F1.mean().item()
            }
            
        except Exception as e:
            print(f"⚠️ BERTScore computation failed: {e}")
            return {'bert_precision': 0.0, 'bert_recall': 0.0, 'bert_f1': 0.0}
    
    def compute_compression_ratio(self, documents, generated_summaries):
        """Compute compression ratio - ratio of summary length to document length"""
        compression_ratios = []
        
        for doc, summary in zip(documents, generated_summaries):
            try:
                # Tokenize to get word counts
                doc_tokens = nltk.word_tokenize(doc.lower())
                summary_tokens = nltk.word_tokenize(summary.lower())
                
                doc_length = len(doc_tokens)
                summary_length = len(summary_tokens)
                
                # Avoid division by zero
                if doc_length > 0:
                    compression_ratio = summary_length / doc_length
                else:
                    compression_ratio = 0.0
                    
                compression_ratios.append(compression_ratio)
                
            except Exception as e:
                print(f"⚠️ Compression ratio computation failed for one sample: {e}")
                compression_ratios.append(0.0)
        
        return {
            'avg_compression_ratio': np.mean(compression_ratios),
            'std_compression_ratio': np.std(compression_ratios),
            'min_compression_ratio': np.min(compression_ratios),
            'max_compression_ratio': np.max(compression_ratios)
        }
    
    def compute_extractiveness_scores(self, documents, generated_summaries):
        """Compute extractiveness scores - how much of the summary comes directly from the source"""
        extractiveness_scores = []
        
        for doc, summary in zip(documents, generated_summaries):
            try:
                if SPACY_AVAILABLE:
                    # Advanced extractiveness using SpaCy
                    extractiveness = self._compute_extractiveness_advanced(doc, summary)
                else:
                    # Basic extractiveness using simple n-gram overlap
                    extractiveness = self._compute_extractiveness_basic(doc, summary)
                    
                extractiveness_scores.append(extractiveness)
                
            except Exception as e:
                print(f"⚠️ Extractiveness computation failed for one sample: {e}")
                extractiveness_scores.append(0.0)
        
        return {
            'avg_extractiveness': np.mean(extractiveness_scores),
            'std_extractiveness': np.std(extractiveness_scores),
            'min_extractiveness': np.min(extractiveness_scores),
            'max_extractiveness': np.max(extractiveness_scores)
        }
    
    def _compute_extractiveness_advanced(self, document, summary):
        """Advanced extractiveness computation using SpaCy"""
        try:
            doc_processed = nlp(document.lower())
            summary_processed = nlp(summary.lower())
            
            # Extract meaningful phrases (noun phrases, named entities)
            doc_phrases = set()
            summary_phrases = set()
            
            # Add noun phrases
            for chunk in doc_processed.noun_chunks:
                if len(chunk.text.split()) >= 2:  # Multi-word phrases
                    doc_phrases.add(chunk.text.strip())
                    
            for chunk in summary_processed.noun_chunks:
                if len(chunk.text.split()) >= 2:
                    summary_phrases.add(chunk.text.strip())
            
            # Add named entities
            for ent in doc_processed.ents:
                doc_phrases.add(ent.text.lower().strip())
                
            for ent in summary_processed.ents:
                summary_phrases.add(ent.text.lower().strip())
            
            # Compute overlap
            if len(summary_phrases) > 0:
                overlap = len(summary_phrases.intersection(doc_phrases))
                extractiveness = overlap / len(summary_phrases)
            else:
                extractiveness = 0.0
                
            return extractiveness
            
        except Exception as e:
            print(f"⚠️ Advanced extractiveness failed, falling back to basic: {e}")
            return self._compute_extractiveness_basic(document, summary)
    
    def _compute_extractiveness_basic(self, document, summary):
        """Basic extractiveness computation using n-gram overlap"""
        try:
            # Tokenize and clean
            doc_tokens = nltk.word_tokenize(document.lower())
            summary_tokens = nltk.word_tokenize(summary.lower())
            
            # Remove stopwords
            try:
                from nltk.corpus import stopwords
                stop_words = set(stopwords.words('english'))
                doc_tokens = [token for token in doc_tokens if token not in stop_words and token.isalpha()]
                summary_tokens = [token for token in summary_tokens if token not in stop_words and token.isalpha()]
            except:
                # If stopwords not available, just filter alphabetic tokens
                doc_tokens = [token for token in doc_tokens if token.isalpha()]
                summary_tokens = [token for token in summary_tokens if token.isalpha()]
            
            if len(summary_tokens) == 0:
                return 0.0
            
            # Compute bigram and trigram overlap
            doc_bigrams = set(zip(doc_tokens, doc_tokens[1:]))
            summary_bigrams = set(zip(summary_tokens, summary_tokens[1:]))
            
            doc_trigrams = set(zip(doc_tokens, doc_tokens[1:], doc_tokens[2:]))
            summary_trigrams = set(zip(summary_tokens, summary_tokens[1:], summary_tokens[2:]))
            
            # Compute overlap ratios
            bigram_overlap = 0
            if len(summary_bigrams) > 0:
                bigram_overlap = len(summary_bigrams.intersection(doc_bigrams)) / len(summary_bigrams)
            
            trigram_overlap = 0
            if len(summary_trigrams) > 0:
                trigram_overlap = len(summary_trigrams.intersection(doc_trigrams)) / len(summary_trigrams)
            
            # Weighted average (trigrams are more indicative of extractiveness)
            extractiveness = 0.3 * bigram_overlap + 0.7 * trigram_overlap
            
            return extractiveness
            
        except Exception as e:
            print(f"⚠️ Basic extractiveness failed: {e}")
            return 0.0
    
    def test_single_generation(self):
        """Test generation with a simple example"""
        
        print("🧪 Testing single generation...")
        
        # Use EXACT preprocessing as in training
        test_article = "The quick brown fox jumps over the lazy dog. This is a simple test article to verify that the model can generate text."
        test_input = f"summarize: {test_article}"  # Add prefix exactly as in training
        
        print(f"📄 Input text: {test_input}")
        
        # Tokenize exactly as in training
        inputs = self.tokenizer(
            test_input,
            max_length=512,  # max_input_length from training
            truncation=True,
            padding=False,   # No padding for single sample
            return_tensors='pt'
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        print(f"� Input shape: {inputs['input_ids'].shape}")
        print(f"🔢 Input tokens: {inputs['input_ids'][0].tolist()}")
        
        # Debug tokenizer special tokens
        print(f"🔍 Tokenizer info:")
        print(f"   pad_token_id: {self.tokenizer.pad_token_id}")
        print(f"   eos_token_id: {self.tokenizer.eos_token_id}")
        print(f"   bos_token_id: {getattr(self.tokenizer, 'bos_token_id', None)}")
        print(f"   vocab_size: {len(self.tokenizer)}")
        
        # Test direct model generate method first
        print("🔧 Testing model.generate() directly...")
        try:
            with torch.no_grad():
                generated_ids = self.model.generate(
                    input_ids=inputs['input_ids'],
                    max_length=50,
                    pad_token_id=self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0,
                    eos_token_id=self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 1
                )
            
            print(f"🔢 Direct generation shape: {generated_ids.shape}")
            print(f"🔢 Generated tokens: {generated_ids[0].tolist()}")
            
            # Decode step by step to debug
            for i, token_id in enumerate(generated_ids[0].tolist()):
                if i < 10:  # Show first 10 tokens
                    token_text = self.tokenizer.decode([token_id])
                    print(f"   Token {i}: {token_id} -> '{token_text}'")
            
            # Decode without removing pad tokens to see full output
            full_text = self.tokenizer.decode(generated_ids[0], skip_special_tokens=False)
            clean_text = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
            
            print(f"🔍 Full generated text: '{full_text}'")
            print(f"🔍 Clean generated text: '{clean_text}'")
            
            if len(clean_text.strip()) > 0:
                print(f"✅ Direct generation successful!")
                return clean_text
            else:
                print(f"⚠️ Direct generation produced empty text")
                
        except Exception as e:
            print(f"❌ Direct generation failed: {e}")
            import traceback
            traceback.print_exc()
        
        return ""
    
    def evaluate_dataset(self, dataset, batch_size=8, max_samples=None, save_results=True, output_dir="./evaluation_results"):
        """Evaluate model on a dataset"""
        
        print(f"🔍 Starting evaluation on dataset...")
        
        # First test with a simple generation
        try:
            test_summary = self.test_single_generation()
            if not test_summary or test_summary.strip() == "":
                print("⚠️ Test generation failed - model may not be working correctly")
                print("🔧 This might indicate issues with model weights or generation pipeline")
                return None
        except Exception as e:
            print(f"⚠️ Test generation error: {e}")
            return None
        
        print(f"   Dataset size: {len(dataset)}")
        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))
            print(f"   Evaluating on: {len(dataset)} samples")
        
        # Create output directory
        if save_results:
            os.makedirs(output_dir, exist_ok=True)
        
        all_results = []
        all_generated_summaries = []
        all_reference_summaries = []
        
        # Process in batches
        num_batches = (len(dataset) + batch_size - 1) // batch_size
        
        for i in tqdm(range(0, len(dataset), batch_size), desc="Evaluating"):
            batch_data = dataset[i:i+batch_size]
            
            # Handle both single item and batch
            if isinstance(batch_data['document'], str):
                documents = [batch_data['document']]
                summaries = [batch_data['summary']]
            else:
                documents = batch_data['document']
                summaries = batch_data['summary']
            
            # Preprocess
            batch_inputs = self.preprocess_batch(documents, summaries)
            
            # Generate summaries
            generated_summaries = self.generate_summaries(
                batch_inputs['input_ids'],
                batch_inputs['attention_mask'],
                max_length=128
            )
            
            # Store results
            for j, (doc, gen_sum, ref_sum) in enumerate(zip(documents, generated_summaries, summaries)):
                result = {
                    'sample_id': i + j,
                    'document': doc,
                    'generated_summary': gen_sum,
                    'reference_summary': ref_sum
                }
                all_results.append(result)
                all_generated_summaries.append(gen_sum)
                all_reference_summaries.append(ref_sum)
        
        # Compute comprehensive evaluation metrics
        print(f"📊 Computing comprehensive evaluation metrics...")
        
        # ROUGE scores
        print(f"   � Computing ROUGE scores...")
        avg_rouge_scores, detailed_rouge_scores = self.compute_rouge_scores(
            all_generated_summaries, 
            all_reference_summaries
        )
        
        # BLEU scores
        print(f"   📈 Computing BLEU scores...")
        bleu_scores = self.compute_bleu_scores(
            all_generated_summaries,
            all_reference_summaries
        )
        
        # BERTScore
        print(f"   📈 Computing BERTScore...")
        bert_scores = self.compute_bert_scores(
            all_generated_summaries,
            all_reference_summaries
        )
        
        # Compression ratio
        print(f"   📈 Computing compression ratios...")
        documents_list = [result['document'] for result in all_results]
        compression_scores = self.compute_compression_ratio(
            documents_list,
            all_generated_summaries
        )
        
        # Extractiveness scores
        print(f"   📈 Computing extractiveness scores...")
        extractiveness_scores = self.compute_extractiveness_scores(
            documents_list,
            all_generated_summaries
        )
        
        # Compile all metrics
        all_metrics = {
            'rouge_scores': avg_rouge_scores,
            'bleu_scores': bleu_scores,
            'bert_scores': bert_scores,
            'compression_scores': compression_scores,
            'extractiveness_scores': extractiveness_scores
        }
        
        # Print comprehensive results
        print(f"\n✅ Comprehensive Evaluation Results:")
        print(f"   Samples evaluated: {len(all_results)}")
        
        print(f"\n📈 ROUGE Scores:")
        for rouge_type, scores in avg_rouge_scores.items():
            print(f"   {rouge_type.upper()}:")
            print(f"     Precision: {scores['precision']:.4f}")
            print(f"     Recall:    {scores['recall']:.4f}")
            print(f"     F1:        {scores['fmeasure']:.4f}")
        
        print(f"\n📈 BLEU Scores:")
        for bleu_type, score in bleu_scores.items():
            print(f"   {bleu_type.upper()}: {score:.4f}")
        
        print(f"\n📈 BERTScore:")
        for bert_type, score in bert_scores.items():
            print(f"   {bert_type.replace('_', ' ').title()}: {score:.4f}")
        
        print(f"\n📈 Compression Metrics:")
        for comp_type, score in compression_scores.items():
            print(f"   {comp_type.replace('_', ' ').title()}: {score:.4f}")
        
        print(f"\n📈 Extractiveness Metrics:")
        for ext_type, score in extractiveness_scores.items():
            print(f"   {ext_type.replace('_', ' ').title()}: {score:.4f}")
        
        # Save results
        if save_results:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Save detailed results with all metrics
            results_file = os.path.join(output_dir, f"evaluation_results_{timestamp}.json")
            with open(results_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'metadata': {
                        'timestamp': timestamp,
                        'model_config': self.model_config,
                        'dataset_size': len(all_results),
                        'evaluation_date': datetime.now().isoformat(),
                        'metrics_computed': {
                            'rouge': True,
                            'bleu': BLEU_AVAILABLE,
                            'bert_score': BERT_SCORE_AVAILABLE,
                            'compression': True,
                            'extractiveness': True,
                            'spacy_available': SPACY_AVAILABLE
                        }
                    },
                    'comprehensive_metrics': all_metrics,
                    'detailed_results': all_results
                }, f, indent=2, ensure_ascii=False)
            
            # Save summary with all metrics
            summary_file = os.path.join(output_dir, f"evaluation_summary_{timestamp}.json")
            with open(summary_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'timestamp': timestamp,
                    'dataset_size': len(all_results),
                    'model_config': self.model_config,
                    'comprehensive_metrics': all_metrics,
                    'metrics_availability': {
                        'rouge': True,
                        'bleu': BLEU_AVAILABLE,
                        'bert_score': BERT_SCORE_AVAILABLE,
                        'compression': True,
                        'extractiveness': True,
                        'spacy_available': SPACY_AVAILABLE
                    }
                }, f, indent=2)
            
            print(f"\n💾 Results saved:")
            print(f"   Detailed: {results_file}")
            print(f"   Summary:  {summary_file}")
        
        return {
            'comprehensive_metrics': all_metrics,
            'detailed_results': all_results,
            'num_samples': len(all_results)
        }

def find_best_local_checkpoint(base_dir="./checkpoints"):
    """Find the best available local checkpoint"""
    import os
    
    if not os.path.exists(base_dir):
        print(f"📁 Checkpoint directory not found: {base_dir}")
        return None
    
    # Priority order: best_model_step_X > step_X (higher step numbers first)
    potential_checkpoints = []
    
    for item in os.listdir(base_dir):
        checkpoint_path = os.path.join(base_dir, item)
        if os.path.isdir(checkpoint_path):
            model_file = os.path.join(checkpoint_path, "model.pt")
            if os.path.exists(model_file):
                # Extract step number for sorting
                if "best_model_step_" in item:
                    step_num = int(item.replace("best_model_step_", ""))
                    potential_checkpoints.append((step_num, checkpoint_path, "best"))
                elif "step_" in item:
                    step_num = int(item.replace("step_", ""))
                    potential_checkpoints.append((step_num, checkpoint_path, "regular"))
    
    if not potential_checkpoints:
        print(f"📁 No valid checkpoints found in {base_dir}")
        return None
    
    # Sort by priority: best models first, then by step number (descending)
    potential_checkpoints.sort(key=lambda x: (x[2] == "regular", -x[0]))
    
    best_checkpoint = potential_checkpoints[0][1]
    print(f"🎯 Available checkpoints:")
    for step, path, type_name in potential_checkpoints[:5]:  # Show top 5
        marker = "👑" if path == best_checkpoint else "📁"
        print(f"   {marker} {os.path.basename(path)} (step {step}, {type_name})")
    
    return best_checkpoint

def install_missing_packages():
    """Install missing packages for comprehensive evaluation"""
    import subprocess
    import sys
    
    packages_to_install = []
    
    if not BLEU_AVAILABLE:
        packages_to_install.append("sacrebleu")
        
    if not BERT_SCORE_AVAILABLE:
        packages_to_install.append("bert-score")
        
    if not SPACY_AVAILABLE:
        packages_to_install.extend(["spacy"])
    
    if packages_to_install:
        print(f"\n📦 Installing missing packages for comprehensive evaluation...")
        for package in packages_to_install:
            try:
                print(f"   Installing {package}...")
                subprocess.check_call([sys.executable, "-m", "pip", "install", package])
                print(f"   ✅ {package} installed successfully")
            except subprocess.CalledProcessError as e:
                print(f"   ⚠️ Failed to install {package}: {e}")
        
        # Special handling for spacy model
        if "spacy" in packages_to_install:
            try:
                print(f"   Downloading SpaCy English model...")
                subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
                print(f"   ✅ SpaCy English model downloaded successfully")
            except subprocess.CalledProcessError as e:
                print(f"   ⚠️ Failed to download SpaCy model: {e}")
                print(f"   💡 You can manually install it with: python -m spacy download en_core_web_sm")

def main():
    """Main evaluation function"""
    
    parser = argparse.ArgumentParser(description="Evaluate MoE T5 model on XSum dataset")
    parser.add_argument("--checkpoint_path", type=str, default=None, 
                       help="Path to local model checkpoint directory")
    parser.add_argument("--hf_repo", type=str, default="ViratGarg/moe-t5-xsum-full",
                       help="HuggingFace repository name (default: ViratGarg/moe-t5-xsum-full)")
    parser.add_argument("--batch_size", type=int, default=8,
                       help="Batch size for evaluation")
    parser.add_argument("--max_samples", type=int, default=None,
                       help="Maximum number of samples to evaluate (for testing)")
    parser.add_argument("--output_dir", type=str, default="./evaluation_results",
                       help="Directory to save evaluation results")
    parser.add_argument("--device", type=str, default=None,
                       help="Device to use (cuda/cpu)")
    parser.add_argument("--use_hf", action="store_true",
                       help="Force use HuggingFace repo instead of local checkpoints")
    parser.add_argument("--auto_find_best", action="store_true",
                       help="Automatically find and use best local checkpoint")
    parser.add_argument("--install_missing", action="store_true",
                       help="Automatically install missing packages for comprehensive evaluation")
    
    args = parser.parse_args()
    
    # Install missing packages if requested
    if args.install_missing:
        install_missing_packages()
    
    print("=" * 80)
    print("🎯 MoE T5 Model Evaluation on XSum Dataset")
    print("=" * 80)
    
    # Device setup
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"🖥️ Using device: {device}")
    
    # Model configuration (EXACT match with original MoE_T5_XSum_Implementation.py)
    model_config = {
        'vocab_size': 32100,      # T5 vocabulary size
        'd_model': 512,           # Model dimension  
        'num_heads': 8,           # Attention heads
        'num_layers': 6,          # Encoder/Decoder layers
        'd_ff': 2048,             # FFN dimension
        'num_experts': 4,         # Number of experts per MoE layer
        'top_k': 2,               # Top-k routing
        'max_len': 1024,          # Maximum sequence length for positional encoding
        'routing_strategy': "top_k"  # Routing strategy: "top_k" or "hash"
    }
    
    # Load dataset
    print(f"📊 Loading XSum dataset...")
    dataset = load_dataset("EdinburghNLP/xsum")
    test_dataset = dataset["test"]
    
    print(f"✅ Dataset loaded:")
    print(f"   Test samples: {len(test_dataset):,}")
    
    # Determine loading strategy - prioritize local checkpoints by default
    checkpoint_path = None
    hf_repo = None
    
    if args.use_hf:
        # Force use HuggingFace
        print(f"🤗 Forced to use HuggingFace repo: {args.hf_repo}")
        hf_repo = args.hf_repo
    elif args.checkpoint_path:
        # Use specified local checkpoint
        print(f"📁 Using specified local checkpoint: {args.checkpoint_path}")
        checkpoint_path = args.checkpoint_path
    else:
        # Auto-find best local checkpoint
        print(f"🔍 Looking for local checkpoints...")
        checkpoint_path = find_best_local_checkpoint()
        
        if checkpoint_path:
            print(f"✅ Using local checkpoint: {checkpoint_path}")
        else:
            print(f"⚠️ No local checkpoints found, using HuggingFace repo: {args.hf_repo}")
            hf_repo = args.hf_repo

    # Initialize evaluator
    evaluator = MoEEvaluator(
        model_config=model_config,
        checkpoint_path=checkpoint_path,
        hf_repo=hf_repo,
        device=device
    )
    
    # Run evaluation
    results = evaluator.evaluate_dataset(
        dataset=test_dataset,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
        save_results=True,
        output_dir=args.output_dir
    )
    
    if results is not None:
        print(f"\n🎉 Evaluation completed!")
        print(f"   Evaluated {results['num_samples']} samples")
        print(f"   Results saved to: {args.output_dir}")
        
        # Print comprehensive evaluation metrics
        if 'comprehensive_metrics' in results:
            metrics = results['comprehensive_metrics']
            
            print(f"\n📊 Final Comprehensive Evaluation Summary:")
            
            # ROUGE scores
            if 'rouge_scores' in metrics:
                print(f"\n� ROUGE Scores:")
                for rouge_type, scores in metrics['rouge_scores'].items():
                    print(f"   {rouge_type}:")
                    print(f"     Precision: {scores['precision']:.4f}")
                    print(f"     Recall: {scores['recall']:.4f}")
                    print(f"     F1: {scores['fmeasure']:.4f}")
            
            # BLEU scores  
            if 'bleu_scores' in metrics:
                print(f"\n📈 BLEU Scores:")
                for bleu_type, score in metrics['bleu_scores'].items():
                    print(f"   {bleu_type}: {score:.4f}")
            
            # BERTScore
            if 'bert_scores' in metrics:
                print(f"\n📈 BERTScore:")
                for bert_type, score in metrics['bert_scores'].items():
                    print(f"   {bert_type}: {score:.4f}")
            
            # Compression metrics
            if 'compression_scores' in metrics:
                print(f"\n📈 Compression Metrics:")
                for comp_type, score in metrics['compression_scores'].items():
                    print(f"   {comp_type}: {score:.4f}")
            
            # Extractiveness metrics
            if 'extractiveness_scores' in metrics:
                print(f"\n📈 Extractiveness Metrics:")
                for ext_type, score in metrics['extractiveness_scores'].items():
                    print(f"   {ext_type}: {score:.4f}")
    else:
        print(f"\n❌ Evaluation failed!")
        print(f"   The model is not generating proper summaries.")
        print(f"   This could be due to:")
        print(f"     - Incompatible model weights")
        print(f"     - Wrong tokenizer configuration")
        print(f"     - Model architecture mismatch")
        exit(1)

if __name__ == "__main__":
    main()