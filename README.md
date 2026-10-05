# Project README

## Results (XSum)

### MoE (built from scratch): Top-k vs Hash routing

Encoder–decoder Transformer with MoE FFN layers (top-2 of the experts per token), T5 tokenizer, trained from scratch on XSum.

| Routing | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU | BERTScore F1 | Compression | Extractiveness |
|---|---|---|---|---|---|---|---|
| Top-k (learned router) | 0.205 | 0.040 | 0.164 | 0.024 | 0.855 | 0.096 | 0.247 |
| Hash (token-ID routing) | 0.210 | 0.042 | 0.168 | 0.025 | 0.855 | 0.095 | 0.266 |

Source: `MOE/top_k_results.json`, `MOE/Hashing.json`.

### Comparison with pretrained baselines

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU | BERTScore F1 | Gemini factual consistency (0–1, n=25) |
|---|---|---|---|---|---|---|
| MoE Top-k | 0.205 | 0.040 | 0.164 | 0.024 | 0.855 | 0.01 |
| MoE Hash | 0.210 | 0.042 | 0.168 | 0.025 | 0.855 | 0.00 |
| T5-base (fine-tuned) | 0.349 | 0.141 | 0.273 | 0.080 | 0.883 | 0.44 |
| Llama-3.2-1B (QLoRA) | 0.212 | 0.073 | 0.155 | 0.018 | 0.862 | 0.37 |
| BART-large-xsum | 0.452 | 0.218 | 0.366 | 0.146 | 0.913 | 0.61 (n=24) |

### Human evaluation (1–5, mean over 3 samples)

| Model | Relevance | Coherence | Fluency | Factuality |
|---|---|---|---|---|
| MoE Top-k | 3.00 | 3.00 | 4.00 | 2.67 |
| MoE Hash | 3.00 | 3.00 | 3.67 | 3.00 |

**Takeaway:** hash routing is on par with or slightly better than learned top-k routing on every automatic metric. Both from-scratch MoE models write fluent, XSum-style sentences but are almost never factually grounded in the source (Gemini consistency ≈ 0). Pretrained models do much better on that front.

### Trained models (Hugging Face)

- MoE Top-k: https://huggingface.co/ViratGarg/moe_top_k
- MoE Hash: https://huggingface.co/ViratGarg/moe_hash
- MoE Top-k, no load balancing: https://huggingface.co/ViratGarg/sparse-moe-Token-Choice-NoLB
- MoE Hash, no load balancing: https://huggingface.co/ViratGarg/sparse-moe-Hash-NoLB

---

## MoE_T5 (Mixture of Experts T5)

### 1. Environment Setup

```bash
# (Optional) Create and activate a virtual environment
python3 -m venv moe_env
source moe_env/bin/activate

# Install dependencies
pip install -r requirements.txt
# If requirements.txt is missing, install manually:
pip install torch transformers datasets tqdm rouge-score sacrebleu bert-score spacy
python -m spacy download en_core_web_sm
```

### 2. Training

```bash
python MoE_T5_XSum_Implementation.py --config configs/moe_t5_config.json
```
- Adjust config file path and parameters as needed.

### 3. Evaluation

```bash
python evaluate_moe_model.py --checkpoint_path ./checkpoints/best_model_step_4000 --batch_size 8 --max_samples 100 --install_missing
```
- Use `--hf_repo` for HuggingFace checkpoints.
- Results saved in `./evaluation_results/`.

### 4. Inference

```bash
python MoE_T5_infer.py --input_file input.txt --output_file output.txt --checkpoint_path ./checkpoints/best_model_step_4000
```

---

## LightLM_Xsum

### 1. Environment Setup

```bash
# (Optional) Create and activate a virtual environment
python3 -m venv lightlm_env
source lightlm_env/bin/activate

# Install dependencies
pip install -r requirements.txt
# If requirements.txt is missing, install manually:
pip install torch transformers datasets tqdm
```

### 2. Training

```bash
python LightLM_Xsum_train.py --config configs/lightlm_config.json
```
- Adjust config file path and parameters as needed.

### 3. Evaluation

```bash
python LightLM_Xsum_evaluate.py --checkpoint_path ./checkpoints/best_model.pt --batch_size 8 --max_samples 100
```
- Results saved in `./evaluation_results/`.

### 4. Inference

```bash
python LightLM_Xsum_infer.py --input_file input.txt --output_file output.txt --checkpoint_path ./checkpoints/best_model.pt
```

---

**Notes:**
- Replace script/config paths as per your project structure.
- For more options, use `--help` with any script.
- Ensure GPU is available for faster training/evaluation.
