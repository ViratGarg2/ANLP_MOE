# Project README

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
