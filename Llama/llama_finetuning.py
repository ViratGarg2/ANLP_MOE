#!/usr/bin/env python
# coding: utf-8

"""
LoRA fine-tuning of Llama3.2-1B on EdinburghNLP/xsum with nf4 (QLoRA).
Train on train split only, evaluate on test split, log to wandb, push checkpoints to Hugging Face.
"""

import os, json, math, torch
from pathlib import Path
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from huggingface_hub import login, create_repo
import evaluate, wandb
from tqdm.auto import tqdm

# ============================================================
# 0) ENV SETUP & CONFIG
# ============================================================
WANDB_API_KEY   = os.environ.get("WANDB_API_KEY")
HUGGINGFACE_TOKEN = os.environ.get("HUGGINGFACE_TOKEN")
HF_USERNAME     = os.environ.get("HF_USERNAME")       or "ViratGarg"
WANDB_PROJECT   = os.environ.get("WANDB_PROJECT")     or "llama32-qlora-xsum-train-only"
WANDB_ENTITY    = os.environ.get("WANDB_ENTITY")      or None
HF_REPO_PREFIX  = os.environ.get("HF_REPO_PREFIX")    or "llama32-1b-qlora-xsum"
MODEL_ID        = os.environ.get("MODEL_ID")          or "meta-llama/Llama-3.2-1B"

assert WANDB_API_KEY != "YOUR_WANDB_API_KEY_HERE", "Set WANDB_API_KEY"
assert HUGGINGFACE_TOKEN != "YOUR_HF_TOKEN_HERE", "Set HUGGINGFACE_TOKEN"
assert HF_USERNAME != "your-hf-username", "Set HF_USERNAME"

# Authenticate
wandb.login(key=WANDB_API_KEY)
login(token=HUGGINGFACE_TOKEN)
os.environ["WANDB_PROJECT"] = WANDB_PROJECT
os.environ["WANDB_ENTITY"]  = WANDB_ENTITY or ""

# ============================================================
# 1) LOAD DATA
# ============================================================
print("📚 Loading dataset...")
dataset = load_dataset("EdinburghNLP/xsum")

# ============================================================
# 2) TOKENIZER & PROMPT
# ============================================================
print("🧾 Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

INSTRUCTION_PREFIX = "Summarize the following news article in one concise sentence:\n\n"
INSTRUCTION_SUFFIX = "\n\nSummary:"
max_input_length = 1024
max_target_length = 96
max_seq_length = max_input_length + max_target_length

def build_prompt(doc): 
    return f"{INSTRUCTION_PREFIX}{doc}{INSTRUCTION_SUFFIX}"

def preprocess_causal(examples):
    # Filter out examples with empty or None document/summary
    valid_indices = [i for i, (d, s) in enumerate(zip(examples["document"], examples["summary"])) if d and s]
    if not valid_indices:
        return {"input_ids": [], "attention_mask": [], "labels": []}

    documents = [examples["document"][i] for i in valid_indices]
    summaries = [examples["summary"][i] for i in valid_indices]

    prompts = [build_prompt(d) for d in documents]
    targets = summaries

    model_inputs = tokenizer(prompts, max_length=max_input_length, truncation=True)
    with tokenizer.as_target_tokenizer():
        labels_tok = tokenizer(targets, max_length=max_target_length, truncation=True)

    input_ids, attention_mask, labels = [], [], []
    for inp, attn, lab in zip(model_inputs["input_ids"], model_inputs["attention_mask"], labels_tok["input_ids"]):
        concat_ids = inp + lab + [tokenizer.eos_token_id]
        concat_attn = [1]*len(concat_ids)
        label_mask = [-100]*len(inp) + lab + [tokenizer.eos_token_id]

        # Truncate to max_seq_length
        ids = concat_ids[:max_seq_length]
        mask = concat_attn[:max_seq_length]
        labs = label_mask[:max_seq_length]

        # Pad to max_seq_length
        pad_len = max_seq_length - len(ids)
        ids += [tokenizer.pad_token_id] * pad_len
        mask += [0] * pad_len
        labs += [-100] * pad_len

        input_ids.append(ids)
        attention_mask.append(mask)
        labels.append(labs)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

print("⚙️ Preprocessing...")
train_data = dataset["train"].map(preprocess_causal, batched=True, remove_columns=dataset["train"].column_names)
test_data  = dataset["test"].map(preprocess_causal, batched=True, remove_columns=dataset["test"].column_names)

# ============================================================
# 3) MODEL (QLoRA)
# ============================================================
print("💡 Loading base model in 4-bit nf4...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)
model = prepare_model_for_kbit_training(model)

lora_cfg = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
)
model = get_peft_model(model, lora_cfg)
model.print_trainable_parameters()

# ============================================================
# 4) TRAINING SETUP
# ============================================================
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

output_dir = "./llama32_qlora_xsum_out"
training_args = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    weight_decay=0.01,
    warmup_steps=500,
    num_train_epochs=1,
    logging_steps=20,
    save_steps=500,
    save_total_limit=10,
    report_to=["wandb"],
    run_name="llama32-1b-qlora-xsum-train-only",
    fp16=True,
    gradient_checkpointing=True,
    optim="paged_adamw_8bit",
    eval_strategy="no",
)

wandb.init(project=WANDB_PROJECT, entity=WANDB_ENTITY, name=training_args.run_name)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_data,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

# ============================================================
# 5) CALLBACK to push checkpoints
# ============================================================
from transformers import TrainerCallback
class PushToHubCallback(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        step = state.global_step
        ckpt_dir = Path(args.output_dir) / f"checkpoint-{step}"
        if not ckpt_dir.exists():
            return
        repo_id = f"{HF_USERNAME}/{HF_REPO_PREFIX}-step{step}"
        print(f"🔼 Pushing checkpoint {repo_id}")
        create_repo(repo_id=repo_id, exist_ok=True, private=False, token=HUGGINGFACE_TOKEN)
        kwargs["model"].save_pretrained(ckpt_dir)
        kwargs["model"].push_to_hub(repo_id, private=False, commit_message=f"QLoRA checkpoint step {step}")
        tokenizer.push_to_hub(repo_id, commit_message="Add tokenizer")
trainer.add_callback(PushToHubCallback())

# ============================================================
# 6) TRAIN
# ============================================================
print("🏋️ Training started...")
train_result = trainer.train()
trainer.save_model()

metrics = train_result.metrics
if "train_loss" in metrics:
    try:
        metrics["train_perplexity"] = math.exp(metrics["train_loss"])
    except OverflowError:
        metrics["train_perplexity"] = float("inf")
trainer.log_metrics("train", metrics)
trainer.save_metrics("train", metrics)
trainer.save_state()
print("✅ Training done!")

# ============================================================
# 7) GENERATE SUMMARIES ON TEST
# ============================================================
print("🧠 Generating test summaries...")
raw_test = dataset["test"]
docs, refs = raw_test["document"], raw_test["summary"]

@torch.no_grad()
def generate_batch(docs, batch_size=8, max_new_tokens=96):
    preds = []
    for i in tqdm(range(0, len(docs), batch_size)):
        subset = docs[i:i+batch_size]
        prompts = [build_prompt(d) for d in subset]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_input_length)
        inputs = {k: v.to(model.device) for k,v in inputs.items()}
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, num_beams=4, pad_token_id=tokenizer.pad_token_id)
        texts = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        clean = [t.split("Summary:",1)[-1].strip() if "Summary:" in t else t.strip() for t in texts]
        preds.extend(clean)
    return preds

preds = generate_batch(docs)
print("Generated summaries:", len(preds))

# Save preview
Path("predictions").mkdir(exist_ok=True)
preview = [{"index": i, "document": docs[i], "reference": refs[i], "predicted": preds[i]} for i in range(min(10,len(preds)))]
json.dump(preview, open("predictions/test_preview_10.json","w"), indent=2)
print("💾 Saved 10 predictions → predictions/test_preview_10.json")

# ============================================================
# 8) EVALUATE ROUGE
# ============================================================
rouge = evaluate.load("rouge")
scores = rouge.compute(predictions=[p.strip() for p in preds], references=[r.strip() for r in refs], use_stemmer=True)
print("📊 ROUGE:", scores)

wandb.log({f"test/{k}": v for k,v in scores.items()})
Path("metrics").mkdir(exist_ok=True)
json.dump(scores, open("metrics/test_rouge.json","w"), indent=2)
print("💾 Saved metrics → metrics/test_rouge.json")
