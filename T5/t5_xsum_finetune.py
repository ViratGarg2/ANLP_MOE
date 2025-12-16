#!/usr/bin/env python3
"""
T5-Base Full Fine-tuning on XSum Dataset

This script performs full fine-tuning of T5-Base model on the EdinburghNLP/XSum dataset.

Key Features:
- Full fine-tuning (all parameters trainable, no LoRA)
- WandB integration for experiment tracking
- Automatic checkpoint saving at end of each epoch
- Save top 3 models to local storage
- Automatic mixed precision training
- ROUGE score evaluation ONLY at the end (no evaluation steps during training)
- Faster training (no eval overhead)
- GPU optimization

Usage:
    python t5_xsum_finetune.py [--epochs N] [--batch_size N] [--output_dir PATH]

Requirements:
    pip install transformers==4.41.0 datasets==4.41.0 peft>=0.8.0 evaluate rouge_score nltk wandb tqdm
"""

import argparse
import os
import subprocess
import sys
import torch
import numpy as np
import json
import random
from tqdm import tqdm
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def install_requirements():
    """Install required packages"""
    print("📦 Installing required packages...")
    
    packages = [
        "transformers==4.41.0",
        "datasets==4.41.0", 
        "peft>=0.8.0",
        "evaluate",
        "rouge_score",
        "nltk",
        "wandb",
        "tqdm"
    ]
    
    try:
        subprocess.run([
            sys.executable, "-m", "pip", "install", "-q", "--upgrade"
        ] + packages, check=True)
        print("✅ Packages installed!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing packages: {e}")
        sys.exit(1)


def setup_environment():
    """Setup environment and seeds"""
    print("🔧 Setting up environment...")
    
    # Set seeds for reproducibility
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
    
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    print(f"✅ Environment setup complete!")
    print(f"   CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   Device: {torch.cuda.get_device_name(0)}")
        print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("   Device: CPU")


def authenticate_services():
    """Authenticate with HuggingFace and WandB"""
    print("🔐 Setting up authentication...")
    
    from huggingface_hub import login
    import wandb
    
    # HuggingFace Hub Authentication
    print("\n📝 HuggingFace Hub:")
    try:
        hf_token = os.environ.get("HUGGINGFACE_TOKEN")
        if hf_token:
            login(token=hf_token, add_to_git_credential=True)
            print("   ✅ Authenticated using environment token")
        else:
            # Try interactive login
            try:
                login()
                print("   ✅ Authenticated using cached credentials")
            except Exception:
                print("   ⚠️ No HF token found. Set HUGGINGFACE_TOKEN environment variable")
    except Exception as e:
        print(f"   ⚠️ HF Authentication error: {e}")
    
    # WandB Authentication
    print("\n📊 WandB:")
    try:
        wandb_token = os.environ.get("WANDB_API_KEY")
        if wandb_token:
            wandb.login(key=wandb_token)
            print("   ✅ Authenticated using environment token")
        else:
            try:
                wandb.login()
                print("   ✅ Authenticated using cached credentials")
            except Exception:
                print("   ⚠️ No WandB token found. Set WANDB_API_KEY environment variable")
    except Exception as e:
        print(f"   ⚠️ WandB Authentication error: {e}")
    
    print("\n✅ Authentication complete!")


def load_and_preprocess_dataset(max_train_samples=None, max_val_samples=None):
    """Load and preprocess XSum dataset"""
    print("📊 Loading EdinburghNLP/XSum dataset...")
    
    from datasets import load_dataset
    from transformers import AutoTokenizer
    
    # Load dataset
    dataset = load_dataset("EdinburghNLP/xsum")
    train_dataset = dataset["train"]
    val_dataset = dataset["validation"]
    test_dataset = dataset["test"]
    
    # Limit samples if requested
    if max_train_samples is not None:
        print(f"⚠️ Limiting training samples to {max_train_samples}")
        train_dataset = train_dataset.select(range(min(max_train_samples, len(train_dataset))))
        
    if max_val_samples is not None:
        print(f"⚠️ Limiting validation samples to {max_val_samples}")
        val_dataset = val_dataset.select(range(min(max_val_samples, len(val_dataset))))
    
    print(f"✅ Dataset loaded!")
    print(f"   Train samples: {len(train_dataset):,}")
    print(f"   Val samples: {len(val_dataset):,}")
    print(f"   Test samples: {len(test_dataset):,}")
    
    # Show example
    example = train_dataset[0]
    print(f"\n📝 Example:")
    print(f"   Document (first 200 chars): {example['document'][:200]}...")
    print(f"   Summary: {example['summary']}")
    
    # Model & Tokenization Config
    MODEL_ID = "t5-base"
    MAX_INPUT_LENGTH = 512
    MAX_TARGET_LENGTH = 128
    PREFIX = "summarize: "
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    print(f"\n✅ Tokenizer loaded (vocab size: {tokenizer.vocab_size})")
    
    # Preprocessing function
    def preprocess_function(examples):
        """Preprocess examples for T5 summarization"""
        inputs = [PREFIX + doc for doc in examples["document"]]
        
        model_inputs = tokenizer(
            inputs,
            max_length=MAX_INPUT_LENGTH,
            truncation=True,
            padding=False  # Dynamic padding with data collator
        )
        
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                examples["summary"],
                max_length=MAX_TARGET_LENGTH,
                truncation=True,
                padding=False
            )
        
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs
    
    # Apply preprocessing
    print("\n🔄 Preprocessing datasets...")
    train_data = train_dataset.map(preprocess_function, batched=True, remove_columns=dataset["train"].column_names)
    val_data = val_dataset.map(preprocess_function, batched=True, remove_columns=dataset["validation"].column_names)
    test_data = test_dataset.map(preprocess_function, batched=True, remove_columns=dataset["test"].column_names)
    
    print(f"✅ Preprocessing complete!")
    print(f"   Train samples: {len(train_data):,}")
    print(f"   Val samples: {len(val_data):,}")
    print(f"   Test samples: {len(test_data):,}")
    
    return train_data, val_data, test_data, test_dataset, tokenizer, MODEL_ID, MAX_INPUT_LENGTH, MAX_TARGET_LENGTH, PREFIX


def load_model(model_id):
    """Load T5 model"""
    print("📦 Loading T5-Base model...")
    
    from transformers import AutoModelForSeq2SeqLM
    
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_id,
        device_map="auto",
        torch_dtype=torch.float32
    )
    
    print(f"✅ Model loaded!")
    print(f"   Total parameters: {model.num_parameters():,}")
    print(f"   Model device: {next(model.parameters()).device}")
    print(f"   Model dtype: {next(model.parameters()).dtype}")
    
    return model


def setup_training_args(output_dir, num_epochs, batch_size, learning_rate, push_to_hub_model_id=None, push_to_hub_steps=500):
    """Configure training arguments"""
    print("⚙️ Configuring training...")
    
    from transformers import Seq2SeqTrainingArguments
    
    # WandB Config
    WANDB_PROJECT = "t5-xsum-finetune"
    WANDB_RUN_NAME = f"t5-base-full-finetune-{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Training Arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        
        # Batch sizes
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        gradient_accumulation_steps=2,  # Effective batch: batch_size * 2
        
        # Training schedule
        num_train_epochs=num_epochs,
        max_steps=-1,
        learning_rate=learning_rate,
        warmup_steps=500,
        weight_decay=0.01,
        
        # NO EVALUATION DURING TRAINING - Only evaluate at the end
        eval_strategy="no",
        save_strategy="steps",  # Save checkpoint every N steps
        save_steps=push_to_hub_steps,
        save_total_limit=3,  # Keep last 3 checkpoints
        
        # Hub integration
        push_to_hub=push_to_hub_model_id is not None,
        hub_model_id=push_to_hub_model_id,
        hub_strategy="every_save",
        
        # Model Selection
        load_best_model_at_end=False,
        
        # Logging
        logging_steps=50,
        logging_first_step=True,
        
        # Optimization
        optim="adamw_torch",
        fp16=torch.cuda.is_available(),  # Mixed precision if GPU available
        gradient_checkpointing=True,
        dataloader_num_workers=2,
        remove_unused_columns=False,
        
        # WandB Integration
        report_to=["wandb"] if "wandb" in sys.modules else [],
        run_name=WANDB_RUN_NAME,
        
        # Early Stopping
        lr_scheduler_type="cosine",
        
        # Memory Optimization for Evaluation
        eval_accumulation_steps=1,  # Offload predictions to CPU immediately to prevent OOM
        predict_with_generate=True,
    )
    
    print(f"✅ Training arguments configured!")
    print(f"   Effective batch size: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
    print(f"   Learning rate: {training_args.learning_rate}")
    print(f"   Epochs: {num_epochs}")
    print(f"   Push to Hub: {push_to_hub_model_id is not None} (every {push_to_hub_steps} steps)")
    print(f"   Evaluation: DISABLED (will only evaluate after training)")
    
    return training_args


def setup_metrics(tokenizer):
    """Setup ROUGE metrics"""
    print("📊 Setting up evaluation metrics...")
    
    import evaluate
    import nltk
    from nltk.tokenize import sent_tokenize
    
    try:
        nltk.download("punkt", quiet=True)
    except Exception as e:
        print(f"⚠️ NLTK download error: {e}")
    
    rouge_metric = evaluate.load("rouge")
    
    def compute_metrics(eval_pred):
        """Compute ROUGE metrics"""
        predictions, labels = eval_pred
        
        # Decode
        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        
        # Post-process
        try:
            decoded_preds = ["\n".join(sent_tokenize(pred.strip())) for pred in decoded_preds]
            decoded_labels = ["\n".join(sent_tokenize(label.strip())) for label in decoded_labels]
        except Exception:
            # Fallback if sent_tokenize fails
            decoded_preds = [pred.strip() for pred in decoded_preds]
            decoded_labels = [label.strip() for label in decoded_labels]
        
        # Compute ROUGE
        result = rouge_metric.compute(
            predictions=decoded_preds,
            references=decoded_labels,
            use_stemmer=True
        )
        
        result = {key: value * 100 for key, value in result.items()}
        prediction_lens = [np.count_nonzero(pred != tokenizer.pad_token_id) for pred in predictions]
        result["gen_len"] = np.mean(prediction_lens)
        
        return {k: round(v, 4) for k, v in result.items()}
    
    print("✅ Metrics configured!")
    return compute_metrics


def train_model(model, tokenizer, train_data, val_data, test_data, training_args, compute_metrics):
    """Train the model"""
    print("⚙️ Initializing trainer...")
    
    from transformers import DataCollatorForSeq2Seq, Seq2SeqTrainer
    
    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        padding="longest",
        return_tensors="pt"
    )
    
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    
    print(f"✅ Trainer initialized!")
    print(f"   Training samples: {len(train_data):,}")
    print(f"   Validation samples: {len(val_data):,}")
    
    # Start Training
    print("\n🚀 Starting training...")
    print("="*80)
    
    try:
        train_result = trainer.train()
        
        print("\n✅ Training completed successfully!")
        print(f"   Final loss: {train_result.training_loss:.4f}")
        
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user")
    except Exception as e:
        print(f"\n❌ Training error: {e}")
        raise
    finally:
        print("\n💾 Saving final model...")
        final_model_path = os.path.join(training_args.output_dir, "final_model")
        trainer.save_model(final_model_path)
        print(f"✅ Model saved to {final_model_path}")
    
    return trainer


def evaluate_model(trainer, test_data):
    """Evaluate model on test set"""
    print("\n📊 Evaluating on test set...")
    
    test_results = trainer.evaluate(eval_dataset=test_data, metric_key_prefix="test")
    
    print(f"\n🏆 Test Results:")
    print(f"   ROUGE-1: {test_results.get('test_rouge1', 0):.4f}")
    print(f"   ROUGE-2: {test_results.get('test_rouge2', 0):.4f}")
    print(f"   ROUGE-L: {test_results.get('test_rougeL', 0):.4f}")
    print(f"   Generation Length: {test_results.get('test_gen_len', 0):.2f}")
    
    # Log to WandB if available
    try:
        import wandb
        wandb.log(test_results)
    except Exception as e:
        print(f"⚠️ WandB logging error: {e}")
    
    return test_results


def push_to_hub(trainer, tokenizer, hf_repo_name):
    """Push model to HuggingFace Hub"""
    if not hf_repo_name:
        print("⚠️ No HuggingFace repo name provided, skipping push to hub")
        return
    
    print(f"\n🚀 Pushing model to HuggingFace Hub: {hf_repo_name}")
    
    try:
        trainer.push_to_hub(
            repo_id=hf_repo_name,
            private=False,
            commit_message="Full fine-tuning on XSum dataset"
        )
        print(f"✅ Model pushed to hub: https://huggingface.co/{hf_repo_name}")
        
        # Also save tokenizer
        tokenizer.push_to_hub(hf_repo_name)
        print(f"✅ Tokenizer pushed to hub")
        
    except Exception as e:
        print(f"⚠️ Error pushing to hub: {e}")
        print("   Make sure you have set HUGGING_FACE_HUB_TOKEN environment variable")


def generate_sample_predictions(model, tokenizer, test_dataset, prefix, max_input_length, max_target_length):
    """Generate sample predictions"""
    print("\n🔍 Generating sample predictions...")
    
    model.eval()
    
    sample_indices = random.sample(range(len(test_dataset)), min(3, len(test_dataset)))
    
    for idx in sample_indices:
        example = test_dataset[idx]
        doc = example["document"]
        ref_summary = example["summary"]
        
        # Encode
        input_ids = tokenizer(
            prefix + doc,
            max_length=max_input_length,
            truncation=True,
            return_tensors="pt"
        )["input_ids"].to(model.device)
        
        # Generate
        with torch.no_grad():
            outputs = model.generate(
                input_ids,
                max_length=max_target_length,
                num_beams=4,
                early_stopping=True
            )
        
        pred_summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        print(f"\n{'='*80}")
        print(f"Document: {doc[:300]}...")
        print(f"\nReference: {ref_summary}")
        print(f"\nPredicted: {pred_summary}")
    
    print("\n✅ Generation complete!")


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description="T5 XSum Fine-tuning")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Training batch size")
    parser.add_argument("--learning_rate", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--output_dir", type=str, default="./t5_checkpoints", help="Output directory")
    parser.add_argument("--hf_repo", type=str, default=None, help="HuggingFace repo name (e.g., username/repo)")
    parser.add_argument("--install_deps", action="store_true", help="Install dependencies")
    parser.add_argument("--max_train_samples", type=int, default=None, help="Limit number of training samples")
    parser.add_argument("--max_val_samples", type=int, default=None, help="Limit number of validation samples")
    parser.add_argument("--push_to_hub_steps", type=int, default=500, help="Push to hub every N steps")
    
    args = parser.parse_args()
    
    print("="*80)
    print("🎯 T5-Base Full Fine-tuning on XSum Dataset")
    print("="*80)
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Output dir: {args.output_dir}")
    print()
    
    # Install dependencies if requested
    if args.install_deps:
        install_requirements()
    
    # Setup environment
    setup_environment()
    
    # Authenticate services
    authenticate_services()
    
    # Load and preprocess dataset
    train_data, val_data, test_data, test_dataset, tokenizer, model_id, max_input_length, max_target_length, prefix = load_and_preprocess_dataset(
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples
    )
    
    # Load model
    model = load_model(model_id)
    
    # Setup training arguments
    training_args = setup_training_args(
        args.output_dir, 
        args.epochs, 
        args.batch_size, 
        args.learning_rate,
        push_to_hub_model_id=args.hf_repo,
        push_to_hub_steps=args.push_to_hub_steps
    )
    
    # Setup metrics
    compute_metrics = setup_metrics(tokenizer)
    
    # Train model
    trainer = train_model(model, tokenizer, train_data, val_data, test_data, training_args, compute_metrics)
    
    # Evaluate model
    test_results = evaluate_model(trainer, test_data)
    
    # Push to HuggingFace Hub (optional)
    if args.hf_repo:
        push_to_hub(trainer, tokenizer, args.hf_repo)
    
    # Generate sample predictions
    generate_sample_predictions(model, tokenizer, test_dataset, prefix, max_input_length, max_target_length)
    
    # Finish WandB run
    try:
        import wandb
        wandb.finish()
    except Exception:
        pass
    
    print(f"\n🎉 Training pipeline completed successfully!")
    print(f"Final model saved to: {args.output_dir}/final_model")


if __name__ == "__main__":
    main()