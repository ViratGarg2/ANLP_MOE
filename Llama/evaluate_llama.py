import argparse
import os
import json
import torch
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import evaluate

# Constants matching the training script
INSTRUCTION_PREFIX = "Summarize the following news article in one concise sentence:\n\n"
INSTRUCTION_SUFFIX = "\n\nSummary:"
MAX_INPUT_LENGTH = 1024
MAX_NEW_TOKENS = 96

def build_prompt(doc):
    return f"{INSTRUCTION_PREFIX}{doc}{INSTRUCTION_SUFFIX}"

def generate_summaries(model, tokenizer, dataset, batch_size=8, device="cuda"):
    model.eval()
    predictions = []
    references = []
    documents = []
    
    # Extract docs and refs
    docs = dataset["document"]
    refs = dataset["summary"]
    
    print(f"Starting generation for {len(docs)} samples...")
    
    for i in tqdm(range(0, len(docs), batch_size), desc="Generating summaries"):
        batch_docs = docs[i:i+batch_size]
        batch_refs = refs[i:i+batch_size]
        
        prompts = [build_prompt(d) for d in batch_docs]
        
        # Tokenize
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=MAX_INPUT_LENGTH)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=MAX_NEW_TOKENS, 
                num_beams=4, 
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
            
        decoded_preds = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        
        # Clean up predictions (remove prompt)
        clean_preds = []
        for text in decoded_preds:
            # The model might output the prompt + summary. We need to strip the prompt.
            # Since we skip special tokens, we look for the suffix.
            if "Summary:" in text:
                clean_preds.append(text.split("Summary:", 1)[-1].strip())
            else:
                # Fallback if "Summary:" is somehow lost or not generated exactly
                clean_preds.append(text.strip())
                
        predictions.extend(clean_preds)
        references.extend(batch_refs)
        documents.extend(batch_docs)
        
    return documents, references, predictions

def calculate_metrics(predictions, references):
    results = {}
    
    # ROUGE
    print("Calculating ROUGE...")
    rouge = evaluate.load("rouge")
    rouge_scores = rouge.compute(predictions=predictions, references=references, use_stemmer=True)
    results.update(rouge_scores)
    
    # BLEU
    print("Calculating BLEU...")
    bleu = evaluate.load("bleu")
    bleu_scores = bleu.compute(predictions=predictions, references=references)
    results["bleu"] = bleu_scores["bleu"]
    
    # BERTScore
    print("Calculating BERTScore...")
    try:
        bertscore = evaluate.load("bertscore")
        bert_scores = bertscore.compute(predictions=predictions, references=references, lang="en", device="cuda" if torch.cuda.is_available() else "cpu")
        results["bertscore_precision"] = sum(bert_scores["precision"]) / len(bert_scores["precision"])
        results["bertscore_recall"] = sum(bert_scores["recall"]) / len(bert_scores["recall"])
        results["bertscore_f1"] = sum(bert_scores["f1"]) / len(bert_scores["f1"])
    except Exception as e:
        print(f"Error calculating BERTScore: {e}")
        results["bertscore_error"] = str(e)
    
    return results

def main():
    parser = argparse.ArgumentParser(description="Evaluate Fine-tuned Llama on XSum")
    parser.add_argument("--base_model_id", type=str, default="meta-llama/Llama-3.2-1B", help="Base model ID")
    parser.add_argument("--adapter_model_id", type=str, required=True, help="Hugging Face repo ID of the fine-tuned adapter (e.g., ViratGarg/llama32-1b-qlora-xsum-step500)")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for generation")
    parser.add_argument("--output_dir", type=str, default="evaluation_results", help="Directory to save results")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of test samples for debugging")
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load Tokenizer
    print(f"Loading tokenizer from {args.base_model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Important for generation: pad on the left so the last token is the prompt end
    tokenizer.padding_side = "left" 
    
    # Load Model
    print(f"Loading base model {args.base_model_id}...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16
    )
    
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    
    print(f"Loading adapter {args.adapter_model_id}...")
    # This loads the fine-tuned adapter from your Hugging Face repository
    model = PeftModel.from_pretrained(base_model, args.adapter_model_id)
    model.eval()
    
    # Load Dataset
    print("Loading XSum dataset...")
    dataset = load_dataset("EdinburghNLP/xsum", split="test")
    if args.limit:
        dataset = dataset.select(range(args.limit))
        print(f"Limited to {args.limit} samples.")
        
    # Generate
    docs, refs, preds = generate_summaries(model, tokenizer, dataset, args.batch_size, device)
    
    # Save Predictions
    prediction_data = []
    for d, r, p in zip(docs, refs, preds):
        prediction_data.append({
            "document": d,
            "reference_summary": r,
            "predicted_summary": p
        })
        
    preds_file = os.path.join(args.output_dir, "predictions.json")
    with open(preds_file, "w") as f:
        json.dump(prediction_data, f, indent=2)
    print(f"Predictions saved to {preds_file}")
    
    # Calculate Metrics
    metrics = calculate_metrics(preds, refs)
    print("Evaluation Results:", metrics)
    
    metrics_file = os.path.join(args.output_dir, "metrics.json")
    with open(metrics_file, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {metrics_file}")

if __name__ == "__main__":
    main()
