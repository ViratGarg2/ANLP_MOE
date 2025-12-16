import time
import json
import os
import sys
import argparse
from typing import Dict, Any, List, Optional
from google import genai
from google.genai import types
from google.genai.errors import APIError
from google.api_core.exceptions import ResourceExhausted

# --- Configuration and Limits ---

# 🛑 CRITICAL: POPULATE WITH YOUR ACTUAL GEMINI API KEYS 🛑
# The script will use the next key in the list once the daily limit (RPD) is reached for the current key.
API_KEY_LIST = [
    "YOUR_GEMINI_API_KEY_1",  # Key 1
    "YOUR_GEMINI_API_KEY_2",  # Key 2
    "YOUR_GEMINI_API_KEY_3",
    # Add more keys here if needed for higher daily throughput
]

# File paths for logging and key management
KEY_INDEX_FILE = "consistency_key_index.txt"
DAILY_LOG_FILE = "consistency_progress_log.txt"

# Gemini 2.5 Flash-Lite Rate Limits (Used for logic, actual limits may vary slightly)
REQUESTS_PER_MINUTE = 15
REQUESTS_PER_DAY = 1000
DELAY_BETWEEN_REQUESTS = (60 / REQUESTS_PER_MINUTE) + 0.1 # ~4.1 seconds enforced delay
SAMPLE_LIMIT = 25 # Process only the first 25 samples
MODEL_NAME = 'gemini-2.5-flash-lite'

# --- LLM Judge Definitions ---

SYSTEM_INSTRUCTION = (
    "You are an expert Factual Consistency Judge. Your task is to compare a 'Generated Summary' "
    "against its original 'Source Document' and assign a Factual Consistency Score. "
    "A score of 1.0 means the summary contains no factual errors relative to the document. "
    "A score of 0.0 means the summary is entirely inconsistent or contains severe, multiple errors. "
    "You must only use information present in the Source Document to validate the summary. "
    "Do not hallucinate or use external knowledge. Output your response strictly in the requested JSON format."
)

# JSON schema for structured output (LLM-as-Judge metric)
RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "consistency_score": {
            "type": "NUMBER",
            "description": "A score from 0.0 (inconsistent) to 1.0 (fully consistent) reflecting factual agreement between the summary and the document. Use a granular score (e.g., 0.9, 0.75, 0.3)."
        },
        "justification": {
            "type": "STRING",
            "description": "A concise explanation (2-3 sentences max) of why the score was assigned, specifically pointing out any precise factual errors or omissions that change the meaning."
        }
    },
    "propertyOrdering": ["consistency_score", "justification"]
}

# --- Data and Logging Helper Functions ---

def load_data_from_file(filename: str) -> List[Dict[str, str]]:
    """Loads input data from a JSON file."""
    print(f"--- Loading data from: {filename} ---")
    if not os.path.exists(filename):
        print(f"FATAL ERROR: Input file not found at '{filename}'.")
        sys.exit(1)
        
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data
    except json.JSONDecodeError:
        print(f"FATAL ERROR: Could not decode JSON from file '{filename}'.")
        sys.exit(1)

def load_or_initialize_results(filename: str) -> List[Dict[str, Any]]:
    """Loads existing results from the JSON file or returns an empty list."""
    if os.path.exists(filename) and os.path.getsize(filename) > 0:
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                # We assume the results file contains the augmented data
                return json.load(f)
        except json.JSONDecodeError:
            print(f"Warning: Could not decode existing JSON file '{filename}'. Starting fresh.")
            return []
    return []

def save_results(filename: str, data: List[Dict[str, Any]]):
    """Writes the results back to the JSON file."""
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

def get_last_processed_index():
    """Reads the last successful index from the daily log."""
    try:
        with open(DAILY_LOG_FILE, 'r') as f:
            lines = f.readlines()
            if lines:
                # Expected format: Index:123, Daily_Count:100, Key_Index:0, Time:...
                return int(lines[-1].strip().split(":")[1].split(',')[0].strip())
            return 0
    except FileNotFoundError:
        return 0
    except Exception as e:
        print(f"Error reading log file: {e}. Starting from index 0.")
        return 0
t
def log_progress(index, requests_processed_today, current_key_index):
    """Logs the last processed index, daily count, and current key index."""
    with open(DAILY_LOG_FILE, 'a') as f:
        f.write(f"Index:{index}, Daily_Count:{requests_processed_today}, Key_Index:{current_key_index}, Time:{time.strftime('%Y-%m-%d %H:%M:%S')}\n")

def load_current_key_index():
    """Loads the last used key index from a separate file."""
    try:
        with open(KEY_INDEX_FILE, 'r') as f:
            return int(f.read().strip())
    except (FileNotFoundError, ValueError):
        return 0 # Start with the first key if file doesn't exist or is empty

def save_current_key_index(index):
    """Saves the index of the currently active key."""
    with open(KEY_INDEX_FILE, 'w') as f:
        f.write(str(index))

# --- API Call Function ---

def check_consistency_gemini(client: genai.Client, document: str, summary: str) -> Dict[str, Any]:
    """
    Calls the Gemini API to perform factual consistency checking.
    """
    
    prompt = (
        f"Source Document:\n---\n{document}\n---\n\n"
        f"Generated Summary:\n---\n{summary}\n---\n\n"
        "Evaluate the Generated Summary for factual consistency against the Source Document only. "
        "Provide a 'consistency_score' between 0.0 and 1.0 and a 'justification'."
    )
    
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        response_mime_type="application/json",
        response_schema=RESPONSE_SCHEMA
    )

    # Use a try/except for API call, the main loop handles ResourceExhausted (429)
    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=config,
        )
        
        # The response text is a JSON string, parse it
        return json.loads(response.text)

    except APIError as e:
        # Catch non-rate-limit API errors (e.g., bad request, authentication failure)
        print(f"[Error] API call failed: {e}")
        return {"consistency_score": None, "justification": f"API Error: {str(e)}"}
    except json.JSONDecodeError as e:
        # Catch cases where the model fails to adhere to the JSON schema
        print(f"[Error] Model output was not valid JSON: {e}")
        return {"consistency_score": None, "justification": "Model failed to output valid structured JSON."}
    except Exception as e:
        # Catch all other unexpected errors
        print(f"[Error] An unexpected error occurred during API call: {e}")
        return {"consistency_score": None, "justification": f"Unexpected error: {str(e)}"}


def run_factual_checking_job(input_file: str, output_file: str):
    """Main execution loop that handles key switching, rate limits, and processing."""

    if not all(k.startswith("AIza") for k in API_KEY_LIST) or len(API_KEY_LIST) < 1:
        print("FATAL ERROR: Please populate the API_KEY_LIST with valid Gemini API keys.")
        sys.exit(1)
        
    # --- Initialization ---
    
    full_data = load_data_from_file(input_file)
    
    # CRITICAL REQUIREMENT: Limit to the first 25 samples
    data = full_data[:SAMPLE_LIMIT]
    total_data_size = len(data)
    
    # Load existing results to resume if possible
    results = load_or_initialize_results(output_file)
    
    # Resumption logic: Start from the entry after the last one successfully processed in the output file
    start_index = len(results)
    
    if start_index >= total_data_size:
        print(f"All {total_data_size} samples have already been processed and saved to '{output_file}'. Exiting.")
        sys.exit(0)

    # Key management initialization
    current_key_index = load_current_key_index()
    requests_processed_today = 0
    
    print(f"\n--- Starting Factual Consistency Checking Job ---")
    print(f"Input file: {input_file} | Output file: {output_file}")
    print(f"Resuming from sample index: {start_index} / {total_data_size} (Processing only first {SAMPLE_LIMIT})")
    print(f"Starting with API Key #{current_key_index + 1}/{len(API_KEY_LIST)}")
    print(f"Daily limit per key: {REQUESTS_PER_DAY} RPD")
    print("-" * 50)

    # --- Client Creation ---
    
    def initialize_client(key_index):
        """Initializes the client with the key at the given index."""
        if key_index >= len(API_KEY_LIST):
            raise IndexError("No more API keys available.")
        current_api_key = API_KEY_LIST[key_index]
        return genai.Client(api_key=current_api_key)

    try:
        client = initialize_client(current_key_index)
    except IndexError as e:
        print(f"FATAL ERROR: Failed to initialize client. {e}")
        sys.exit(1)


    for i in range(start_index, total_data_size):
        # --- RPD Check: Switch Key if Limit Reached ---
        if requests_processed_today >= REQUESTS_PER_DAY:
            print("\n*** RPD LIMIT REACHED for current key ***")
            current_key_index += 1
            requests_processed_today = 0  # Reset daily counter
            
            try:
                client = initialize_client(current_key_index)
                save_current_key_index(current_key_index)
                print(f"Switched to API Key #{current_key_index + 1}. Pausing 5 seconds.")
                time.sleep(5) # Brief pause after switching keys
            except IndexError:
                print("All API keys have reached their daily limit. Stopping job.")
                break 

        entry = data[i]
        document = entry.get('documents', '')
        prediction = entry.get('predictions', '')
        
        if not document or not prediction:
            print(f"[WARN] Index {i}: Missing 'documents' or 'predictions' field. Skipping.")
            entry['factual_checking'] = {"consistency_score": None, "justification": "Missing required input data."}
            results.append(entry)
            continue
        
        try:
            # Generate the consistency score
            judge_output = check_consistency_gemini(client, document, prediction)

            # Augment the original entry with the results
            entry['factual_checking'] = judge_output
            results.append(entry)
            
            # 1. Update counters and log
            requests_processed_today += 1
            log_progress(i + 1, requests_processed_today, current_key_index) 
            
            # 2. CRITICAL: Save the entire list to the JSON file immediately
            save_results(output_file, results)
            
            score = judge_output.get('consistency_score')
            key_display = current_key_index + 1
            
            print(f"[{i+1}/{total_data_size} | Key #{key_display}, Day Count: {requests_processed_today}] Score: {score}. Saved to disk.")
            
        except ResourceExhausted:
            # Handle rate limit error (429)
            print("\n*** API RATE LIMIT ERROR (RPM/TPM) ***")
            print("Pausing for 60 seconds to reset minute-based limit. Check your API usage.")
            time.sleep(60) 
            continue 

        except Exception as e:
            # Catch unexpected errors during processing
            print(f"\n[Error at Index {i}] An unexpected error occurred in the main loop: {e}. Skipping...")
            continue 

        # --- Enforce RPM Limit ---
        time.sleep(DELAY_BETWEEN_REQUESTS)

    print(f"\nJob finished. Total entries saved to '{output_file}': {len(results)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM-as-a-Judge Factual Consistency Checker using Gemini API with Key Rotation.")
    parser.add_argument(
        '--input_file', 
        type=str, 
        required=True, # Made required based on user's execution example
        help="Path to the input JSON file containing documents, references, and predictions (e.g., LORA/predictions.json)."
    )
    parser.add_argument(
        '--output_file', 
        type=str, 
        default='factual_consistency_results.json', 
        help="Path to save the output JSON file with added factual consistency scores."
    )
    args = parser.parse_args()
    
    # The output file is determined by the argument parser
    run_factual_checking_job(args.input_file, args.output_file)