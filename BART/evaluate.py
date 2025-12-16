import json

# Path to the BART gemini.json file
json_path = "/Users/virat_garg/Documents/Sem 5/ANLP/assign_3/assign_3_new/BART/gemini.json"

with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# Extract consistency scores, skipping entries with null or missing scores
scores = []
for entry in data:
    fc = entry.get("factual_checking", {})
    score = fc.get("consistency_score")
    if score is not None:
        scores.append(score)

if scores:
    avg_score = sum(scores) / len(scores)
    print(f"Average consistency score: {avg_score:.4f} ({avg_score*100:.2f}%)")
else:
    print("No valid consistency scores found.")