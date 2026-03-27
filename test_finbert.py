from transformers import pipeline
import os

# Model path (Hugging Face or local)
# The user's original command used: "Kritzzz11/paypulse-finbert" with subfolder="finbert_model"
model_id = "Kritzzz11/paypulse-finbert"
subfolder = "finbert_model"

# Check if local model exists
local_model_path = os.path.join("models", "finbert_model")
if os.path.exists(local_model_path):
    print(f"Found local model at {local_model_path}")
    model_id = local_model_path
    # For local models, subfolder is usually not needed if pointing to the direct directory
    subfolder = None 

print(f"Loading pipeline for: {model_id}...")
if subfolder:
    pipe = pipeline("text-classification", model=model_id, subfolder=subfolder)
else:
    pipe = pipeline("text-classification", model=model_id)

test_text = "GPay is very fast but support is terrible"
print(f"Testing text: '{test_text}'")
result = pipe(test_text)

print("\nResult:")
print(result)
