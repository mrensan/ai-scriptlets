import pandas as pd
from skllm.config import SKLLMConfig
from skllm.models.gpt.classification.zero_shot import ZeroShotGPTClassifier

# 1. Setup Local Ollama Configuration
SKLLMConfig.set_gpt_url("http://localhost:11434/v1")
SKLLMConfig.set_openai_key("local-ollama-is-free")

# 2. Define your explicit output categories
# (Since we aren't using a training set, we define these manually)
LABELS = [
    "Positive Feedback",
    "Technical Issue",
    "Support Request",
    "Negative Feedback"
]

# 3. Read the input text file
input_file = "reviews.txt"
print(f"Reading reviews from '{input_file}'...")

with open(input_file, "r", encoding="utf-8") as f:
    # Read lines and strip out any accidental empty lines or trailing newlines
    reviews = [line.strip() for line in f if line.strip()]

print(f"Loaded {len(reviews)} reviews successfully.")

# 4. Initialize the Classifier
print("Initializing ZeroShotGPTClassifier with local Llama 3...")
clf = ZeroShotGPTClassifier(model="custom_url::llama3.2:3b")

# Instead of passing a training dataset to extract labels,
# we "fit" the model using an empty list for X, and our predefined labels for y.
clf.fit([], LABELS)

# 5. Run Batch Inference via Ollama
print("Sending reviews to Ollama for local inference (this may take a few minutes)...")
predictions = clf.predict(reviews)

# 6. Structure the data and write to CSV
output_file = "classified_reviews-3b.csv"
print(f"Writing results to '{output_file}'...")

# Combine our inputs and outputs into a Pandas DataFrame
output_df = pd.DataFrame({
    "review": reviews,
    "category-label": predictions
})

# Export to CSV (index=False prevents Pandas from adding an extra column of numbers)
output_df.to_csv(output_file, index=False, encoding="utf-8")

print("Done! Processing complete.")
