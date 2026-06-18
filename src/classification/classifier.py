import pandas as pd

from sklearn.model_selection import train_test_split
from skllm.config import SKLLMConfig
from skllm.models.gpt.classification.zero_shot import ZeroShotGPTClassifier

# Use this to tell Scikit-LLM to route cloud requests towards your default local Ollama port
SKLLMConfig.set_gpt_url("http://localhost:11434/v1")

# Scikit-LLM needs, by default, a key to pass internal validation checks.
# But because Ollama is local and free, this string will be ignored in practice.
SKLLMConfig.set_openai_key("local-ollama-is-free")

data = {
    "review": [
        "The new macOS update is fantastic and runs smoothly.",
        "My battery is draining incredibly fast after the patch.",
        "I need help resetting my account password.",
        "The display on this monitor is breathtakingly crisp.",
        "Customer support hung up on me, very disappointing."
    ],
    "category": [
        "Positive Feedback",
        "Technical Issue",
        "Support Request",
        "Positive Feedback",
        "Negative Feedback"
    ]
}

df = pd.DataFrame(data)
X = df["review"]
y = df["category"]

# Splitting data into train/test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)

print("Initializing ZeroShotGPTClassifier with local Llama 3...")

# Using the 'custom_url::' prefix to tell the system to use your "set_gpt_url" endpoint (see above)
clf = ZeroShotGPTClassifier(model="custom_url::llama3.2:3b")

# Fitting the model
clf.fit(X_train, y_train)

print("Sending data to Ollama for local inference...\n")
predictions = clf.predict(X_test)

for review, prediction in zip(X_test, predictions):
    print(f"Review Text:  '{review}'")
    print(f"Predicted Tag: {prediction}")
    print("-" * 50)
