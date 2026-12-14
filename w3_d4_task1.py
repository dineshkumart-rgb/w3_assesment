from transformers import AutoTokenizer, pipeline

# 1. Load tokenizer and tokenise 3 sentences
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

sentences = [
    "Hugging Face makes NLP workflows straightforward.",
    "Tokenisers split text into model-readable tokens.",
    "Pre-trained pipelines save development time.",
]

encoded = tokenizer(sentences, padding=True, truncation=True, return_tensors="pt")

for idx, sentence in enumerate(sentences):
  tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][idx])
  print(f"\nSentence {idx + 1}: {sentence}")
  print("Tokens:", tokens)
  print("input_ids:", encoded["input_ids"][idx].tolist())
  print("attention_mask:", encoded["attention_mask"][idx].tolist())

# 2. Show how a rare word is split into sub-word pieces
rare_word = "unbelievable"
rare_tokens = tokenizer.tokenize(rare_word)
print(f"\nRare word '{rare_word}' sub-word tokens:", rare_tokens)

# 3. Sentiment analysis pipeline on 5 sentences
sentiment_pipe = pipeline("sentiment-analysis")
reviews = [
    "The training session was clear and practical.",
    "The setup took longer than expected.",
    "The model outputs matched the task requirements.",
    "I am not sure about the hyperparameters yet.",
    "This workflow is helpful for daily practice.",
]

sentiment_results = sentiment_pipe(reviews)
print("\n--- Sentiment Analysis Results ---")
for text, res in zip(reviews, sentiment_results):
  print(f"Text: {text} -> Label: {res['label']}, Score: {res['score']:.4f}")

# 4. NER pipeline with simple aggregation strategy
ner_pipe = pipeline("ner", aggregation_strategy="simple")
ner_text = "Ravi from Yoho Technologies paid Rs. 45000 in Chennai on 12 March"
entities = ner_pipe(ner_text)

print("\n--- NER Entities ---")
for ent in entities:
  print(
      f"Entity: {ent['word']} | Group: {ent['entity_group']} | Score:"
      f" {ent['score']:.4f}"
  )

# 5. Zero-shot classification for support ticket routing
zero_shot_pipe = pipeline("zero-shot-classification")
ticket_text = "I was charged twice on my last invoice and need a refund."
candidate_labels = ["Billing", "Technical", "Account"]

zs_result = zero_shot_pipe(ticket_text, candidate_labels=candidate_labels)
print("\n--- Zero-Shot Classification ---")
print("Ticket:", ticket_text)
for label, score in zip(zs_result["labels"], zs_result["scores"]):
  print(f"Label: {label} -> Score: {score:.4f}")