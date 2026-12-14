from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, pipeline

# 1. Load bert-base-uncased with fill-mask pipeline and predict missing word in 3 sentences
fill_mask_pipe = pipeline("fill-mask", model="bert-base-uncased")

mask_sentences = [
    "Python is a popular language for [MASK] learning.",
    "The support team resolved the customer [MASK] quickly.",
    "A clean dataset improves model [MASK] during training.",
]

print("--- Fill-Mask Predictions (BERT) ---")
for sentence in mask_sentences:
  preds = fill_mask_pipe(sentence, top_k=2)
  print(f"\nSentence: {sentence}")
  for p in preds:
    print(f"  Token: {p['token_str']} | Score: {p['score']:.4f}")

# 2. Load gpt2 with text-generation and generate 3 continuations
gen_pipe = pipeline("text-generation", model="gpt2")
prompt = "Automated ticket routing helps engineering teams"

print("\n--- Text Generation Continuations (GPT-2) ---")
for idx in range(3):
  output = gen_pipe(
      prompt,
      max_new_tokens=30,
      temperature=0.7,
      do_sample=True,
      pad_token_id=gen_pipe.tokenizer.eos_token_id,
  )
  print(f"\nContinuation {idx + 1}:")
  print(output[0]["generated_text"])

# 3. Count parameters of both models
bert_model = AutoModelForMaskedLM.from_pretrained("bert-base-uncased")
gpt2_model = AutoModelForCausalLM.from_pretrained("gpt2")

bert_params = sum(p.numel() for p in bert_model.parameters())
gpt2_params = sum(p.numel() for p in gpt2_model.parameters())

print("\n--- Model Parameter Counts ---")
print(f"bert-base-uncased total parameters: {bert_params:,}")
print(f"gpt2 total parameters: {gpt2_params:,}")