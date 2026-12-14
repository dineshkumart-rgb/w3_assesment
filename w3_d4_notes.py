BERT vs GPT Comparison Table:

1. Architecture:
   - BERT: Encoder-only Transformer
   - GPT: Decoder-only Transformer

2. Reads / Writes:
   - BERT: Reads context bidirectionally (both left and right words together)
   - GPT: Writes text left-to-right (autoregressive word-by-word generation)

3. Best For:
   - BERT: Text understanding, classification, NER, fill-mask
   - GPT: Text generation, drafting replies, summarisation

4. Example Tasks:
   - BERT: Ticket classification, sentiment analysis, intent detection
   - GPT: Drafting customer support replies, code/text completion

Why BERT for Ticket Classification and GPT for Drafting Replies (4 lines):
1. Ticket classification requires understanding the full context of a customer's message from both directions, which BERT's encoder architecture handles accurately.
2. BERT maps input text directly to fixed category labels without generating extra text.
3. Drafting replies requires generating fluent, natural sentences word-by-word based on previous context, which GPT's autoregressive decoder excels at.
4. Combining both lets BERT route the ticket first and GPT draft a tailored response afterward.
5.