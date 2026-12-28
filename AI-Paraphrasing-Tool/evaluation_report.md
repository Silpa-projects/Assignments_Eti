# Evaluation Report: AI Paraphrasing Tool

## Models
- Paraphrasing: humarin/chatgpt_paraphraser_on_T5_base
- Semantic similarity: sentence-transformers/all-MiniLM-L6-v2
- Fluency: gpt2
- Grammar and spelling: LanguageTool

## Sample outputs

**Sample 1**

- Input: Artificial intelligence is changing the way businesses operate.
- Output: The impact of artificial intelligence on businesses is significant.
- Reference: AI is transforming how companies work.

**Sample 2**

- Input: The meeting was postponed because several members were unable to attend.
- Output: The meeting was rescheduled because a number of members could not make it.
- Reference: Since a number of members could not come, the meeting was rescheduled.

**Sample 3**

- Input: Regular exercise can reduce the risk of many chronic diseases.
- Output: Many chronic diseases can be prevented by engaging in regular exercise.
- Reference: Exercising often lowers the chance of developing many long-term illnesses.

**Sample 4**

- Input: Students should review their notes daily to remember information better.
- Output: Reviewing one's notes on a daily basis is essential for students to enhance their memory.
- Reference: To retain information, students ought to go over their notes every day.

**Sample 5**

- Input: The company reported a 15 percent increase in sales during 2025.
- Output: Sales were also up 15 percent in 2025, according to the company.
- Reference: In 2025, the firm's sales grew by 15 percent.

**Sample 6**

- Input: Climate change is one of the most serious problems that the world is facing today.
- Output: The world is currently confronted with a significant issue of climate change.
- Reference: Today, climate change ranks among the gravest challenges for the world.

## Scores

| Sample | BLEU | ROUGE-L | Similarity | Originality | Perplexity | Issues left |
|---|---|---|---|---|---|---|
| 1 | 5.0 | 0.13 | 0.83 | 0.65 | 31.7 | 0.0 |
| 2 | 45.7 | 0.48 | 0.84 | 0.58 | 18.2 | 0.0 |
| 3 | 3.4 | 0.09 | 0.91 | 0.71 | 21.4 | 0.0 |
| 4 | 3.7 | 0.21 | 0.90 | 0.69 | 47.9 | 0.0 |
| 5 | 8.9 | 0.27 | 0.89 | 0.65 | 25.2 | 0.0 |
| 6 | 7.3 | 0.17 | 0.83 | 0.78 | 23.5 | 0.0 |
| Average | 12.3 | 0.23 | 0.87 | 0.68 | 28.0 | 0.0 |

## How to read the scores
- BLEU (0-100) and ROUGE-L (0-1): word overlap with the reference. A valid paraphrase can score low because there are many correct wordings.
- Similarity: closeness in meaning to the input (higher is better).
- Originality: 1 minus ROUGE-L against the input (higher means more rewording).
- Perplexity: fluency according to GPT-2 (lower is better).

## Limitations
- Only six samples, so results are indicative, not a full benchmark.
- Originality measures wording change, not plagiarism against external sources.
- Similarity scores can miss small but important changes, such as a lost negation.
- Sentences are paraphrased one at a time, and English only is supported.
## Analysis
- Average semantic similarity was 0.87 and average originality 0.68, showing substantial rewording.
- LanguageTool reported no remaining issues.
- Sample 2 performed best against its reference (BLEU 45.7). 
- Sample 3 overstated the claim ("reduce the risk" became "can be prevented") despite having the highest similarity (0.91).
- Sample 5 added the word "also". 
- Samples 1 and 6 lost some detail.
- This shows that outputs still need human review.