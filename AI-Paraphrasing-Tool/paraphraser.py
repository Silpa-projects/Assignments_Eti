"""AI-powered paraphrasing tool (console only).

Pipeline for each sentence:
  1. A fine-tuned T5 model generates several candidate paraphrases.
  2. Each candidate is scored for meaning, originality and fluency.
  3. The best one is checked for grammar and spelling.
"""
import argparse
import re

import language_tool_python
import nltk
import torch
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer, util
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, GPT2LMHeadModel

PARAPHRASE_MODEL = "humarin/chatgpt_paraphraser_on_T5_base"
SIMILARITY_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FLUENCY_MODEL = "gpt2"
MIN_SIMILARITY = 0.80  # candidates below this are treated as changing the meaning


class Paraphraser:
    def __init__(self):
        nltk.download("punkt_tab", quiet=True)  # sentence splitter data
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(PARAPHRASE_MODEL)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(PARAPHRASE_MODEL).to(self.device).eval()
        self.embedder = SentenceTransformer(SIMILARITY_MODEL, device=self.device)
        self.lm_tokenizer = AutoTokenizer.from_pretrained(FLUENCY_MODEL)
        self.lm = GPT2LMHeadModel.from_pretrained(FLUENCY_MODEL).to(self.device).eval()
        self.grammar = language_tool_python.LanguageTool("en-US")
        self.rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    # ---------- generation ----------
    def generate(self, sentence, n=8):
        """Return up to n candidate paraphrases using beam search."""
        inputs = self.tokenizer("paraphrase: " + sentence, return_tensors="pt",
                                truncation=True, max_length=256).to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, max_new_tokens=256, num_beams=n, num_return_sequences=n,
                encoder_no_repeat_ngram_size=6,  # blocks copying long phrases
                no_repeat_ngram_size=3)
        texts = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        return list(dict.fromkeys(t.strip() for t in texts if t.strip()))

    # ---------- scoring ----------
    def similarity(self, a, b):
        """Cosine similarity of sentence embeddings (meaning preservation)."""
        emb = self.embedder.encode([a, b], convert_to_tensor=True)
        return float(util.cos_sim(emb[0], emb[1]))

    def originality(self, source, output):
        """1 - ROUGE-L F-score: higher means the wording changed more."""
        return 1 - self.rouge.score(source, output)["rougeL"].fmeasure

    def perplexity(self, text):
        """GPT-2 perplexity: lower means more fluent."""
        ids = self.lm_tokenizer(text, return_tensors="pt", truncation=True,
                                max_length=1024).input_ids.to(self.device)
        if ids.shape[1] < 2:
            return float("inf")
        with torch.no_grad():
            loss = self.lm(ids, labels=ids).loss
        return float(torch.exp(loss))

    # ---------- checks ----------
    def check_grammar(self, text):
        """Return (corrected_text, list_of_issues) for grammar and spelling."""
        matches = self.grammar.check(text)
        corrected = language_tool_python.utils.correct(text, matches)
        return corrected, [m.message for m in matches]

    @staticmethod
    def same_numbers(a, b):
        """Guard against the model changing or dropping figures."""
        pattern = r"\d+(?:\.\d+)?"
        return sorted(re.findall(pattern, a)) == sorted(re.findall(pattern, b))

    # ---------- pipeline ----------
    def best_candidate(self, sentence):
        scored = []
        for cand in self.generate(sentence):
            sim = self.similarity(sentence, cand)
            if sim < MIN_SIMILARITY or not self.same_numbers(sentence, cand):
                continue
            fluency = 1 / (1 + self.perplexity(cand) / 100)  # scaled to 0..1
            score = 0.4 * sim + 0.4 * self.originality(sentence, cand) + 0.2 * fluency
            scored.append((score, cand))
        # If nothing is safe, keep the original sentence rather than distort it.
        return max(scored)[1] if scored else sentence

    def paraphrase(self, text):
        """Paraphrase a block of text, keeping its paragraph breaks."""
        paragraphs, issues_found = [], []
        for para in filter(str.strip, text.split("\n")):
            sentences = []
            for sentence in nltk.sent_tokenize(para):
                fixed, issues = self.check_grammar(self.best_candidate(sentence))
                sentences.append(fixed)
                issues_found += issues
            paragraphs.append(" ".join(sentences))
        output = "\n".join(paragraphs)
        return {
            "output": output,
            "similarity": self.similarity(text, output),
            "originality": self.originality(text, output),
            "perplexity": self.perplexity(output),
            "issues_fixed": issues_found,
            "issues_remaining": len(self.grammar.check(output)),
        }


def main():
    parser = argparse.ArgumentParser(description="AI paraphrasing tool")
    parser.add_argument("--text", help="text to paraphrase")
    parser.add_argument("--file", help="path to a .txt file to paraphrase")
    args = parser.parse_args()

    if args.file:
        with open(args.file, encoding="utf-8") as f:
            text = f.read()
    else:
        text = args.text or input("Enter text to paraphrase:\n> ")
    if not text.strip():
        parser.error("no input text")

    result = Paraphraser().paraphrase(text)
    print("\nParaphrased text:\n" + result["output"])
    print(f"\nSemantic similarity : {result['similarity']:.3f}")
    print(f"Originality         : {result['originality']:.3f}")
    print(f"Perplexity (GPT-2)  : {result['perplexity']:.1f}")
    print(f"Grammar/spelling    : {len(result['issues_fixed'])} flagged, "
          f"{result['issues_remaining']} remaining")


if __name__ == "__main__":
    main()
