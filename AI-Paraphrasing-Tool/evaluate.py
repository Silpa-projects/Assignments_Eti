"""Run the tool on sample texts and write evaluation_report.md."""
import sacrebleu
from rouge_score import rouge_scorer

from paraphraser import FLUENCY_MODEL, PARAPHRASE_MODEL, SIMILARITY_MODEL, Paraphraser

# (input, human-written reference paraphrase)
SAMPLES = [
    ("Artificial intelligence is changing the way businesses operate.",
     "AI is transforming how companies work."),
    ("The meeting was postponed because several members were unable to attend.",
     "Since a number of members could not come, the meeting was rescheduled."),
    ("Regular exercise can reduce the risk of many chronic diseases.",
     "Exercising often lowers the chance of developing many long-term illnesses."),
    ("Students should review their notes daily to remember information better.",
     "To retain information, students ought to go over their notes every day."),
    ("The company reported a 15 percent increase in sales during 2025.",
     "In 2025, the firm's sales grew by 15 percent."),
    ("Climate change is one of the most serious problems that the world is facing today.",
     "Today, climate change ranks among the gravest challenges for the world."),
]


def main():
    tool = Paraphraser()
    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rows, details = [], []
    for i, (source, reference) in enumerate(SAMPLES, 1):
        r = tool.paraphrase(source)
        out = r["output"]
        rows.append([
            sacrebleu.sentence_bleu(out, [reference]).score,
            rouge.score(reference, out)["rougeL"].fmeasure,
            r["similarity"], r["originality"], r["perplexity"], r["issues_remaining"],
        ])
        details.append(f"**Sample {i}**\n\n- Input: {source}\n- Output: {out}\n- Reference: {reference}\n")
        print(f"[{i}/{len(SAMPLES)}] {out}")

    averages = [sum(col) / len(col) for col in zip(*rows)]
    lines = [
        "# Evaluation Report: AI Paraphrasing Tool", "",
        "## Models",
        f"- Paraphrasing: {PARAPHRASE_MODEL}",
        f"- Semantic similarity: {SIMILARITY_MODEL}",
        f"- Fluency: {FLUENCY_MODEL}",
        "- Grammar and spelling: LanguageTool", "",
        "## Sample outputs", "", *details,
        "## Scores", "",
        "| Sample | BLEU | ROUGE-L | Similarity | Originality | Perplexity | Issues left |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, v in [*enumerate(rows, 1), ("Average", averages)]:
        lines.append(f"| {name} | {v[0]:.1f} | {v[1]:.2f} | {v[2]:.2f} | {v[3]:.2f} | {v[4]:.1f} | {v[5]:.1f} |")
    lines += [
        "", "## How to read the scores",
        "- BLEU (0-100) and ROUGE-L (0-1): word overlap with the reference. A valid paraphrase "
        "can score low because there are many correct wordings.",
        "- Similarity: closeness in meaning to the input (higher is better).",
        "- Originality: 1 minus ROUGE-L against the input (higher means more rewording).",
        "- Perplexity: fluency according to GPT-2 (lower is better).", "",
        "## Limitations",
        "- Only six samples, so results are indicative, not a full benchmark.",
        "- Originality measures wording change, not plagiarism against external sources.",
        "- Similarity scores can miss small but important changes, such as a lost negation.",
        "- Sentences are paraphrased one at a time, and English only is supported.",
    ]
    with open("evaluation_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("Saved evaluation_report.md")


if __name__ == "__main__":
    main()
