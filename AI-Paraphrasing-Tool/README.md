# AI-powered paraphrasing tool

## Run on Google Colab (easiest)
Upload the zip, then run in cells:

    !unzip paraphraser.zip
    !pip install -r requirements.txt
    !python paraphraser.py --text "Artificial intelligence is changing the way businesses operate."
    !python evaluate.py

## Run locally
Needs Python 3.10+ and Java 17+ (used by LanguageTool).

    pip install -r requirements.txt
    python paraphraser.py                  # type text when asked
    python paraphraser.py --file input.txt

The first run downloads the models, so it needs internet access.

## How it works
1. NLTK splits the text into sentences.
2. A T5 paraphrasing model proposes up to 8 candidates per sentence.
3. Candidates that drift in meaning or change numbers are rejected.
4. The rest are ranked: 40% similarity, 40% originality, 20% fluency.
5. LanguageTool corrects grammar and spelling.

The models are pre-trained; no additional fine-tuning is done.
