# GenAI data workflow

A small example of using a generative AI model inside a data workflow. The script reads customer comments from a CSV file, asks Gemini to label each one as positive, negative or neutral, and saves the results to a new CSV.

It runs at no cost: Google Cloud Shell is free, and the Gemini API key comes from Google AI Studio's free tier with no billing account attached.

The comments in `comments.csv` are made up for this example.

## Files

- `comments.csv`: 20 sample comments (input)
- `classify.py`: sends each comment to Gemini and saves `comments_labeled.csv`
- `comments_labeled.csv`: the labeled output
- `setkey`: stores your API key in your home folder, outside this repo
- `run`: runs the classifier with your saved key

## Running it

1. Get a free API key at https://aistudio.google.com (do not add billing).
2. `pip install -r requirements.txt`
3. `bash setkey` and paste the key.
4. `bash run`

The script waits a few seconds between requests to stay inside the free-tier rate limit, so 20 comments take about three minutes.

To use a different model, set `GEMINI_MODEL` before running, for example `GEMINI_MODEL=gemini-flash-latest bash run`.
