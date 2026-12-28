"""Builds Data/train_sentiment.csv from the Kaggle sentiment JSON files.

Each file Data/train_sentiment/<PetID>.json holds the Google NLP analysis of the
pet's description; the document-level score and magnitude are extracted.
"""
import csv
import glob
import json
import os

DATA_DIR = 'Data'

rows = []
for path in sorted(glob.glob(os.path.join(DATA_DIR, 'train_sentiment', '*.json'))):
    with open(path, encoding='utf-8') as f:
        sentiment = json.load(f)['documentSentiment']
    pet_id = os.path.splitext(os.path.basename(path))[0]
    rows.append((pet_id, sentiment['score'], sentiment['magnitude']))

with open(os.path.join(DATA_DIR, 'train_sentiment.csv'), 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['PetID', 'SentimentScore', 'SentimentMagnitude'])
    writer.writerows(rows)

print(f'Written sentiment for {len(rows)} pets')
