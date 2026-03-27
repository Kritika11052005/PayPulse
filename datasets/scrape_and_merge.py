import pandas as pd
from google_play_scraper import Sort, reviews
import os
import time

# ─────────────────────────────────────────
#  STEP 1 — Scrape fresh reviews (2024-25)
# ─────────────────────────────────────────

apps = {
    'GPay':     'com.google.android.apps.nbu.paisa.user',
    'Paytm':    'net.one97.paytm',
    'PhonePe':  'com.phonepe.app'
}

print("Starting scraping... this takes ~3-5 minutes\n")

scraped_frames = []

for app_name, app_id in apps.items():
    print(f"Scraping {app_name}...")
    try:
        result, _ = reviews(
            app_id,
            lang='en',
            country='in',
            sort=Sort.NEWEST,
            count=3000          # 3000 fresh reviews per app
        )
        df_temp = pd.DataFrame(result)
        df_temp = df_temp[['content', 'score', 'at', 'thumbsUpCount']]
        df_temp.rename(columns={
            'content':       'review',
            'score':         'rating',
            'at':            'date',
            'thumbsUpCount': 'helpful_count'
        }, inplace=True)
        df_temp['app']    = app_name
        df_temp['source'] = 'scraped_2025'
        scraped_frames.append(df_temp)
        print(f"  ✓ {len(df_temp)} reviews scraped for {app_name}")
        time.sleep(2)          # be polite to the API
    except Exception as e:
        print(f"  ✗ Failed for {app_name}: {e}")

df_scraped = pd.concat(scraped_frames, ignore_index=True)
print(f"\nTotal scraped reviews : {len(df_scraped)}\n")

# ─────────────────────────────────────────
#  STEP 2 — Load the existing Kaggle CSVs
# ─────────────────────────────────────────

script_dir = os.path.dirname(os.path.abspath(__file__))

file_map = {
    'GPay':    'GooglePayIndia.csv',
    'Paytm':   'PaytmIndia.csv',
    'PhonePe': 'PhonePayIndia.csv'
}

kaggle_frames = []

for app_name, filename in file_map.items():
    filepath = os.path.join(script_dir, filename)
    try:
        df_k = pd.read_csv(filepath, encoding='utf-8', on_bad_lines='skip')
        print(f"Loaded {filename}  →  {len(df_k)} rows  |  columns: {list(df_k.columns)}")
        kaggle_frames.append((app_name, df_k))
    except Exception as e:
        print(f"Could not load {filename}: {e}")

# ─────────────────────────────────────────
#  STEP 3 — Normalise Kaggle column names
#  (we'll auto-detect the review & rating
#   columns from what's actually in each file)
# ─────────────────────────────────────────

REVIEW_ALIASES = ['review', 'content', 'text', 'comment',
                  'reviewtext', 'review_text', 'Review', 'Content']
RATING_ALIASES = ['rating', 'score', 'stars', 'star',
                  'Rating', 'Score', 'Stars']
DATE_ALIASES   = ['date', 'at', 'time', 'reviewdate',
                  'review_date', 'Date', 'Time']

def find_col(df, aliases):
    for a in aliases:
        if a in df.columns:
            return a
    return None

normalised_kaggle = []

for app_name, df_k in kaggle_frames:
    rc = find_col(df_k, REVIEW_ALIASES)
    sc = find_col(df_k, RATING_ALIASES)
    dc = find_col(df_k, DATE_ALIASES)

    if rc is None:
        print(f"⚠ Could not find review column in {app_name} kaggle file — skipping")
        continue

    df_norm = pd.DataFrame()
    df_norm['review']        = df_k[rc].astype(str)
    df_norm['rating']        = pd.to_numeric(df_k[sc], errors='coerce') if sc else None
    df_norm['date']          = df_k[dc] if dc else None
    df_norm['helpful_count'] = 0
    df_norm['app']           = app_name
    df_norm['source']        = 'kaggle_existing'
    normalised_kaggle.append(df_norm)
    print(f"  ✓ Normalised {app_name} kaggle data  →  {len(df_norm)} rows")

df_kaggle = pd.concat(normalised_kaggle, ignore_index=True) if normalised_kaggle else pd.DataFrame()

# ─────────────────────────────────────────
#  STEP 4 — Merge both sources
# ─────────────────────────────────────────

df_merged = pd.concat([df_kaggle, df_scraped], ignore_index=True)

# Basic cleaning
df_merged.drop_duplicates(subset=['review', 'app'], inplace=True)
df_merged.dropna(subset=['review'], inplace=True)
df_merged = df_merged[df_merged['review'].str.strip() != '']
df_merged = df_merged[df_merged['review'].str.len() > 5]

# Save
output_path = os.path.join(script_dir, 'UPIReviewBench_2025.csv')
df_merged.to_csv(output_path, index=False, encoding='utf-8')

# ─────────────────────────────────────────
#  STEP 5 — Summary report
# ─────────────────────────────────────────

print("\n" + "="*50)
print("       PAYPULSE — UPIReviewBench-2025")
print("="*50)
print(f"Total reviews          : {len(df_merged):,}")
print(f"From Kaggle (existing) : {len(df_kaggle):,}")
print(f"From scraping (fresh)  : {len(df_scraped):,}")
print(f"\nBreakdown by app:")
print(df_merged['app'].value_counts().to_string())
print(f"\nBreakdown by source:")
print(df_merged['source'].value_counts().to_string())
print(f"\nRating distribution:")
print(df_merged['rating'].value_counts().sort_index().to_string())
print(f"\n✓ Saved to: {output_path}")
print("="*50)