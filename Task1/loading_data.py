from datasets import load_dataset
import pandas as pd

ds = load_dataset("FareedKhan/1k_stories_100_genre", split="train")
df = ds.to_pandas()

print(df.shape)                      # confirm it's really 1000 rows
print(df["genre"].nunique())          # confirm 100 genres
print(df["genre"].value_counts())     # this is where you'll SEE the ~10-per-class problem we discussed for Task 2
print(df["story"].str.split().str.len().describe())  # word count distribution -- informs your chunk size