import csv
import shutil
import sys

if len(sys.argv) != 2:
    sys.exit("Usage: python remove_letter.py <LETTER>")

letter = sys.argv[1].upper()
path = "Data/landmarks.csv"

shutil.copy(path, "Data/landmarks_backup.csv")   # safety copy

with open(path, newline="") as f:
    rows = list(csv.reader(f))

kept = [r for r in rows if r and r[0] != letter]

with open(path, "w", newline="") as f:
    csv.writer(f).writerows(kept)

print(f"Removed {len(rows) - len(kept)} samples of {letter}. "
      f"{len(kept)} samples remain.")