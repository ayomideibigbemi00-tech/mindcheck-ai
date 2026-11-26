
import csv
from pathlib import Path
from collections import Counter

file_path = Path("project_dataset.csv")

required_columns = {
    "text", "depression", "anxiety", "source"
}

allowed_labels = {"0", "1"}

if not file_path.exists():
    print("Dataset file not found.")

else:
    with open(file_path, "r", encoding="utf-8") as file:

        reader = csv.DictReader(file)
        columns = set(reader.fieldnames or [])

        if not required_columns.issubset(columns):
            print("Error: Required columns are missing.")

        else:
            total_rows = 0
            valid_rows = 0
            empty_text = 0
            invalid_labels = 0
            missing_sources = 0
            duplicate_texts = 0

            seen_texts = set()
            label_counts = Counter()

            for row in reader:

                total_rows += 1

                text = (row.get("text") or "").strip()
                depression = (row.get("depression") or "").strip()
                anxiety = (row.get("anxiety") or "").strip()
                source = (row.get("source") or "").strip()

                # Check for empty text
                if not text:
                    empty_text += 1

                # Check for invalid labels
                labels_valid = (
                    depression in allowed_labels
                    and anxiety in allowed_labels
                )

                if not labels_valid:
                    invalid_labels += 1

                # Check for missing source
                if not source:
                    missing_sources += 1

                # Check for duplicate text
                if text:
                    cleaned_text = text.casefold()

                    if cleaned_text in seen_texts:
                        duplicate_texts += 1
                    else:
                        seen_texts.add(cleaned_text)

                # Count completely valid rows
                if text and labels_valid and source:
                    valid_rows += 1
                    label_counts[(depression, anxiety)] += 1

            print("\nDATA VALIDATION REPORT")
            print("----------------------")

            print("Total rows:", total_rows)
            print("Valid rows:", valid_rows)
            print("Empty text entries:", empty_text)
            print("Invalid labels:", invalid_labels)
            print("Missing sources:", missing_sources)
            print("Duplicate texts:", duplicate_texts)

            print("\nLABEL DISTRIBUTION")

            categories = {
                ("1", "0"): "Depression only",
                ("0", "1"): "Anxiety only",
                ("1", "1"): "Both",
                ("0", "0"): "Neither"
            }

            for combination, name in categories.items():
                print(name, ":", label_counts[combination])
