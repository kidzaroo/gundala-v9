
import json
import csv

# Nama file input dan output
input_file = "data/hard_negative.json"  # Ganti dengan nama file JSON Anda
output_file = "outputs/domain/hard_negative.csv"

# Membaca JSON dan menyimpan ke CSV
with open(input_file, "r", encoding="utf-8") as infile, \
     open(output_file, "w", newline="", encoding="utf-8") as outfile:

    writer = csv.writer(outfile)

    # Header CSV
    writer.writerow(["query", "qtype_name"])

    for line in infile:
        try:
            data = json.loads(line)

            query = data.get("query", "")
            qtype_name = data.get("qtype_name", "")

            writer.writerow([query, qtype_name])

        except json.JSONDecodeError:
            continue

print(f"Data berhasil disimpan ke {output_file}")
