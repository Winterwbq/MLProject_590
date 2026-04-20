# Data Files

The raw v03 `.out` files are required to rerun the parser and training scripts, but they are not duplicated inside this folder because the raw dataset is about 1.6 GB.

Use `raw_v03_manifest/raw_v03_sha256.txt` to verify that the raw files match the dataset used for the report.

Small processed metadata tables are included:

| File | Purpose |
|---|---|
| `processed_tables/parser_summary.csv` | Confirms total parsed case and reaction dimensions. |
| `processed_tables/parser_file_summary.csv` | Confirms each power file contributed the expected number of cases. |
| `processed_tables/species_map.csv` | Maps input species IDs and labels. |
| `processed_tables/reaction_map.csv` | Maps reaction IDs to RATE CONST and SUPER RATE target columns. |
