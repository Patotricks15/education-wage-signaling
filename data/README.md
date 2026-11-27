# Data

## Source

- **Dataset:** "Wages by Education in the USA (1973-2022)", Kaggle ref `asaniczka/wages-by-education-in-the-usa-1973-2022`.
- **Original source (per Kaggle metadata):** Economic Policy Institute, *State of Working America* Data Library (https://www.epi.org/data/).
- **Content:** one row per year, 1973–2022. Mean hourly wages by highest education level (less than high school, high school, some college, bachelor's, advanced), for all workers and for men, women, white, Black and Hispanic workers (including race × gender cells). The table is **aggregated**: it contains no individual records and no experience variable.
- **Licence:** CC0-1.0. Reported by the Kaggle CLI during download and in the dataset metadata.
- **Units:** the metadata does not state the wage unit or price basis. Treat values as "source units".

## Download

The raw file is not committed (`data/raw/` is gitignored). From the project root:

```bash
env -u KAGGLE_API_TOKEN /home/patotricks15/.local/share/kaggle-venv/bin/kaggle datasets download \
  -d asaniczka/wages-by-education-in-the-usa-1973-2022 -p data/raw --unzip
```

Any Kaggle CLI works, as long as the file ends up at `data/raw/wages_by_education.csv`. Kaggle credentials must be configured in `~/.kaggle`; they are not stored in this repository.
