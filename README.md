# Tech Stack Recommender

Project 3 of my DecodeLabs Artificial Intelligence internship (Batch 2026).

A Python program that asks for at least 3 of your skills and recommends the 3 job roles that match them best. It uses content-based filtering with TF-IDF weights and cosine similarity. No external libraries are needed.

## How to run

1. Install Python 3
2. Keep `recommender.py` and `raw_skills.csv` in the same folder
3. Run:

```
python recommender.py
```

Type skills separated by commas, for example `python, cloud computing, automation`.
Type `list` to see every skill the program knows, or `quit` to exit.

## Files

| File | What it is |
|---|---|
| `recommender.py` | main program |
| `raw_skills.csv` | dataset of 17 job roles and their skills |
| `sample_output.txt` | example run |

## How it works

The project follows the 4-step pipeline from the training kit:

1. **Ingestion:** take at least 3 skills from the user (unknown skills are rejected, and a few aliases like `ml` or `k8s` are converted to the dataset names).
2. **Scoring:** convert the user and every job role into TF-IDF vectors and calculate the cosine similarity.
3. **Sorting:** order the roles from highest to lowest score.
4. **Filtering:** keep only the Top 3 and show the skills the user already has and the ones they still need to learn.

## Theory

**Content-based filtering** recommends items by comparing the user's preferences with the attributes of the items. It does not need data about other users. Here the "items" are job roles and the "attributes" are skills.

**Vector mapping:** computers work with numbers, so each role and the user are turned into a list of numbers, one position per skill in the dataset. The user and the roles must use the same skill names, otherwise the comparison fails.

**TF-IDF:** a plain 1/0 match treats every skill equally, but a skill like `python` appears in many roles and tells us little, while `terraform` is rare and tells us more.
- TF = 1 / number of skills in the role
- IDF = log(total roles / roles containing the skill)
- weight = TF x IDF

**Cosine similarity:** measures the angle between two vectors:

```
cos(theta) = (A . B) / (|A| x |B|)
```

Since all weights are zero or positive, the score is between 0 and 1, which is shown as a match percentage. It is better than Euclidean distance here because it compares direction, not size, so a role with many skills is not unfairly punished.

**Cold start problem:** a new user with no known skills has a vector of zeros, so every score is 0. The program handles this by asking for at least 3 valid skills (like an onboarding survey) and falling back to popular roles if nothing matches.

## Limitations

- The dataset is small and was written by hand, so the results are only as good as the data.
- Skills must match the dataset names (only a few aliases are handled).
- It does not know skill levels, so someone who has used Python for 5 years and a beginner look the same.

## Future improvements

- Load a bigger dataset
- Let users rate their skill level
- Use fuzzy matching for misspelled skills
- Build a simple web interface
