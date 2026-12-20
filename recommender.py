# Tech Stack Recommender - DecodeLabs AI Internship, Project 3
# Takes 3+ skills from the user and suggests the best matching job roles.
# Method: TF-IDF weights + cosine similarity (content based filtering)

import csv
import math

DATA_FILE = "raw_skills.csv"
TOP_N = 3
MIN_SKILLS = 3

# some people type the same skill in a different way, so I map them
# to the names used in the dataset (the slides say the vocabulary must match)
aliases = {
    "cloud computing": "cloud",
    "ml": "machine learning",
    "js": "javascript",
    "node": "node.js",
    "nodejs": "node.js",
    "k8s": "kubernetes",
    "cicd": "ci/cd",
    "ci cd": "ci/cd",
    "dsa": "data structures",
    "data structure": "data structures",
    "dl": "deep learning",
    "natural language processing": "nlp",
    "api": "apis",
    "web design": "ui design",
}


def load_roles(filename):
    # reads the csv and returns a dictionary {role: [skills]}
    roles = {}
    with open(filename, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            skills = [s.strip().lower() for s in row["skills"].split(";")]
            roles[row["role"]] = skills
    return roles


def get_vocabulary(roles):
    # all the unique skills in the dataset (this is our vector space)
    vocab = set()
    for skills in roles.values():
        vocab.update(skills)
    return sorted(vocab)


def calc_idf(roles, vocab):
    # IDF = log(total roles / roles that contain the skill)
    total = len(roles)
    idf = {}
    for skill in vocab:
        count = 0
        for skills in roles.values():
            if skill in skills:
                count += 1
        idf[skill] = math.log(total / count)
    return idf


def role_vector(skills, vocab, idf):
    # TF = 1 / number of skills of the role (each skill appears once)
    # weight = TF * IDF
    vector = []
    for skill in vocab:
        if skill in skills:
            vector.append((1 / len(skills)) * idf[skill])
        else:
            vector.append(0)
    return vector


def user_vector(user_skills, vocab, idf):
    # user has 1 for the skills they typed, multiplied by IDF
    vector = []
    for skill in vocab:
        if skill in user_skills:
            vector.append(1 * idf[skill])
        else:
            vector.append(0)
    return vector


def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    len_a = math.sqrt(sum(x * x for x in a))
    len_b = math.sqrt(sum(y * y for y in b))
    if len_a == 0 or len_b == 0:
        return 0  # avoids dividing by zero (cold start case)
    return dot / (len_a * len_b)


def clean_skill(text):
    text = text.lower().strip()
    return aliases.get(text, text)


def ask_user(vocab):
    # step 1 - ingestion: get the skills from the user
    print("Enter at least 3 skills separated by commas.")
    print("Example: python, cloud computing, automation")
    print("(type 'list' to see all skills I know, 'quit' to exit)")

    while True:
        raw = input("\nYour skills: ").strip().lower()

        if raw in ("quit", "exit"):
            return None
        if raw == "list":
            print("Known skills:", ", ".join(vocab))
            continue

        entered = [clean_skill(s) for s in raw.split(",") if s.strip() != ""]
        entered = list(dict.fromkeys(entered))  # remove duplicates, keep order

        valid = [s for s in entered if s in vocab]
        unknown = [s for s in entered if s not in vocab]

        if unknown:
            print("I don't know these skills:", ", ".join(unknown))

        if len(valid) < MIN_SKILLS:
            print(f"Please give at least {MIN_SKILLS} skills that I know. Type 'list' to see them.")
            continue

        return valid


def recommend(user_skills, roles, vocab, idf):
    # step 2 - scoring
    u_vec = user_vector(user_skills, vocab, idf)
    scores = []
    for role, skills in roles.items():
        r_vec = role_vector(skills, vocab, idf)
        score = cosine_similarity(u_vec, r_vec)
        scores.append((role, score))

    # step 3 - sorting (highest first)
    scores.sort(key=lambda item: item[1], reverse=True)

    # step 4 - filtering (only top N, and skip roles with 0 match)
    scores = [item for item in scores if item[1] > 0]
    return scores[:TOP_N]


def show_results(top, user_skills, roles):
    print("\n--- Top", TOP_N, "career paths for you ---")
    rank = 1
    for role, score in top:
        have = [s for s in roles[role] if s in user_skills]
        need = [s for s in roles[role] if s not in user_skills]
        print(f"\n{rank}. {role}  ({score * 100:.1f}% match)")
        print("   You already have:", ", ".join(have) if have else "-")
        print("   Skills to learn :", ", ".join(need) if need else "nothing, you have them all!")
        rank += 1


def main():
    roles = load_roles(DATA_FILE)
    vocab = get_vocabulary(roles)
    idf = calc_idf(roles, vocab)

    print("=== Tech Stack Recommender ===")

    while True:
        user_skills = ask_user(vocab)
        if user_skills is None:
            break

        top = recommend(user_skills, roles, vocab, idf)

        # cold start: if nothing matches, show common roles instead
        if len(top) == 0:
            print("\nNo match found. Showing popular roles instead:")
            for role in ["Software Engineer", "Data Analyst", "Full Stack Developer"]:
                print(" -", role)
        else:
            show_results(top, user_skills, roles)

        again = input("\nTry again? (y/n): ").strip().lower()
        if again != "y":
            break

    print("\nThanks for using the recommender. Bye!")


if __name__ == "__main__":
    main()
