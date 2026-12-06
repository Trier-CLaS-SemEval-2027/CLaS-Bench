import os


def _select_stratified_indices(total_questions, k, seed=42):
    """
    Pick k questions evenly across the 7 topic groups in CLaS-Bench.

    The 70 benchmark questions are ordered in 7 groups of 10 by topic
    (advice, knowledge, roleplay, opinion, reasoning, counterfactual, writing).
    Instead of taking the first k questions (which would miss later topics),
    this picks an equal share from every topic using a fixed seed so every
    language gets the exact same questions.
    """
    if k >= total_questions:
        return list(range(total_questions))

    from sklearn.model_selection import train_test_split

    all_indices = list(range(total_questions))
    domain_strata = [i // 10 for i in all_indices]
    selected, _ = train_test_split(
        all_indices,
        train_size=k,
        stratify=domain_strata,
        random_state=seed,
    )
    return sorted(selected)


def get_test_questions(data_dir="data", k=70):
    """
    Load test questions from language-specific data files, or directly from
    the Hugging Face 'DGurgurov/CLaS-Bench' dataset if local files are missing.
    Can be overridden via CLAS_BENCH_K environment variable.
    When k < 70, draws a reproducible stratified sample across the 7 domain blocks.
    """
    k = int(os.environ.get("CLAS_BENCH_K", k))
    raw_questions = {}

    if os.path.exists(data_dir):
        for filename in sorted(os.listdir(data_dir)):
            if filename.endswith(".txt"):
                lang_code = filename.replace(".txt", "")
                filepath = os.path.join(data_dir, filename)
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        lines = f.readlines()
                    raw_questions[lang_code] = [line.strip() for line in lines if line.strip()]
                except Exception as e:
                    print(f"Error loading {filename}: {e}")

    if not raw_questions:
        print(f"Local '{data_dir}/' not found; loading 'DGurgurov/CLaS-Bench' from Hugging Face...")
        from datasets import load_dataset
        from collections import defaultdict

        ds = load_dataset("DGurgurov/CLaS-Bench", data_dir="all", split="train")
        grouped = defaultdict(dict)
        for row in ds:
            lang_code = "cs" if row["language_code"] == "cz" else row["language_code"]
            grouped[lang_code][row["question_id"]] = row["question"].strip()

        for lang_code, q_map in grouped.items():
            raw_questions[lang_code] = [q_map[qid] for qid in sorted(q_map)]

    if not raw_questions:
        raise ValueError("Failed to load test questions from local directory or Hugging Face.")

    n_total = min(len(qs) for qs in raw_questions.values())
    selected_idx = _select_stratified_indices(n_total, k, seed=42)
    if k < n_total:
        q_ids_1based = [i + 1 for i in selected_idx]
        print(f"Stratified sample of k={len(selected_idx)}/{n_total} parallel question_ids (seed=42): {q_ids_1based}")

    test_questions = {
        lang_code: [qs[i] for i in selected_idx]
        for lang_code, qs in sorted(raw_questions.items())
    }
    for lang_code, qs in test_questions.items():
        print(f"Loaded {len(qs)} questions for {lang_code}")

    print(f"\nSuccessfully loaded {len(test_questions)} languages")
    return test_questions
