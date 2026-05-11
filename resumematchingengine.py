import math

# ─── SKILL_ALIASES (exact as provided) ───────────────────────────────────────
SKILL_ALIASES = {
    "python": "python", "pyhton": "python",
    "java": "java",
    "javascript": "javascript", "javascrpit": "javascript", "js": "javascript",
    "typescript": "typescript", "typescrpit": "typescript",
    "c++": "cpp", "cpp": "cpp",
    "r": "r",
    "kotlin": "kotlin",
    # ML / Data
    "machinelearning": "machine_learning", "machine learning": "machine_learning",
    "ml": "machine_learning", "sklearn": "machine_learning",
    "deeplearning": "deep_learning", "deep learning": "deep_learning",
    "deep-learning": "deep_learning",
    "tensorflow": "tensorflow", "pytorch": "pytorch", "keras": "keras",
    "nlp": "nlp", "bert": "bert", "xgboost": "xgboost",
    "feature engineering": "feature_engineering",
    "statistics": "statistics", "stats": "statistics",
    "regression": "regression", "clustering": "clustering",
    "data-viz": "data_visualization", "data visualization": "data_visualization",
    "data viz": "data_visualization", "matplotlib": "data_visualization",
    "tableau": "data_visualization", "power-bi": "data_visualization",
    "power bi": "data_visualization", "powerbi": "data_visualization",
    "pandas": "pandas", "numpy": "numpy",
    # Web — Frontend
    "react": "react", "reacts": "react", "reactjs": "react",
    "vue": "vue", "vue.js": "vue", "vuejs": "vue",
    "redux": "redux", "tailwind": "tailwind",
    "html/css": "html_css", "html css": "html_css", "html": "html_css", "css": "html_css",
    "jest": "jest", "graphql": "graphql",
    # Web — Backend
    "node.js": "nodejs", "nodejs": "nodejs", "node js": "nodejs",
    "flask": "flask",
    "spring boot": "spring_boot", "springboot": "spring_boot",
    "rest api": "rest_api", "rest": "rest_api", "restapi": "rest_api",
    "microservices": "microservices",
    # Databases
    "sql": "sql", "mysql": "mysql", "mysq": "mysql",
    "postgresql": "postgresql", "postgres": "postgresql",
    "mongodb": "mongodb", "redis": "redis",
    # DevOps / Cloud
    "docker": "docker",
    "kubernetes": "kubernetes", "kubernates": "kubernetes", "k8s": "kubernetes",
    "ci/cd": "ci_cd", "cicd": "ci_cd", "ci cd": "ci_cd",
    "aws": "aws",
    # Mobile
    "android": "android", "firebase": "firebase",
    # CS Fundamentals
    "algorithms": "algorithms", "algoritms": "algorithms",
    "data structure": "data_structures", "data structures": "data_structures",
    "competitive programming": "competitive_programming",
    # Design
    "ui/ux": "ui_ux", "ui ux": "ui_ux", "figma": "figma",
}

# ─── RAW RESUME DATA ─────────────────────────────────────────────────────────
RESUMES = [
    ("Arjun Sharma",    "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning"),
    ("Priya Nair",      "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS"),
    ("Rahul Gupta",     "Java, Spring Boot, MySql, Microservices, Docker, kubernates"),
    ("Sneha Patel",     "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib"),
    ("Vikram Singh",    "C++, Algoritms, Data Structure, competitive programming, python"),
    ("Ananya Krishnan", "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD"),
    ("Karan Mehta",     "Python, Sklearn, XGboost, feature engineering, SQL, tableau"),
    ("Deepika Rao",     "Java, Android, Kotlin, Firebase, REST, UI/UX, figma"),
    ("Aditya Kumar",    "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest"),
    ("Meera Iyer",      "python, R, statistics, ML, regression, clustering, Power-BI"),
]

# ─── JOB DESCRIPTIONS ────────────────────────────────────────────────────────
JDS = [
    ("JD-1", "Kakao (ML Engineer)",
     "Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, SQL, Data Visualization, NLP, BERT, Feature Engineering, Statistics"),
    ("JD-2", "Naver (Backend Engineer)",
     "Java, Spring Boot, MySQL, PostgreSQL, Microservices, Docker, Kubernetes, REST API, CI/CD, Redis"),
    ("JD-3", "Line (Frontend Engineer)",
     "JavaScript, React, Vue, TypeScript, REST API, HTML/CSS, Node.js, GraphQL, Redux, Jest, AWS"),
]


# ─── STEP 1 & 2: Normalize + Deduplicate ─────────────────────────────────────
def normalize_skills(raw):
    tokens = [t.strip().lower() for t in raw.split(",")]
    canonical = []
    seen = set()
    for token in tokens:
        if token in SKILL_ALIASES:
            c = SKILL_ALIASES[token]
            if c not in seen:
                seen.add(c)
                canonical.append(c)
    return canonical


# ─── STEP 3: Build Vocabulary ─────────────────────────────────────────────────
norm_resumes = [(name, normalize_skills(raw)) for name, raw in RESUMES]

all_skills = set()
for _, skills in norm_resumes:
    all_skills.update(skills)
vocab = sorted(all_skills)
vocab_index = {s: i for i, s in enumerate(vocab)}
V = len(vocab)


# ─── STEP 4: TF-IDF Vectors ──────────────────────────────────────────────────
N_docs = 10

df = {s: 0 for s in vocab}
for _, skills in norm_resumes:
    for s in skills:
        df[s] += 1

idf = {s: math.log(N_docs / df[s]) for s in vocab}

tfidf_vectors = []
for name, skills in norm_resumes:
    N = len(skills)
    vec = [0.0] * V
    for s in skills:
        tf = 1.0 / N
        vec[vocab_index[s]] = tf * idf[s]
    tfidf_vectors.append((name, vec))


# ─── STEP 5: JD Binary Vectors ───────────────────────────────────────────────
def build_jd_vector(jd_raw):
    skills = normalize_skills(jd_raw)
    vec = [0.0] * V
    for s in skills:
        if s in vocab_index:
            vec[vocab_index[s]] = 1.0
    return vec

jd_vectors = [(jd_id, jd_name, build_jd_vector(jd_raw)) for jd_id, jd_name, jd_raw in JDS]


# ─── STEP 6: Cosine Similarity & Ranking ─────────────────────────────────────
def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


for jd_id, jd_name, jd_vec in jd_vectors:
    scores = sorted(
        [(name, cosine(res_vec, jd_vec)) for name, res_vec in tfidf_vectors],
        key=lambda x: (-x[1], x[0])
    )
    top3 = scores[:3]
    print(f"{jd_id} — {jd_name}")
    print(", ".join(f"{n}({s:.2f})" for n, s in top3))
    print()