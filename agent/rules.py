"""Local extraction rules and illustrative role profiles."""
import re

PROFILES = {
    "Backend engineer": "Python, SQL, REST APIs, Git | Docker, Redis, AWS",
    "Frontend engineer": "HTML, CSS, JavaScript, React | TypeScript, Git",
    "Data analyst": "SQL, Excel, Data visualization | Python, Tableau, Power BI",
    "Data scientist": "Python, Statistics, Machine learning, SQL | Pandas, scikit-learn",
    "Data engineer": "SQL, Python, ETL, Spark | Airflow, Kafka",
    "Cloud engineer": "Linux, Docker, Kubernetes, AWS | Terraform, CI/CD",
    "Android developer": "Android, Kotlin, Git | Java, Firebase",
    "Product designer": "Figma, Prototyping, User research | UX, UI",
    "Project manager": "Project management, Communication, Planning | Agile, Jira",
    "Digital marketer": "SEO, Google Analytics, Content marketing | Google Ads, Social media",
    "Accountant": "Accounting, Excel, Financial reporting | QuickBooks, Payroll",
}
SKILLS = list(dict.fromkeys(
    skill for spec in PROFILES.values() for skill in spec.replace(" | ", ", ").split(", ")
)) + """C++, C#, .NET, Rust, PHP, Ruby, Swift, Node.js, Vue, Angular, Next.js, Django, Flask, FastAPI, Spring Boot, MySQL, PostgreSQL, MongoDB, Azure, GCP, TensorFlow, PyTorch, NLP, AI, NumPy, GraphQL, Salesforce, Scrum, Sales, Customer service, Marketing, Leadership, Testing, Selenium, Bash, GitHub, Jenkins, SQL Server, Snowflake, dbt, PowerPoint""".split(", ")


def profiles():
    for title, spec in PROFILES.items():
        required, preferred = spec.split(" | ")
        yield dict(title=title, required=required.split(", "), preferred=preferred.split(", "), min_years=0)


def job_skills(text, detect):
    required, preferred = [], []
    target = required
    for line in re.split(r"\n|[.;]\s+", text):
        for part in re.split(r"(?i)\b(nice[- ]to[- ]have|preferred|optional|bonus|required|must[- ]have|requirements)\b", line):
            if part.lower() in ("required", "must-have", "must have", "requirements"):
                target = required
            elif re.fullmatch("nice[- ]to[- ]have|preferred|optional|bonus", part, re.I):
                target = preferred
            else:
                target.extend(detect(part))
    return required, preferred


YEAR = r"(?:19[89]|20)\d{2}"
DATE = rf"(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+|\d{{1,2}}/)?{YEAR}(?:[/-]\d{{1,2}}\b)?"
SPAN = re.compile(rf"\b({DATE})\s*(?:[-–—]|to)\s*({DATE}|present|current|now|ongoing)\b", re.I)


def resume_fields(text):
    jobs = []
    previous = ""
    education = False
    for line in map(str.strip, text.splitlines()):
        if not line:
            continue
        if re.fullmatch(r"(?:education|projects|certifications|skills|training):?", line, re.I):
            education = True
        if re.fullmatch(r"(?:(?:professional|work) )?(?:experience|employment|work history):?", line, re.I):
            education = False
            previous = ""
            continue
        match = SPAN.search(line)
        if match and not education:
            label = (line[:match.start()] + line[match.end():]).strip(" ,|()-–—") or previous
            if label and not re.search(r"university|college|bachelor|master's|school", label, re.I):
                jobs.append(dict(title=label, start=match[1], end=match[2]))
        previous = line
    fields = {"experience": jobs, "links": re.findall(r"(?:https?://|github\.com/|linkedin\.com/)\S+", text)}
    for key in ("languages", "certifications"):
        match = re.search(rf"^{key}:[ \t]*(.+)$", text, re.I | re.M)
        if match:
            fields[key] = re.split("[,;]", match[1])
    return fields
