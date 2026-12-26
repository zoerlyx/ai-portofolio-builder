import argparse
import inspect
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from fpdf import FPDF
from pydantic import BaseModel, Field
from rapidfuzz import fuzz

# 1. Configuration, Kamus/Skill Matix & Seed Bundle
BASE_DIR = Path(__file__).resolve().parent
SEED_PATH = BASE_DIR / "it_portfolio_seed_bundle.json"
EXPORTS_DIR = BASE_DIR / "exports"
RESULTS_DIR = BASE_DIR / "results"
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

with open(SEED_PATH, "r", encoding="utf-8") as f:
    SEED_BUNDLE = json.load(f)

ROLE_NORMALIZATION_MAP: Dict[str, str] = dict(SEED_BUNDLE.get("role_normalization_map", {}))

SKILLS_MATRIX_MAP: Dict[str, List[str]] = {
    "languages": [
        "Python", "JavaScript", "TypeScript", "Java", "Go", "Golang", "C++", "C#", "C",
        "Rust", "PHP", "Ruby", "Kotlin", "Swift", "Dart", "SQL", "R", "Scala", "Bash", "Shell", "HTML", "CSS",
    ],
    "frameworks": [
        "React", "Next.js", "Vue", "Vue.js", "Nuxt.js", "Angular", "Svelte", "Tailwind CSS",
        "Bootstrap", "Node.js", "Express", "Express.js", "FastAPI", "Django", "Flask",
        "Spring Boot", "Laravel", "ASP.NET", ".NET", "Flutter", "React Native", "Electron", "NestJS",
    ],
    "tools_and_cloud": [
        "Git", "GitHub", "GitLab", "Docker", "Kubernetes", "AWS", "GCP", "Google Cloud", "Azure",
        "Vercel", "Netlify", "PostgreSQL", "MySQL", "MongoDB", "Redis", "Firebase", "Supabase",
        "Linux", "Nginx", "Terraform", "Jenkins", "GitHub Actions", "Figma", "Adobe Illustrator",
        "Framer", "Wireshark", "Nmap", "Postman", "Jira", "Kafka",
    ],
    "data_and_ml": [
        "Power BI", "Tableau", "Looker", "Looker Studio", "Excel", "Microsoft Excel",
        "Metabase", "Apache Superset", "Pandas", "NumPy", "Scikit-learn", "SciPy",
        "Matplotlib", "Seaborn", "Plotly", "PyTorch", "TensorFlow", "Keras",
        "Hugging Face", "Transformers", "LangChain", "XGBoost", "LightGBM",
        "Spark", "PySpark", "Airflow", "dbt", "BigQuery", "Snowflake",
        "Polars", "DuckDB", "OpenCV", "NLTK", "spaCy", "Collaborative Filtering", "SMOTE",
    ],
}

# 2. Skema Acuan pydanthic (4 Pillars + Noise + Router)
class IdentitySchema(BaseModel):
    name: str = ""
    target_role: str = ""
    raw_role_term: str = ""
    value_proposition: str = ""
    github_url: str = ""
    linkedin_url: str = ""
    email: str = ""
    portfolio_url: str = ""


class ProjectSchema(BaseModel):
    name: str = ""
    problem_statement: str = ""
    architecture_and_stack: List[str] = Field(default_factory=list)
    role_and_key_features: List[str] = Field(default_factory=list)
    technical_challenges_and_solutions: List[str] = Field(default_factory=list)
    measurable_results: List[str] = Field(default_factory=list)
    repo_url: str = ""
    live_demo_url: str = ""
    source_quote: str = ""


class SkillsSchema(BaseModel):
    languages: List[str] = Field(default_factory=list)
    frameworks: List[str] = Field(default_factory=list)
    tools_and_cloud: List[str] = Field(default_factory=list)
    data_and_ml: List[str] = Field(default_factory=list)


class ExperienceItemSchema(BaseModel):
    role: str = ""
    raw_role_term: str = ""
    organization: str = ""
    duration: str = ""
    key_contribution: str = ""
    impact: str = ""
    source_quote: str = ""


class CertificationItemSchema(BaseModel):
    name: str = ""
    issuer: str = ""
    year: str = ""
    credential_url: str = ""


class ExperienceCertSchema(BaseModel):
    experiences: List[ExperienceItemSchema] = Field(default_factory=list)
    certifications: List[CertificationItemSchema] = Field(default_factory=list)


class PortfolioExtractionSchema(BaseModel):
    identity: IdentitySchema = Field(default_factory=IdentitySchema)
    projects: List[ProjectSchema] = Field(default_factory=list)
    skills: SkillsSchema = Field(default_factory=SkillsSchema)
    experience_cert: ExperienceCertSchema = Field(default_factory=ExperienceCertSchema)
    discarded_noise: List[str] = Field(default_factory=list)


class IntentRouterSchema(BaseModel):
    out_of_scope: bool = False
    is_greeting: bool = False
    has_new_data: bool = False
    requested_sections: List[str] = Field(default_factory=list)
    output_format: Optional[str] = None
    ask_recommendation: bool = False
    ask_form: bool = False
    delete_targets: List[str] = Field(default_factory=list)
    reset_all: bool = False

# 3. Helpers: Skill Categorizer, JSON Extractor, Stage 0 Pre-processor
def categorize_skill_list(raw_skills: List[str]) -> Dict[str, List[str]]:
    res = {"languages": [], "frameworks": [], "tools_and_cloud": [], "data_and_ml": []}
    lookup = {item.lower(): (cat, item) for cat, items in SKILLS_MATRIX_MAP.items() for item in items}
    seen = set()
    for s in raw_skills:
        s_clean = str(s).strip()
        if not s_clean or s_clean.lower() in seen:
            continue
        seen.add(s_clean.lower())
        if s_clean.lower() in lookup:
            cat, canonical = lookup[s_clean.lower()]
            res[cat].append(canonical)
        else:
            res["tools_and_cloud"].append(s_clean)
    return res


def extract_json_robust(text: str) -> Dict[str, Any]:
    if not text:
        return {}
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    obj_match = re.search(r"\{[\s\S]*\}", cleaned)
    if not obj_match:
        return {}
    candidate = obj_match.group(0)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        candidate_fixed = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            return json.loads(candidate_fixed)
        except Exception:
            return {}


def clean_text(text: str) -> str:
    """Stage 0: Preserve C++, C#, .NET, Next.js, UI/UX, and URLs."""
    if not text:
        return ""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


class HistoryBuffer:
    def __init__(self, max_turns: int = 3):
        self.max_turns = max_turns
        self.turns: List[Dict[str, str]] = []

    def add(self, user_msg: str, assistant_msg: str):
        self.turns.append({"user": user_msg, "assistant": assistant_msg})
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns:]

    def format_recent(self) -> str:
        if not self.turns:
            return "(Belum ada riwayat percakapan)"
        lines = []
        for i, t in enumerate(self.turns, 1):
            lines.append(f"Turn {i} User: {t['user']}")
            lines.append(f"Turn {i} Agent: {t['assistant']}")
        return "\n".join(lines)

    def clear(self):
        self.turns = []

# 4. CPU Rule-Based / Fallback
def _match_skill_in_text(skill: str, src_lower: str) -> bool:
    sl = skill.lower()
    if len(sl) <= 3 or any(ch in sl for ch in ["+", "#", "."]):
        pattern = r"(?<![a-z0-9+#.])" + re.escape(sl) + r"(?![a-z0-9+#])"
        return bool(re.search(pattern, src_lower))
    return bool(re.search(r"(?<![a-z0-9])" + re.escape(sl) + r"(?![a-z0-9])", src_lower))


def run_intent_router_cpu(user_text: str, recent_history_str: str) -> IntentRouterSchema:
    tl = user_text.lower()

    if any(k in tl for k in ["reset profil", "hapus semua", "reset semua", "mulai dari awal"]):
        return IntentRouterSchema(reset_all=True)

    del_match = re.search(
        r"(?:hapus|delete|buang|remove)\s+(?:proyek|project|skill|pengalaman|sertifikat|item)?\s*([A-Za-z0-9_.\-+ ]+?)(?:\s+dari\s+|\s*$|[.,!?])",
        user_text,
        re.IGNORECASE,
    )
    if del_match and any(k in tl for k in ["hapus ", "delete ", "buang ", "remove "]):
        target = del_match.group(1).strip()
        if target:
            return IntentRouterSchema(delete_targets=[target])

    output_format = None
    if any(k in tl for k in ["readme", "markdown", ".md"]):
        output_format = "readme"
    elif "pdf" in tl:
        output_format = "pdf"

    ask_triggers = ["buatkan", "tampilkan", "susun", "lihat", "tunjukkan", "bagian ", "section "]
    requested_sections = []
    if any(t in tl for t in ask_triggers) or len(tl.split()) <= 10:
        if any(k in tl for k in ["identitas", "identity", "profil diri", "hero"]):
            requested_sections.append("identity")
        if any(k in tl for k in ["proyek", "project", "case study", "studi kasus"]) and any(t in tl for t in ask_triggers):
            requested_sections.append("projects")
        if any(k in tl for k in ["skill", "tech stack", "keahlian", "teknologi"]) and any(t in tl for t in ask_triggers):
            requested_sections.append("skills")
        if any(k in tl for k in ["pengalaman", "experience", "sertifikat", "sertifikasi"]) and any(t in tl for t in ask_triggers):
            requested_sections.append("experience_cert")

    ask_form = any(k in tl for k in ["form", "template kosong", "format isian", "isi apa saja"])
    ask_recommendation = any(k in tl for k in ["rekomendasi", "saran struktur", "tips portofolio", "bagusnya gimana"])

    has_skills = any(_match_skill_in_text(s, tl) for lst in SKILLS_MATRIX_MAP.values() for s in lst)
    has_role = any(r in tl for r in ROLE_NORMALIZATION_MAP) or any(
        r in tl
        for r in [
            "software engineer", "backend engineer", "frontend developer",
            "data analyst", "data scientist", "mobile developer", "full-stack", "ui/ux",
        ]
    )
    has_contact = bool(re.search(r"github\.com|linkedin\.com|@[A-Za-z0-9.-]+|https?://", tl))
    has_proj_or_exp = any(
        k in tl
        for k in [
            "proyek", "project", "bikin ", "membuat ", "membangun ", "mengembangkan ",
            "merancang ", "mengerjakan ", "magang ", "kerja ", "sertifikat", "sertifikasi",
            "nama saya", "kenalin", "fokus saya", "portofolio saya",
        ]
    )
    # Pure "tolong buatkan bagian projects" without concrete data should NOT be treated as has_new_data
    is_pure_request = any(t in tl for t in ["buatkan bagian", "tampilkan bagian", "lihat bagian"]) and not (has_skills or has_contact or has_role)
    has_new_data = (has_skills or has_role or has_contact or has_proj_or_exp) and not is_pure_request

    is_greeting = any(k in tl for k in ["halo", "hai", "hi ", "hello", "selamat pagi", "selamat siang", "selamat sore", "selamat malam", "permisi"])

    portfolio_keywords = ["portofolio", "portfolio", "cv", "resume", "readme", "pdf", "proyek", "project", "skill", "pengalaman", "sertifikat", "github", "linkedin", "karir"]
    oos_keywords = ["resep", "nasi goreng", "masak", "cuaca", "hujan", "es teh", "politik", "bola", "film", "lagu", "matematika"]
    out_of_scope = (not has_new_data and not is_greeting and not output_format and not requested_sections and not ask_form and not ask_recommendation) and (
        any(k in tl for k in oos_keywords) or not any(k in tl for k in portfolio_keywords)
    )

    return IntentRouterSchema(
        out_of_scope=out_of_scope,
        is_greeting=is_greeting,
        has_new_data=has_new_data,
        requested_sections=requested_sections,
        output_format=output_format,
        ask_recommendation=ask_recommendation,
        ask_form=ask_form,
    )


def _smart_title_case(text: str) -> str:
    acronyms = {"UMKM", "API", "AI", "ML", "BI", "UI", "UX", "SQL", "ETL", "IoT", "IT", "NLP", "RAG"}
    words = text.strip().split()
    out = []
    for w in words:
        if w.upper() in acronyms:
            out.append(w.upper())
        elif any(c.isupper() for c in w[1:]):  # preserve camelCase/Next.js/FastAPI
            out.append(w)
        else:
            out.append(w.capitalize())
    return " ".join(out)


def run_portfolio_extractor_cpu(user_text: str) -> PortfolioExtractionSchema:
    tl = user_text.lower()
    data = PortfolioExtractionSchema()

    # 1. Identity extract
    name_m = re.search(r"(?:nama saya|kenalin aku|saya)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})", user_text)
    if name_m:
        cand = name_m.group(1).strip()
        if cand.lower() not in {"seorang", "fokus", "lagi", "bikin", "pernah", "membangun", "membuat", "mengembangkan"}:
            data.identity.name = cand

    email_m = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", user_text)
    if email_m:
        data.identity.email = email_m.group(0)

    gh_m = re.search(r"(?:https?://)?github\.com/[A-Za-z0-9_.-]+(?=\s|$|[.,])", user_text)
    if gh_m:
        data.identity.github_url = gh_m.group(0).rstrip(".,")

    li_m = re.search(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9_.-]+", user_text)
    if li_m:
        data.identity.linkedin_url = li_m.group(0).rstrip(".,")

    vp_m = re.search(r"(?:yang\s+fokus|fokus\s+(?:saya\s+)?)(?:di|pada|untuk)\s+([^.,\n]+?)(?=\s+(?:pakai|menggunakan|dengan)|[.,\n]|$)", user_text, re.IGNORECASE)
    if vp_m:
        data.identity.value_proposition = f"Berfokus pada {vp_m.group(1).strip()}."

    for raw_term, norm_role in ROLE_NORMALIZATION_MAP.items():
        if raw_term in tl:
            data.identity.raw_role_term = raw_term
            data.identity.target_role = norm_role
            break
    if not data.identity.target_role:
        for eng_role in ["Software Engineer", "Backend Engineer", "Frontend Developer", "Data Analyst", "Data Scientist", "Mobile Developer", "UI/UX Designer", "AI/ML Engineer", "Full-Stack Web Developer"]:
            if eng_role.lower() in tl:
                data.identity.raw_role_term = eng_role
                data.identity.target_role = eng_role
                break

    # 2. Skills extract
    found_skills = []
    for cat_items in SKILLS_MATRIX_MAP.values():
        for skill in cat_items:
            if _match_skill_in_text(skill, tl):
                found_skills.append(skill)
    data.skills = SkillsSchema(**categorize_skill_list(found_skills))

    # 3. Robust Projects extraction (handles formal & natural Indonesian/English phrasings)
    proj_patterns = [
        r"(?:proyek(?:\s+utama)?(?:\s+saya)?|project(?:\s+utama)?|studi kasus|case study)\s*:?\s*([A-Za-z0-9][A-Za-z0-9 _\-/]{2,60}?)(?=\s+(?:untuk|karena|guna|agar|berbasis|pakai|menggunakan|dengan|yang|di|demo|repo|sehingga|,|\.|$))",
        r"(?:membuat|bikin|membangun|mengembangkan|merancang|mengerjakan)\s+(?:proyek\s+|project\s+)?((?:aplikasi|sistem|website|web|platform|dashboard|chatbot|model|api|portal|alat)\s+[A-Za-z0-9 _\-/]{2,50}?)(?=\s+(?:untuk|karena|guna|agar|berbasis|pakai|menggunakan|dengan|yang|di|demo|repo|sehingga|,|\.|$))",
    ]
    matched_projs = []
    for pat in proj_patterns:
        for m in re.finditer(pat, user_text, re.IGNORECASE):
            raw_pname = m.group(1).strip()
            if raw_pname and len(raw_pname) >= 3:
                matched_projs.append((raw_pname, m.group(0)))
        if matched_projs:
            break

    repo_m = re.search(r"(?:https?://)?github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", user_text)
    demo_m = re.search(r"(?:demo|live)\s*:?\s*(https?://\S+)", user_text, re.IGNORECASE)
    prob_m = re.search(r"(?:karena|untuk|guna)\s+([^.,\n]+?)(?=\s+(?:pakai|menggunakan|dengan|sehingga|,|\.|$))", user_text, re.IGNORECASE)
    metric_m = re.findall(r"(?:waktu\s+[a-z]+\s+)?(?:turun|naik|meningkat|berkurang|percepat|hemat|mencapai)\s+(?:hingga\s+|ke\s+)?\d+(?:\.\d+)?%?", user_text, re.IGNORECASE)

    for raw_pname, quote in matched_projs[:2]:
        p_name = _smart_title_case(raw_pname)
        data.projects.append(
            ProjectSchema(
                name=p_name,
                problem_statement=prob_m.group(1).strip().capitalize() + "." if prob_m else "",
                architecture_and_stack=found_skills[:6],
                measurable_results=[m.strip() for m in metric_m],
                repo_url=repo_m.group(0).rstrip(".,") if repo_m else "",
                live_demo_url=demo_m.group(1).rstrip(".,") if demo_m else "",
                source_quote=quote.strip(),
            )
        )

    # 4. Experience & Certif extract
    exp_m = re.search(
        r"(?:pengalaman\s+)?(?:magang|kerja(?:\s+part-time)?|pengalaman(?:\s+kerja)?)\s+(?:di\s+)?(PT\s+[A-Za-z0-9 ]+|CV\s+[A-Za-z0-9 ]+|Studio\s+[A-Za-z0-9 ]+|Kampus)\s*(?:\((\d{4}(?:-\d{4})?)\))?",
        user_text,
        re.IGNORECASE,
    )
    if exp_m:
        org = exp_m.group(1).strip()
        dur = (exp_m.group(2) or "").strip()
        role_val = data.identity.target_role or "Software Engineer"
        if "magang" in tl and "intern" not in role_val.lower():
            role_val = f"{role_val} Intern"
        contrib_m = re.search(r"(?:mengerjakan|membuat|membimbing|mengelola|mengembangkan)\s+([^.,\n]+)", user_text, re.IGNORECASE)
        data.experience_cert.experiences.append(
            ExperienceItemSchema(
                role=role_val,
                raw_role_term=data.identity.raw_role_term or role_val,
                organization=org,
                duration=dur,
                key_contribution=contrib_m.group(0).strip().capitalize() if contrib_m else "",
                source_quote=exp_m.group(0).strip(),
            )
        )

    cert_m = re.search(r"(?:sertifikasi|sertifikat)\s*:?\s*([A-Za-z0-9 .\-]+?)(?:\s*\((\d{4})\)|\s*$|[.,])", user_text, re.IGNORECASE)
    if cert_m:
        c_name = cert_m.group(1).strip()
        if c_name.islower():
            c_name = _smart_title_case(c_name)
        c_yr = (cert_m.group(2) or "").strip()
        data.experience_cert.certifications.append(
            CertificationItemSchema(name=c_name, year=c_yr)
        )

    return data


# 5.verification Gate 
def verify_grounding(extracted: PortfolioExtractionSchema, source_text: str) -> PortfolioExtractionSchema:
    src_lower = source_text.lower()
    data = extracted.model_copy(deep=True)

    for attr in ["github_url", "linkedin_url", "email", "portfolio_url"]:
        val = getattr(data.identity, attr, "")
        if val and val.lower() not in src_lower:
            setattr(data.identity, attr, "")

    if data.identity.raw_role_term:
        rr = data.identity.raw_role_term.lower()
        if rr not in src_lower and fuzz.partial_ratio(rr, src_lower) < 75:
            data.identity.raw_role_term = ""
            data.identity.target_role = ""
        elif rr in ROLE_NORMALIZATION_MAP:
            data.identity.target_role = ROLE_NORMALIZATION_MAP[rr]
    elif data.identity.target_role:
        if data.identity.target_role.lower() in src_lower:
            data.identity.raw_role_term = data.identity.target_role
        else:
            data.identity.target_role = ""

    for cat in ["languages", "frameworks", "tools_and_cloud", "data_and_ml"]:
        orig_list = getattr(data.skills, cat, [])
        verified_list = []
        for s in orig_list:
            if not s:
                continue
            if len(s) <= 3 or any(ch in s for ch in ["+", "#", "."]):
                if _match_skill_in_text(s, src_lower):
                    verified_list.append(s)
            elif s.lower() in src_lower or fuzz.partial_ratio(s.lower(), src_lower) >= 85:
                verified_list.append(s)
        setattr(data.skills, cat, verified_list)

    verified_projects = []
    src_nums = set(re.findall(r"\d+(?:\.\d+)?", source_text))
    for pr in data.projects:
        if not pr.name:
            continue
        if pr.name.lower() in src_lower or fuzz.partial_ratio(pr.name.lower(), src_lower) >= 75:
            if pr.repo_url and pr.repo_url.lower() not in src_lower:
                pr.repo_url = ""
            if pr.live_demo_url and pr.live_demo_url.lower() not in src_lower:
                pr.live_demo_url = ""
            verified_metrics = []
            for m in pr.measurable_results:
                m_nums = set(re.findall(r"\d+(?:\.\d+)?", m))
                if not m_nums or m_nums.issubset(src_nums):
                    verified_metrics.append(m)
            pr.measurable_results = verified_metrics
            verified_projects.append(pr)
    data.projects = verified_projects

    verified_exps = []
    for exp in data.experience_cert.experiences:
        if (exp.organization and fuzz.partial_ratio(exp.organization.lower(), src_lower) >= 75) or (exp.role and fuzz.partial_ratio(exp.role.lower(), src_lower) >= 75):
            if exp.raw_role_term and exp.raw_role_term.lower() in ROLE_NORMALIZATION_MAP:
                norm = ROLE_NORMALIZATION_MAP[exp.raw_role_term.lower()]
                if "intern" in exp.role.lower() or "magang" in src_lower:
                    exp.role = f"{norm} Intern" if "intern" not in norm.lower() else norm
                else:
                    exp.role = norm
            if not exp.raw_role_term and exp.role:
                exp.raw_role_term = exp.role
            verified_exps.append(exp)
    data.experience_cert.experiences = verified_exps

    verified_certs = [c for c in data.experience_cert.certifications if c.name and fuzz.partial_ratio(c.name.lower(), src_lower) >= 75]
    data.experience_cert.certifications = verified_certs
    return data

# 6. State Manager (evaluasi)
class PortfolioStateManager:
    def __init__(self):
        self.reset()

    def reset(self):
        self.state = PortfolioExtractionSchema()

    def _dedup_merge(self, existing: List[str], incoming: List[str]) -> List[str]:
        seen = {x.lower(): x for x in existing}
        out = list(existing)
        for item in incoming:
            if item and item.lower() not in seen:
                seen[item.lower()] = item
                out.append(item)
        return out

    def merge(self, extracted: PortfolioExtractionSchema):
        for field in ["name", "target_role", "raw_role_term", "value_proposition", "github_url", "linkedin_url", "email", "portfolio_url"]:
            val = getattr(extracted.identity, field, "")
            if val and str(val).strip():
                setattr(self.state.identity, field, str(val).strip())

        existing_proj_names = {p.name.lower(): i for i, p in enumerate(self.state.projects)}
        for pr in extracted.projects:
            if not pr.name:
                continue
            key = pr.name.lower()
            if key in existing_proj_names:
                cur = self.state.projects[existing_proj_names[key]]
                for sf in ["problem_statement", "repo_url", "live_demo_url", "source_quote"]:
                    v = getattr(pr, sf)
                    if v:
                        setattr(cur, sf, v)
                for lf in ["architecture_and_stack", "role_and_key_features", "technical_challenges_and_solutions", "measurable_results"]:
                    setattr(cur, lf, self._dedup_merge(getattr(cur, lf), getattr(pr, lf)))
            else:
                self.state.projects.append(pr)
                existing_proj_names[key] = len(self.state.projects) - 1

        all_new_skills = (
            extracted.skills.languages
            + extracted.skills.frameworks
            + extracted.skills.tools_and_cloud
            + extracted.skills.data_and_ml
        )
        grouped = categorize_skill_list(all_new_skills)
        for cat in ["languages", "frameworks", "tools_and_cloud", "data_and_ml"]:
            merged = self._dedup_merge(getattr(self.state.skills, cat), grouped[cat])
            setattr(self.state.skills, cat, merged)

        existing_exp_keys = {(e.role.lower(), e.organization.lower()) for e in self.state.experience_cert.experiences}
        for exp in extracted.experience_cert.experiences:
            k = (exp.role.lower(), exp.organization.lower())
            if k not in existing_exp_keys:
                self.state.experience_cert.experiences.append(exp)
                existing_exp_keys.add(k)

        existing_cert_names = {c.name.lower() for c in self.state.experience_cert.certifications}
        for cert in extracted.experience_cert.certifications:
            if cert.name.lower() not in existing_cert_names:
                self.state.experience_cert.certifications.append(cert)
                existing_cert_names.add(cert.name.lower())

        self.state.discarded_noise = self._dedup_merge(self.state.discarded_noise, extracted.discarded_noise)

    def delete_items(self, targets: List[str]) -> Dict[str, List[str]]:
        deleted_items, not_found_items = [], []
        for t in targets:
            tl = t.strip().lower()
            if not tl:
                continue
            found = False
            new_projs = [p for p in self.state.projects if tl not in p.name.lower()]
            if len(new_projs) < len(self.state.projects):
                self.state.projects = new_projs
                found = True
            for cat in ["languages", "frameworks", "tools_and_cloud", "data_and_ml"]:
                cur = getattr(self.state.skills, cat)
                upd = [s for s in cur if s.lower() != tl]
                if len(upd) < len(cur):
                    setattr(self.state.skills, cat, upd)
                    found = True
            new_exps = [e for e in self.state.experience_cert.experiences if tl not in e.role.lower() and tl not in e.organization.lower()]
            if len(new_exps) < len(self.state.experience_cert.experiences):
                self.state.experience_cert.experiences = new_exps
                found = True
            new_certs = [c for c in self.state.experience_cert.certifications if tl not in c.name.lower()]
            if len(new_certs) < len(self.state.experience_cert.certifications):
                self.state.experience_cert.certifications = new_certs
                found = True
            (deleted_items if found else not_found_items).append(t)
        return {"deleted_items": deleted_items, "not_found_items": not_found_items}

    def get_pillar_status(self) -> Dict[str, bool]:
        id_empty = not any([self.state.identity.name, self.state.identity.target_role, self.state.identity.value_proposition])
        proj_empty = len(self.state.projects) == 0
        skills_empty = not any([self.state.skills.languages, self.state.skills.frameworks, self.state.skills.tools_and_cloud, self.state.skills.data_and_ml])
        exp_empty = (len(self.state.experience_cert.experiences) == 0) and (len(self.state.experience_cert.certifications) == 0)
        return {"identity": id_empty, "projects": proj_empty, "skills": skills_empty, "experience_cert": exp_empty}


# 7. Professional Narrative Composer
def compose_narrative_sections(state: PortfolioExtractionSchema) -> Dict[str, Any]:
    """Compose fluent, professional Indonesian/IT sentences strictly from grounded state."""
    ident = state.identity
    all_skills = (
        state.skills.languages
        + state.skills.frameworks
        + state.skills.tools_and_cloud
        + state.skills.data_and_ml
    )

    # 1. About Me
    name = ident.name or "Praktisi IT"
    role = ident.target_role or "IT Professional"
    intro_parts = [f"Saya {name}, seorang {role}"]
    if all_skills:
        top_skills = ", ".join(all_skills[:5])
        intro_parts[0] += f" dengan keahlian teknis di bidang {top_skills}."
    else:
        intro_parts[0] += "."

    if ident.value_proposition:
        vp = ident.value_proposition.strip().rstrip(".")
        intro_parts.append(f"{vp}.")

    if state.projects or state.experience_cert.experiences:
        highlights = []
        if state.projects:
            highlights.append(f"{len(state.projects)} studi kasus proyek")
        if state.experience_cert.experiences:
            highlights.append(f"{len(state.experience_cert.experiences)} pengalaman profesional")
        intro_parts.append(f"Portofolio ini merangkum {' serta '.join(highlights)} yang telah dikerjakan secara nyata dan terukur.")

    identity_paragraph = " ".join(intro_parts)

    # 2. Narasi Project
    project_narratives = []
    for pr in state.projects:
        sentences = []
        stack_str = ", ".join(pr.architecture_and_stack) if pr.architecture_and_stack else ""
        if pr.problem_statement and stack_str:
            prob = pr.problem_statement.strip().rstrip(".")
            sentences.append(
                f"Proyek {pr.name} dikembangkan untuk menjawab tantangan {prob[0].lower() + prob[1:] if len(prob) > 1 else prob} "
                f"dengan memanfaatkan teknologi {stack_str}."
            )
        elif stack_str:
            sentences.append(f"Proyek {pr.name} dibangun menggunakan {stack_str}.")
        elif pr.problem_statement:
            prob = pr.problem_statement.strip().rstrip(".")
            sentences.append(f"Proyek {pr.name} berfokus pada penyelesaian masalah {prob[0].lower() + prob[1:] if len(prob) > 1 else prob}.")
        else:
            sentences.append(f"Proyek {pr.name} merupakan salah satu implementasi solusi teknis yang telah dikembangkan.")

        if pr.role_and_key_features:
            sentences.append(f"Kontribusi dan fitur utama yang dikerjakan mencakup {', '.join(pr.role_and_key_features)}.")
        if pr.technical_challenges_and_solutions:
            sentences.append(f"Tantangan teknis yang berhasil diatasi meliputi {', '.join(pr.technical_challenges_and_solutions)}.")
        if pr.measurable_results:
            res_clean = ", ".join(r.strip().rstrip(".") for r in pr.measurable_results)
            sentences.append(f"Dari sisi dampak terukur, proyek ini berhasil mencatatkan hasil: {res_clean}.")
        if pr.repo_url or pr.live_demo_url:
            links = []
            if pr.repo_url:
                links.append(f"repositori ({pr.repo_url})")
            if pr.live_demo_url:
                links.append(f"demo langsung ({pr.live_demo_url})")
            sentences.append(f"Dokumentasi dan implementasi dapat diakses melalui {' serta '.join(links)}.")

        project_narratives.append({"name": pr.name, "narrative": " ".join(sentences)})

    # 3. Experience & Certification Narratives
    experience_narratives = []
    for exp in state.experience_cert.experiences:
        s = f"Berperan sebagai {exp.role}"
        if exp.organization:
            s += f" di {exp.organization}"
        if exp.duration:
            s += f" pada periode {exp.duration}"
        s += "."
        if exp.key_contribution:
            kc = exp.key_contribution.strip().rstrip(".")
            s += f" Kontribusi utama meliputi {kc[0].lower() + kc[1:] if len(kc) > 1 else kc}."
        if exp.impact:
            imp = exp.impact.strip().rstrip(".")
            s += f" Dampak yang dicapai: {imp}."
        experience_narratives.append(s)

    certification_narratives = []
    for cert in state.experience_cert.certifications:
        s = f"Memiliki sertifikasi {cert.name}"
        if cert.issuer:
            s += f" yang diterbitkan oleh {cert.issuer}"
        if cert.year:
            s += f" pada tahun {cert.year}"
        s += "."
        if cert.credential_url:
            s += f" Kredensial tersedia di {cert.credential_url}."
        certification_narratives.append(s)

    return {
        "identity_paragraph": identity_paragraph,
        "project_narratives": project_narratives,
        "experience_narratives": experience_narratives,
        "certification_narratives": certification_narratives,
    }


# 8. Stage 5 — Natural Writer (CPU Fallback)
def run_conversational_writer_cpu(
    user_text: str,
    intent: IntentRouterSchema,
    state_mgr: PortfolioStateManager,
    delete_res: Dict[str, List[str]],
) -> str:
    empty_status = state_mgr.get_pillar_status()
    narratives = compose_narrative_sections(state_mgr.state)

    if intent.out_of_scope:
        return (
            "Maaf ya, saya hanya bisa membantu menyusun, merapikan, dan mengekspor portofolio IT Anda "
            "(Identitas, Proyek, Skills Matrix, serta Pengalaman/Sertifikasi). Ada data portofolio yang ingin Anda tambahkan?"
        )
    if intent.reset_all:
        return "Siap, seluruh data profil portofolio Anda sudah saya reset ke kondisi kosong. Silakan kirim data baru kapan saja!"

    parts = []
    if intent.delete_targets:
        if delete_res["deleted_items"]:
            parts.append(f"Item berikut sudah saya hapus dari profil: **{', '.join(delete_res['deleted_items'])}**.")
        if delete_res["not_found_items"]:
            parts.append(
                f"Saya cek profil saat ini, tapi item **{', '.join(delete_res['not_found_items'])}** belum ditemukan sehingga tidak ada yang dihapus."
            )

    req_secs = intent.requested_sections or []
    missing_secs = [s for s in req_secs if empty_status.get(s, False)]
    if missing_secs:
        hints = {
            "identity": "nama lengkap, target peran IT, value proposition, dan tautan GitHub/LinkedIn/email",
            "projects": "nama proyek, masalah yang diselesaikan, tech stack, peran Anda, serta hasil/metrik terukur",
            "skills": "bahasa pemrograman, framework, tools/cloud, atau library data/ML yang Anda kuasai",
            "experience_cert": "pengalaman kerja/magang (peran, instansi, tahun, kontribusi) atau sertifikasi",
        }
        detail = "; ".join([f"**{s}** (kirimkan: {hints[s]})" for s in missing_secs])
        parts.append(f"Bagian yang Anda minta masih kosong karena datanya belum Anda kirimkan: {detail}.")

    if intent.ask_form:
        parts.append(
            "Silakan isi ringkas 4 pilar berikut:\n"
            "1. **Identity:** Nama, target peran IT, email, GitHub/LinkedIn.\n"
            "2. **Projects:** Nama proyek, masalah, tech stack, dan hasil terukur.\n"
            "3. **Skills:** Bahasa, framework, tools/cloud, data/ML.\n"
            "4. **Experience & Cert:** Magang/kerja & sertifikasi."
        )
    elif intent.ask_recommendation:
        parts.append(
            "Untuk portofolio IT yang kuat, tonjolkan 2-3 studi kasus proyek dengan metrik dampak nyata, "
            "kelompokkan Skills Matrix berdasarkan kategori, dan cantumkan tautan GitHub/demo yang aktif."
        )

    if intent.has_new_data:
        preview_lines = ["Data Anda sudah saya simpan dan rangkai secara profesional (100% grounded):"]
        if not empty_status["identity"]:
            preview_lines.append(f"\n**Tentang Saya:**\n{narratives['identity_paragraph']}")
        if narratives["project_narratives"]:
            preview_lines.append("\n**Studi Kasus Proyek:**")
            for pn in narratives["project_narratives"]:
                preview_lines.append(f"- **{pn['name']}:** {pn['narrative']}")
        if narratives["experience_narratives"] or narratives["certification_narratives"]:
            preview_lines.append("\n**Pengalaman & Sertifikasi:**")
            for en in narratives["experience_narratives"]:
                preview_lines.append(f"- {en}")
            for cn in narratives["certification_narratives"]:
                preview_lines.append(f"- {cn}")
        parts.append("\n".join(preview_lines))

    if intent.output_format == "readme":
        parts.append("File **PORTFOLIO_README.md** telah diekspor dan siap diunduh.")
    elif intent.output_format == "pdf":
        parts.append("File **PORTFOLIO.pdf** telah diekspor dan siap diunduh.")

    if intent.is_greeting and not parts:
        return (
            "Halo! Senang bisa membantu. Anda bisa langsung ceritakan profil, proyek, skill, atau pengalaman kerja Anda "
            "(boleh campur bahasa Indonesia & istilah IT), nanti saya susun menjadi narasi portofolio IT yang profesional dan siap ekspor ke README.md atau PDF."
        )

    return "\n\n".join(parts) if parts else "Baik, silakan lanjutkan detail portofolio IT Anda."


# Stage 6 — Dual Export(PORTFOLIO_README.md & PORTFOLIO.pdf via fpdf2)
def sanitize_for_pdf(text: str) -> str:
    if not text:
        return ""
    replacements = {
        "—": "-", "–": "-", "•": "*", "→": "->", "←": "<-",
        "“": '"', "”": '"', "‘": "'", "’": "'", "…": "...",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", "ignore").decode("latin-1")


def export_readme_md(state: PortfolioExtractionSchema, filepath: str) -> str:
    narratives = compose_narrative_sections(state)
    lines = []
    ident = state.identity
    name = ident.name or "IT Professional Portfolio"
    role = ident.target_role or "Software / IT Practitioner"
    lines.append(f"# {name} — {role}")

    lines.append("\n## About Me")
    lines.append(narratives["identity_paragraph"])

    contacts = []
    if ident.email: contacts.append(f"Email: `{ident.email}`")
    if ident.github_url: contacts.append(f"GitHub: {ident.github_url}")
    if ident.linkedin_url: contacts.append(f"LinkedIn: {ident.linkedin_url}")
    if ident.portfolio_url: contacts.append(f"Portfolio: {ident.portfolio_url}")
    if contacts:
        lines.append("\n" + " | ".join(contacts))

    lines.append("\n## Tech Stack & Skills Matrix")
    lines.append("| Category | Technologies |")
    lines.append("| :--- | :--- |")
    lines.append(f"| Languages | {', '.join(state.skills.languages) or '-'} |")
    lines.append(f"| Frameworks | {', '.join(state.skills.frameworks) or '-'} |")
    lines.append(f"| Tools & Cloud | {', '.join(state.skills.tools_and_cloud) or '-'} |")
    lines.append(f"| Data & ML | {', '.join(state.skills.data_and_ml) or '-'} |")

    lines.append("\n## Featured Case Studies")
    if not narratives["project_narratives"]:
        lines.append("_Belum ada studi kasus proyek yang ditambahkan._")
    else:
        for i, pn in enumerate(narratives["project_narratives"], 1):
            lines.append(f"\n### {i}. {pn['name']}")
            lines.append(pn["narrative"])

    lines.append("\n## Experience & Certifications")
    if not narratives["experience_narratives"] and not narratives["certification_narratives"]:
        lines.append("_Belum ada pengalaman atau sertifikasi yang ditambahkan._")
    else:
        if narratives["experience_narratives"]:
            lines.append("### Experience")
            for en in narratives["experience_narratives"]:
                lines.append(f"- {en}")
        if narratives["certification_narratives"]:
            lines.append("### Certifications")
            for cn in narratives["certification_narratives"]:
                lines.append(f"- {cn}")

    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return filepath


def export_portfolio_pdf(state: PortfolioExtractionSchema, filepath: str) -> str:
    narratives = compose_narrative_sections(state)
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    ident = state.identity
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, sanitize_for_pdf(f"{ident.name or 'IT Professional'} - {ident.target_role or 'Portfolio'}"), new_x="LMARGIN", new_y="NEXT")

    contacts = [x for x in [ident.email, ident.github_url, ident.linkedin_url, ident.portfolio_url] if x]
    if contacts:
        pdf.set_font("Helvetica", "", 9)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 5, sanitize_for_pdf(" | ".join(contacts)))
    pdf.ln(3)

    # About Me / Introduction Paragraph
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "About Me", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(0, 5, sanitize_for_pdf(narratives["identity_paragraph"]))
    pdf.ln(3)

    # Tech Stack & Skills Matrix
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "Tech Stack & Skills Matrix", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for label, vals in [
        ("Languages", state.skills.languages),
        ("Frameworks", state.skills.frameworks),
        ("Tools & Cloud", state.skills.tools_and_cloud),
        ("Data & ML", state.skills.data_and_ml),
    ]:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 6, sanitize_for_pdf(f"* {label}: {', '.join(vals) if vals else '-'}"))
    pdf.ln(3)

    # Featured Case Studies (Narrative)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "Featured Case Studies", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    if not narratives["project_narratives"]:
        pdf.cell(0, 6, "No projects added yet.", new_x="LMARGIN", new_y="NEXT")
    for i, pn in enumerate(narratives["project_narratives"], 1):
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 6, sanitize_for_pdf(f"{i}. {pn['name']}"))
        pdf.set_font("Helvetica", "", 10)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 5, sanitize_for_pdf(pn["narrative"]))
        pdf.ln(2)

    # Experience & Certifications (Narrative)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "Experience & Certifications", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for en in narratives["experience_narratives"]:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 5, sanitize_for_pdf(f"* {en}"))
    for cn in narratives["certification_narratives"]:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 5, sanitize_for_pdf(f"* {cn}"))

    pdf.output(filepath)
    return filepath


# 10. Orchest
class PortfolioAgent:
    def __init__(self):
        self.state_mgr = PortfolioStateManager()
        self.history = HistoryBuffer(max_turns=3)

    def reset(self):
        self.state_mgr.reset()
        self.history.clear()

    def step(self, user_input: str) -> Dict[str, Any]:
        cleaned = clean_text(user_input)
        hist_str = self.history.format_recent()
        intent = run_intent_router_cpu(cleaned, hist_str)
        delete_res = {"deleted_items": [], "not_found_items": []}

        if intent.out_of_scope:
            reply = run_conversational_writer_cpu(cleaned, intent, self.state_mgr, delete_res)
            self.history.add(cleaned, reply)
            return {"reply": reply, "intent": intent.model_dump(), "exported_file": None}

        if intent.reset_all:
            self.reset()

        if intent.delete_targets:
            delete_res = self.state_mgr.delete_items(intent.delete_targets)

        if intent.has_new_data and not intent.reset_all:
            extracted = run_portfolio_extractor_cpu(cleaned)
            verified = verify_grounding(extracted, cleaned)
            self.state_mgr.merge(verified)

        reply = run_conversational_writer_cpu(cleaned, intent, self.state_mgr, delete_res)
        self.history.add(cleaned, reply)

        exported_file = None
        if intent.output_format == "readme":
            exported_file = export_readme_md(self.state_mgr.state, str(EXPORTS_DIR / "PORTFOLIO_README.md"))
        elif intent.output_format == "pdf":
            exported_file = export_portfolio_pdf(self.state_mgr.state, str(EXPORTS_DIR / "PORTFOLIO.pdf"))

        return {"reply": reply, "intent": intent.model_dump(), "exported_file": exported_file}


# 11. Testing dan Gradio
def run_e2e_tests() -> Dict[str, Any]:
    agent = PortfolioAgent()
    results = []

    def record(name: str, passed: bool, detail: str):
        results.append({"scenario": name, "passed": passed, "detail": detail})
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}: {detail}")

    # 1. Greeting
    out = agent.step("Halo min, selamat malam!")
    record("1. Greeting", out["intent"]["is_greeting"] and "membantu" in out["reply"].lower(), out["reply"][:90])

    # 2. Empty-state selective request
    out = agent.step("Tolong buatkan bagian projects portofolio saya dong.")
    record("2. Empty-State Selective", "kosong" in out["reply"].lower() and "projects" in out["reply"].lower(), out["reply"][:90])

    # 3. Out-of-scope rejection
    out = agent.step("Resep nasi goreng spesial pakai kecap apa ya?")
    record("3. Out-of-Scope Rejection", out["intent"]["out_of_scope"] and agent.state_mgr.get_pillar_status()["identity"], out["reply"][:90])

    # 4. Role normalization + Power BI -> data_and_ml + short skills
    out = agent.step("Nama saya Andi, seorang pengolah data yang fokus pada analitik bisnis pakai Python, SQL, Power BI, C++, dan .NET.")
    st = agent.state_mgr.state
    norm_ok = st.identity.target_role == "Data Analyst" and st.identity.raw_role_term == "pengolah data"
    pbi_ok = "Power BI" in st.skills.data_and_ml and "Power BI" not in st.skills.tools_and_cloud
    record("4. Role Norm & Power BI -> Data & ML", norm_ok and pbi_ok, f"role={st.identity.target_role}, data_and_ml={st.skills.data_and_ml}")

    # 5. Free-form Indonesian project sentence (lowercase, no 'Proyek:' prefix) + Cert without year
    out = agent.step(
        "Saya pernah membangun aplikasi dashboard penjualan karena tim kesulitan memantau stok gudang pakai Python, Power BI, dan PostgreSQL sehingga waktu rekap turun 45%. "
        "Pengalaman magang di PT Karya Digital (2025). Sertifikat cisco."
    )
    empty_map = agent.state_mgr.get_pillar_status()
    proj_ok = len(agent.state_mgr.state.projects) == 1 and "Dashboard Penjualan" in agent.state_mgr.state.projects[0].name
    record("5. Free-Form Project & Full 4 Pillars", proj_ok and not any(empty_map.values()), f"projects={[p.name for p in st.projects]}, empty={empty_map}")

    # 6. Delete Non-Existent Item
    out = agent.step("Tolong hapus proyek Sistem Blockchain dari portofolio saya.")
    record("6. Delete Non-Existent Item", "belum ditemukan" in out["reply"].lower() and len(agent.state_mgr.state.projects) == 1, out["reply"][:90])

    # 7. Verification Gate Short-Skill Guard
    fake = PortfolioExtractionSchema(skills=SkillsSchema(languages=["C", "R", "Python"]))
    verified_fake = verify_grounding(fake, "Saya hanya pakai Python dan Next.js.")
    record("7. Verification Gate Short-Skill Guard", verified_fake.skills.languages == ["Python"], f"verified_langs={verified_fake.skills.languages}")

    # 8. Dual Export & Narrative Quality Check
    out_md = agent.step("Tolong ekspor ke README.md")
    out_pdf = agent.step("Tolong ekspor ke PDF")
    md_text = Path(out_md["exported_file"]).read_text(encoding="utf-8") if out_md["exported_file"] else ""
    narrative_ok = (
        "## About Me" in md_text
        and "Saya Andi, seorang Data Analyst" in md_text
        and "Memiliki sertifikasi Cisco." in md_text
        and "()" not in md_text
        and "turun 45%" in md_text
    )
    pdf_ok = bool(out_pdf["exported_file"] and os.path.exists(out_pdf["exported_file"]) and os.path.getsize(out_pdf["exported_file"]) > 500)
    record("8. Narrative Quality & Dual Export", narrative_ok and pdf_ok, f"narrative_ok={narrative_ok}, pdf={out_pdf['exported_file']}")

    passed_count = sum(1 for r in results if r["passed"])
    summary = {"total": len(results), "passed": passed_count, "failed": len(results) - passed_count, "results": results}
    with open(RESULTS_DIR / "local_e2e_test_report.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nE2E Summary: {passed_count}/{len(results)} PASSED.")
    return summary


def build_gradio_demo():
    import gradio as gr

    ui_agent = PortfolioAgent()

    def format_status_panel(state_mgr: PortfolioStateManager) -> str:
        st = state_mgr.state
        empty = state_mgr.get_pillar_status()
        badge = lambda is_e: "Kosong" if is_e else "Terisi"
        total_skills = len(st.skills.languages) + len(st.skills.frameworks) + len(st.skills.tools_and_cloud) + len(st.skills.data_and_ml)
        return (
            f"### Status 4 Pilar Portofolio\n"
            f"- **1. Identity:** `{badge(empty['identity'])}` — {st.identity.name or '-'} ({st.identity.target_role or '-'})\n"
            f"- **2. Projects:** `{badge(empty['projects'])}` — {len(st.projects)} studi kasus\n"
            f"- **3. Skills Matrix:** `{badge(empty['skills'])}` — {total_skills} skill terklasifikasi\n"
            f"- **4. Experience & Cert:** `{badge(empty['experience_cert'])}` — {len(st.experience_cert.experiences)} pengalaman, {len(st.experience_cert.certifications)} sertifikasi\n"
        )

    def chat_respond(user_msg, history):
        if not user_msg or not user_msg.strip():
            return "", history or [], format_status_panel(ui_agent.state_mgr), None
        res = ui_agent.step(user_msg)
        history = list(history) if history else []
        history.append({"role": "user", "content": user_msg})
        history.append({"role": "assistant", "content": res["reply"]})
        return "", history, format_status_panel(ui_agent.state_mgr), res.get("exported_file")

    def handle_export_readme():
        return export_readme_md(ui_agent.state_mgr.state, str(EXPORTS_DIR / "PORTFOLIO_README.md")), format_status_panel(ui_agent.state_mgr)

    def handle_export_pdf():
        return export_portfolio_pdf(ui_agent.state_mgr.state, str(EXPORTS_DIR / "PORTFOLIO.pdf")), format_status_panel(ui_agent.state_mgr)

    def handle_reset():
        ui_agent.reset()
        return [], format_status_panel(ui_agent.state_mgr), None

    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs = {"title": "AI Agent IT Portfolio Builder V4"}
    if "theme" in blocks_params:
        blocks_kwargs["theme"] = gr.themes.Soft()

    chatbot_params = inspect.signature(gr.Chatbot.__init__).parameters
    chatbot_kwargs = {"label": "Percakapan dengan Portfolio Agent", "height": 460}
    if "type" in chatbot_params:
        chatbot_kwargs["type"] = "messages"

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.Markdown("# AI Agent IT Portfolio Builder\nUbah kalimat projek Bahasa Indonesia anda menjadi narasi Portofolio IT profesional yang akurat.")
        with gr.Row():
            with gr.Column(scale=2):
                chatbot = gr.Chatbot(**chatbot_kwargs)
                msg_box = gr.Textbox(
                    label="Pesan Anda",
                    placeholder="Ceritakan nama, peran IT, proyek, tech stack, pengalaman, atau minta ekspor README/PDF...",
                    lines=2,
                )
                with gr.Row():
                    send_btn = gr.Button("Kirim", variant="primary")
                    clear_btn = gr.Button("Bersihkan Chat")
            with gr.Column(scale=1):
                status_md = gr.Markdown(format_status_panel(ui_agent.state_mgr))
                gr.Markdown("### Ekspor & Manajemen Profil")
                btn_readme = gr.Button("Export README.md")
                btn_pdf = gr.Button("Export PDF")
                btn_reset = gr.Button("Reset Profil", variant="stop")
                download_file = gr.File(label="Unduh File Portofolio")

        send_btn.click(chat_respond, [msg_box, chatbot], [msg_box, chatbot, status_md, download_file])
        msg_box.submit(chat_respond, [msg_box, chatbot], [msg_box, chatbot, status_md, download_file])
        clear_btn.click(lambda: [], None, chatbot)
        btn_readme.click(handle_export_readme, None, [download_file, status_md])
        btn_pdf.click(handle_export_pdf, None, [download_file, status_md])
        btn_reset.click(handle_reset, None, [chatbot, status_md, download_file])

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Run E2E test suite")
    parser.add_argument("--ui", action="store_true", help="Launch Gradio Web UI")
    args = parser.parse_args()

    if args.test or not args.ui:
        run_e2e_tests()

    if args.ui:
        import gradio as gr
        demo = build_gradio_demo()
        launch_params = inspect.signature(demo.launch).parameters
        launch_kwargs = {"share": False, "debug": False}
        if "theme" in launch_params:
            launch_kwargs["theme"] = gr.themes.Soft()
        gr.close_all()
        demo.launch(**launch_kwargs)
