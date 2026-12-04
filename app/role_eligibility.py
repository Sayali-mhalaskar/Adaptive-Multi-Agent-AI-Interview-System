"""
Which job roles a candidate may be offered ("resume-proven" eligibility).

Two sources decide the list of roles shown after resume analysis:

  1. BRANCH DEFAULTS - each role lists the branches it is open to by default
     (e.g. Embedded Engineer: CS, ECE, Other).
  2. RESUME PROOF - a candidate from another branch can still unlock a role if
     the resume shows enough evidence for it: at least `threshold` distinct
     skill groups of that role (e.g. IT student whose resume mentions Arduino
     + I2C + Embedded C unlocks Embedded Engineer). Roles marked
     "branch-only" (unlock = "never") cannot be unlocked this way.

The rules are stored in app/data/role_rules.json and edited by an admin on the
"Role rules" tab; if the file is missing the DEFAULT_RULES below apply.
Matching is plain keyword matching on the extracted skills and projects: no
LLM, so it works with the LLM down and is easy to explain to a candidate.
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

RULES_PATH = Path(__file__).parent / "data" / "role_rules.json"

BRANCHES = ["CS", "IT", "ECE", "EEE", "Mech", "Civil", "Chem", "MBA", "Other"]
ALL = list(BRANCHES)

# "Other" (a branch not listed) is open to every role, so nobody dead-ends.
_SOFT = ["CS", "IT", "ECE", "Other"]                 # software-leaning branches (others unlock via resume)

DEFAULT_RULES = {
    "threshold": 2,   # distinct skill groups needed to unlock a role from another branch
    "roles": {
        "Backend Developer":   {"branches": _SOFT, "unlock": "resume"},
        "Frontend Developer":  {"branches": _SOFT, "unlock": "resume"},
        "Full Stack Developer": {"branches": _SOFT, "unlock": "resume"},
        "Data Analyst":        {"branches": ALL, "unlock": "resume"},
        "Data Scientist":      {"branches": _SOFT, "unlock": "resume"},
        "AI / ML Engineer":    {"branches": _SOFT, "unlock": "resume"},
        "DevOps Engineer":     {"branches": _SOFT, "unlock": "resume"},
        "QA / Test Engineer":  {"branches": _SOFT, "unlock": "resume"},
        "Embedded Engineer":   {"branches": ["CS", "ECE", "EEE", "Other"], "unlock": "resume"},
        "Electronics / Hardware Engineer": {"branches": ["ECE", "EEE", "Other"], "unlock": "resume"},
        "VLSI / Digital Design Engineer":  {"branches": ["ECE", "Other"], "unlock": "resume"},
        "Electrical Design Engineer":      {"branches": ["EEE", "Other"], "unlock": "resume"},
        "Control & Automation Engineer":   {"branches": ["EEE", "ECE", "Mech", "Chem", "Other"], "unlock": "resume"},
        "Mechanical Design Engineer":      {"branches": ["Mech", "Other"], "unlock": "resume"},
        "Production / Manufacturing Engineer": {"branches": ["Mech", "Chem", "Other"], "unlock": "resume"},
        "Structural Engineer":             {"branches": ["Civil", "Other"], "unlock": "resume"},
        "Site / Construction Engineer":    {"branches": ["Civil", "Other"], "unlock": "resume"},
        "Process Engineer":                {"branches": ["Chem", "Other"], "unlock": "resume"},
        "Business Analyst":    {"branches": ["MBA", "IT", "CS", "Other"], "unlock": "resume"},
        "Marketing Executive": {"branches": ["MBA", "Other"], "unlock": "resume"},
        "Finance Analyst":     {"branches": ["MBA", "Other"], "unlock": "resume"},
        "HR Executive":        {"branches": ["MBA", "Other"], "unlock": "resume"},
    },
}

# Skill groups per role: group label -> keywords. A group counts once if ANY of
# its keywords appears in any extracted skill or project (spacing / case /
# punctuation ignored). Keywords shorter than 3 characters are never used, so
# "c" or "r" can't match by accident.
ROLE_KEYWORDS: Dict[str, Dict[str, List[str]]] = {
    "Backend Developer": {
        "Server language": ["python", "java", "nodejs", "golang", "php", "ruby", "csharp", "dotnet"],
        "Web framework": ["fastapi", "django", "flask", "spring", "express", "laravel"],
        "Database": ["sql", "mysql", "postgres", "mongodb", "database", "redis"],
        "APIs": ["restapi", "rest", "api", "microservice", "graphql"],
    },
    "Frontend Developer": {
        "Web basics": ["html", "css", "bootstrap", "tailwind"],
        "JavaScript": ["javascript", "typescript"],
        "UI framework": ["react", "angular", "vue", "nextjs", "svelte"],
        "Design": ["responsive", "figma", "uiux", "frontend"],
    },
    "Full Stack Developer": {
        "Front end": ["html", "css", "react", "angular", "vue", "javascript"],
        "Back end": ["nodejs", "express", "django", "flask", "fastapi", "spring"],
        "Database": ["sql", "mysql", "postgres", "mongodb"],
        "Full stack": ["fullstack", "mern", "mean"],
    },
    "Data Analyst": {
        "Spreadsheets": ["excel", "spreadsheet", "googlesheets"],
        "BI tools": ["powerbi", "tableau", "looker", "dashboard"],
        "SQL": ["sql", "mysql", "postgres"],
        "Analysis": ["pandas", "numpy", "dataanalysis", "analytics", "statistics"],
    },
    "Data Scientist": {
        "Python data stack": ["pandas", "numpy", "scikit", "sklearn", "matplotlib"],
        "ML": ["machinelearning", "regression", "classification", "clustering"],
        "Statistics": ["statistics", "probability", "hypothesis"],
        "Data tools": ["jupyter", "sql", "datascience"],
    },
    "AI / ML Engineer": {
        "ML": ["machinelearning", "scikit", "sklearn", "xgboost"],
        "Deep learning": ["deeplearning", "tensorflow", "pytorch", "keras", "neuralnetwork", "cnn"],
        "NLP / Vision": ["nlp", "opencv", "computervision", "llm", "transformer"],
        "Python": ["python"],
    },
    "DevOps Engineer": {
        "Containers": ["docker", "kubernetes", "container"],
        "CI/CD": ["cicd", "jenkins", "githubactions", "gitlab", "pipeline"],
        "Cloud": ["aws", "azure", "gcp", "cloud", "terraform"],
        "Linux / scripting": ["linux", "bash", "shell", "ansible"],
    },
    "QA / Test Engineer": {
        "Test tools": ["selenium", "cypress", "playwright", "postman", "jmeter"],
        "Test frameworks": ["junit", "pytest", "testng", "unittest"],
        "Testing practice": ["testing", "testcase", "automationtesting", "manualtesting", "bugtracking", "jira"],
    },
    "Embedded Engineer": {
        "Embedded C": ["embeddedc", "embedded", "firmware", "baremetal"],
        "Microcontrollers": ["microcontroller", "8051", "avr", "atmega", "pic16", "stm32", "armcortex",
                             "cortexm", "esp32", "esp8266", "arduino", "raspberrypipico", "msp430"],
        "Protocols": ["uart", "spi", "i2c", "canbus", "rs485", "modbus"],
        "RTOS": ["rtos", "freertos", "zephyr"],
        "Interfacing": ["adc", "sensor", "gpio", "pwm", "interfacing", "lcd"],
        "IoT": ["iot", "mqtt", "internetofthings"],
    },
    "Electronics / Hardware Engineer": {
        "Analog": ["analog", "opamp", "operationalamplifier", "amplifier", "filterdesign"],
        "Digital": ["digitalelectronics", "logicgate", "flipflop", "combinational", "sequential"],
        "Circuit design": ["circuitdesign", "circuitanalysis", "schematic", "multisim", "proteus", "ltspice", "spice"],
        "PCB": ["pcb", "altium", "kicad", "eagle"],
        "Power electronics": ["powerelectronics", "smps", "converter", "inverter", "rectifier"],
        "Instruments": ["oscilloscope", "multimeter", "signalgenerator", "soldering"],
        "Signals": ["signalsandsystems", "dsp", "signalprocessing", "matlab"],
    },
    "VLSI / Digital Design Engineer": {
        "HDL": ["verilog", "systemverilog", "vhdl", "rtl"],
        "FPGA": ["fpga", "vivado", "quartus", "xilinx", "altera"],
        "VLSI / ASIC": ["vlsi", "cmos", "asic", "cadence", "synopsys", "layout"],
        "Verification": ["uvm", "testbench", "verification"],
        "Digital design": ["digitaldesign", "fsm", "statemachine", "timinganalysis", "sta"],
        "Architecture": ["computerarchitecture", "pipeline", "riscv", "processor"],
    },
    "Electrical Design Engineer": {
        "Power systems": ["powersystem", "transmission", "distribution", "loadflow", "substation", "etap"],
        "Machines": ["transformer", "inductionmotor", "alternator", "synchronousmachine", "electricalmachine"],
        "Protection": ["switchgear", "relay", "protection", "circuitbreaker", "earthing", "shortcircuit"],
        "Design tools": ["autocad", "dialux", "etap", "matlab", "simulink", "electricaldesign", "cabling"],
        "Renewables": ["solar", "photovoltaic", "wind", "renewable", "microgrid"],
    },
    "Control & Automation Engineer": {
        "PLC / SCADA": ["plc", "scada", "hmi", "ladderlogic", "siemens", "allenbradley", "dcs"],
        "Control theory": ["controlsystem", "pid", "statespace", "stability", "controller"],
        "Drives": ["vfd", "drive", "servo", "stepper", "motorcontrol", "inverter"],
        "Instrumentation": ["instrumentation", "sensor", "transmitter", "actuator", "plcprogramming"],
        "Simulation": ["matlab", "simulink", "labview"],
    },
    "Mechanical Design Engineer": {
        "CAD": ["solidworks", "catia", "creo", "autocad", "siemensnx", "inventor", "cad", "fusion360"],
        "Analysis": ["ansys", "fea", "cfd", "finiteelement", "hypermesh", "abaqus"],
        "Design basics": ["machinedesign", "gdt", "tolerance", "gear", "bearing", "shaft", "drafting"],
        "Materials": ["strengthofmaterials", "materials", "fatigue", "stress"],
        "Projects": ["fabrication", "prototype", "3dprinting", "bom", "productdesign"],
    },
    "Production / Manufacturing Engineer": {
        "Processes": ["machining", "cnc", "casting", "welding", "forging", "sheetmetal", "lathe", "milling"],
        "Quality": ["sixsigma", "qualitycontrol", "spc", "iso9001", "inspection", "tqm", "fmea"],
        "Lean": ["lean", "kaizen", "5s", "workplaceorganization", "tpm", "vsm", "kanban", "jit"],
        "Thermal": ["thermodynamics", "heattransfer", "hvac", "refrigeration", "boiler", "icengine"],
        "Planning": ["production", "plantlayout", "ppc", "inventory", "erp", "sap"],
    },
    "Structural Engineer": {
        "Analysis": ["structuralanalysis", "staad", "etabs", "sap2000", "midas"],
        "RCC / steel": ["rcc", "reinforcedconcrete", "steeldesign", "prestressed", "is456", "is800"],
        "Drafting": ["autocad", "revit", "tekla", "bim", "drafting"],
        "Loads": ["seismic", "windload", "loadcalculation", "foundation", "earthquake"],
    },
    "Site / Construction Engineer": {
        "Site work": ["construction", "siteexecution", "sitesupervision", "billing", "boq", "quantitysurveying"],
        "Planning": ["primavera", "msproject", "scheduling", "projectmanagement", "estimation"],
        "Surveying": ["surveying", "totalstation", "autolevel", "gps", "dgps"],
        "Geotech / materials": ["soiltesting", "geotechnical", "concretetechnology", "mixdesign", "cubetest", "foundation"],
        "Safety": ["safety", "hse", "qaqc"],
    },
    "Process Engineer": {
        "Unit operations": ["distillation", "heatexchanger", "absorption", "extraction", "unitoperations", "masstransfer"],
        "Reaction": ["reactor", "reactionengineering", "kinetics", "catalyst"],
        "Process tools": ["aspen", "hysys", "pfd", "pid", "processsimulation", "chemcad"],
        "Safety": ["hazop", "processsafety", "msds", "hazard", "safety"],
        "Control / plant": ["processcontrol", "instrumentation", "plant", "refinery", "petrochemical"],
    },
    "Business Analyst": {
        "Analysis": ["businessanalysis", "requirements", "brd", "stakeholder", "usecase", "processmapping"],
        "Data tools": ["excel", "sql", "powerbi", "tableau", "dashboard", "analytics"],
        "Research": ["marketresearch", "survey", "competitoranalysis", "swot", "feasibility"],
        "Process": ["agile", "scrum", "jira", "kpi"],
    },
    "Marketing Executive": {
        "Digital": ["seo", "sem", "socialmedia", "googleads", "facebookads", "digitalmarketing", "contentmarketing", "emailmarketing"],
        "Sales": ["sales", "leadgeneration", "crm", "salesforce", "hubspot", "b2b", "b2c"],
        "Strategy": ["marketing", "branding", "campaign", "marketresearch", "stp", "positioning"],
        "Analytics": ["googleanalytics", "analytics", "conversion", "roi"],
    },
    "Finance Analyst": {
        "Accounting": ["accounting", "tally", "gst", "bookkeeping", "financialstatements", "audit", "taxation"],
        "Analysis": ["financialanalysis", "ratioanalysis", "valuation", "dcf", "financialmodelling", "budgeting", "forecasting"],
        "Markets": ["equity", "mutualfunds", "investment", "portfolio", "derivatives", "bloomberg", "capitalmarkets"],
        "Tools": ["excel", "sap", "erp", "powerbi"],
    },
    "HR Executive": {
        "Hiring": ["recruitment", "talentacquisition", "sourcing", "screening", "interviewing", "onboarding"],
        "HR ops": ["payroll", "hrms", "hroperations", "compensation", "attendance", "employeeengagement"],
        "Policy / law": ["labourlaw", "posh", "compliance", "providentfund", "esi", "gratuity", "hrpolicies"],
        "Development": ["performancemanagement", "appraisal", "training", "learninganddevelopment", "organisationalbehaviour"],
    },
}


# --- rules file ------------------------------------------------------------

def _copy_defaults() -> dict:
    return json.loads(json.dumps(DEFAULT_RULES))


def load_rules() -> dict:
    """Rules from disk merged over the defaults (a bad/partial file never breaks uploads)."""
    rules = _copy_defaults()
    try:
        saved = json.loads(RULES_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return rules
    if isinstance(saved.get("threshold"), int) and 1 <= saved["threshold"] <= 6:
        rules["threshold"] = saved["threshold"]
    for role, cfg in (saved.get("roles") or {}).items():
        if role in rules["roles"] and isinstance(cfg, dict):
            branches = [b for b in cfg.get("branches", []) if b in BRANCHES]
            unlock = cfg.get("unlock") if cfg.get("unlock") in ("resume", "never") else "resume"
            rules["roles"][role] = {"branches": branches, "unlock": unlock}
    return rules


def validate_and_save_rules(threshold: int, roles: Dict[str, dict], known_roles: List[str]) -> dict:
    """Raises ValueError on bad input; otherwise writes the file and returns the stored rules."""
    if not isinstance(threshold, int) or not 1 <= threshold <= 6:
        raise ValueError("Threshold must be a whole number from 1 to 6.")
    clean = {}
    for role in known_roles:
        cfg = roles.get(role)
        if cfg is None:
            raise ValueError(f"Missing rule for '{role}'.")
        branches = cfg.get("branches", [])
        if any(b not in BRANCHES for b in branches):
            raise ValueError(f"Unknown branch in the rule for '{role}'.")
        if cfg.get("unlock") not in ("resume", "never"):
            raise ValueError(f"Unlock mode for '{role}' must be 'resume' or 'never'.")
        clean[role] = {"branches": [b for b in BRANCHES if b in branches], "unlock": cfg["unlock"]}
    if set(roles) - set(known_roles):
        raise ValueError("Rules contain a role that does not exist.")
    data = {"threshold": threshold, "roles": clean}
    RULES_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


# --- matching ---------------------------------------------------------------

def _terms(text: str) -> set:
    """Word tokens plus 2- and 3-word joins, so 'Power BI' -> 'powerbi', 'op amp' -> 'opamp'."""
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    terms = set(words)
    for n in (2, 3):
        terms.update("".join(words[i:i + n]) for i in range(len(words) - n + 1))
    return terms


def _keyword_hit(keyword: str, terms: set) -> bool:
    if keyword in terms:
        return True
    # tolerate plurals / part numbers: 'microcontrollers', 'stm32f103', 'esp32s3'
    for term in terms:
        if term.startswith(keyword) and (len(term) - len(keyword) <= 2 or keyword[-1].isdigit()):
            return True
    return False


def proof_for_role(role: str, skills: List[str], projects: List[str]) -> List[str]:
    """Labels of the role's skill groups the resume demonstrates (each group counts once)."""
    terms = set()
    for item in list(skills or []) + list(projects or []):
        terms |= _terms(item)
    matched = []
    for label, keywords in ROLE_KEYWORDS.get(role, {}).items():
        if any(_keyword_hit(k, terms) for k in keywords if len(k) >= 3):
            matched.append(label)
    return matched


def eligible_roles(branch: str, skills: List[str], projects: List[str],
                   all_roles: List[str]) -> Tuple[List[str], List[Tuple[str, List[str]]]]:
    """
    Returns (eligible, unlocked):
      eligible - roles to rank: the branch's default roles plus any unlocked ones
      unlocked - [(role, matched_groups)] for roles outside the branch defaults that the
                 resume proves, strongest evidence first
    """
    rules = load_rules()
    defaults, unlocked = [], []
    for role in all_roles:
        cfg = rules["roles"].get(role) or {"branches": ALL, "unlock": "resume"}
        if branch in cfg["branches"]:
            defaults.append(role)
        elif cfg["unlock"] == "resume":
            matched = proof_for_role(role, skills, projects)
            if len(matched) >= rules["threshold"]:
                unlocked.append((role, matched))
    unlocked.sort(key=lambda item: -len(item[1]))
    eligible = defaults + [r for r, _ in unlocked]
    if not eligible:                       # a branch with no roles configured must not dead-end
        eligible = list(all_roles)
    return eligible, unlocked


def ensure_unlocked(suggested: List[str], unlocked: List[Tuple[str, List[str]]], top_n: int = 3) -> List[str]:
    """
    Make sure the best-proven unlocked role is among the suggestions (a small LLM
    might not rank it), replacing the last suggestion if the list is full.
    """
    result = list(suggested)
    if unlocked and not any(role in result for role, _ in unlocked):
        best = unlocked[0][0]
        if len(result) >= top_n:
            result = result[: top_n - 1]
        result.append(best)
    return result


def role_notes(branch: str, skills: List[str], projects: List[str], suggested: List[str]) -> Dict[str, str]:
    """Short label for each suggested role that is outside the branch's defaults."""
    rules = load_rules()
    notes = {}
    for role in suggested:
        cfg = rules["roles"].get(role)
        if cfg and branch not in cfg["branches"]:
            matched = proof_for_role(role, skills, projects)
            notes[role] = "Suggested from your resume" + (f" ({', '.join(matched)})" if matched else "")
    return notes
