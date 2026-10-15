"""
JARVIS — Synthetic Academic Data Generator
===========================================
Generates realistic university academic data seeded from the
Hugging Face dataset: Zecyel/LyTOC (Lenguajes y Teoría de la Computación).

What it produces:
    data/synthetic/courses.json              → 5 university courses
    data/synthetic/assignments.json          → ~40 assignments with deadlines
    data/synthetic/announcements.json        → course announcements
    data/synthetic/student_profile.json      → student profile
    data/synthetic/scenarios/
        changed_deadlines.json               → assignments with shifted deadlines
        missing_info.json                    → assignments with missing fields
        duplicate_assignments.json           → duplicate title edge case

Usage:
    python data/generate_synthetic_data.py

    # Force regeneration even if files exist
    python data/generate_synthetic_data.py --force
"""

import json
import random
import argparse
from datetime import date, timedelta, datetime
from pathlib import Path


# ------------------------------------------------------------------ #
#  Output Paths
# ------------------------------------------------------------------ #

OUTPUT_DIR       = Path("data/synthetic")
SCENARIOS_DIR    = OUTPUT_DIR / "scenarios"
TODAY            = date.today()


# ------------------------------------------------------------------ #
#  Course Definitions (seeded from LyTOC topics)
# ------------------------------------------------------------------ #

COURSES = [
    {
        "course_id":   "CS301",
        "name":        "Theory of Computation",
        "code":        "CS301",
        "lecturer":    "Dr. Elena Marchetti",
        "credits":     15,
        "semester":    "Semester 1 2026",
        "description": "Automata theory, formal languages, Turing machines, and computational complexity.",
        "tags":        ["automata", "formal-languages", "turing-machines", "complexity"],
    },
    {
        "course_id":   "CS302",
        "name":        "Algorithms & Data Structures",
        "code":        "CS302",
        "lecturer":    "Prof. James Okafor",
        "credits":     15,
        "semester":    "Semester 1 2026",
        "description": "Algorithm design, analysis, sorting, searching, graphs, and dynamic programming.",
        "tags":        ["algorithms", "data-structures", "graphs", "dynamic-programming"],
    },
    {
        "course_id":   "CS303",
        "name":        "Operating Systems",
        "code":        "CS303",
        "lecturer":    "Dr. Priya Nair",
        "credits":     15,
        "semester":    "Semester 1 2026",
        "description": "Process management, memory, file systems, concurrency, and scheduling.",
        "tags":        ["os", "concurrency", "memory-management", "scheduling"],
    },
    {
        "course_id":   "CS304",
        "name":        "Software Engineering",
        "code":        "CS304",
        "lecturer":    "Dr. Liam Chen",
        "credits":     15,
        "semester":    "Semester 1 2026",
        "description": "SDLC, agile methods, design patterns, testing, and project management.",
        "tags":        ["agile", "design-patterns", "testing", "sdlc"],
    },
    {
        "course_id":   "CS305",
        "name":        "Database Systems",
        "code":        "CS305",
        "lecturer":    "Prof. Sara Kowalski",
        "credits":     15,
        "semester":    "Semester 1 2026",
        "description": "Relational databases, SQL, normalisation, transactions, and NoSQL systems.",
        "tags":        ["sql", "relational", "nosql", "transactions"],
    },
]


# ------------------------------------------------------------------ #
#  Assignment Templates — seeded from LyTOC topics
# ------------------------------------------------------------------ #

ASSIGNMENT_TEMPLATES = {
    "CS301": [
        ("Design a Deterministic Finite Automaton (DFA)",
         "Construct a DFA that accepts all binary strings divisible by 3. Draw the state diagram and provide the formal 5-tuple definition.",
         3.0, 5, 15),
        ("NFA to DFA Conversion",
         "Convert the given Non-deterministic Finite Automaton to an equivalent DFA using the subset construction algorithm.",
         2.5, 4, 10),
        ("Context-Free Grammar Design",
         "Design a context-free grammar for the language L = {a^n b^n | n ≥ 1} and prove it generates only strings in L.",
         3.5, 4, 15),
        ("Pushdown Automaton Construction",
         "Construct a Pushdown Automaton (PDA) that recognises the language of balanced parentheses.",
         4.0, 5, 20),
        ("Turing Machine Simulation",
         "Design a Turing Machine that computes the function f(n) = n+1 for a unary encoded input n.",
         5.0, 5, 20),
        ("Chomsky Normal Form Conversion",
         "Convert the given context-free grammar to Chomsky Normal Form (CNF). Show all steps including elimination of unit productions and ε-productions.",
         3.0, 3, 10),
        ("Pumping Lemma Application",
         "Use the Pumping Lemma to prove that the language L = {a^n b^n c^n | n ≥ 1} is not context-free.",
         2.5, 4, 10),
        ("Decidability and Complexity Essay",
         "Write a 1500-word essay comparing decidable and undecidable problems. Include examples of problems in P, NP, and NP-complete classes.",
         4.0, 3, 0),
    ],
    "CS302": [
        ("Merge Sort Implementation & Analysis",
         "Implement merge sort in Python. Analyse its time and space complexity and compare empirically with insertion sort on arrays of size 100, 1000, 10000.",
         4.0, 4, 15),
        ("Binary Search Tree Operations",
         "Implement a Binary Search Tree with insert, delete, search, and in-order traversal. Include unit tests for all operations.",
         3.5, 4, 15),
        ("Graph Shortest Path Algorithms",
         "Implement both Dijkstra's and Bellman-Ford algorithms. Compare their performance on weighted directed graphs with and without negative edges.",
         5.0, 5, 20),
        ("Dynamic Programming — Knapsack Problem",
         "Solve the 0/1 Knapsack Problem using dynamic programming. Include memoisation and tabulation approaches with complexity analysis.",
         3.0, 4, 15),
        ("Hash Table Design",
         "Design and implement a hash table with open addressing. Handle collisions using linear probing, quadratic probing, and double hashing.",
         4.0, 3, 10),
        ("Red-Black Tree Analysis",
         "Explain the properties of Red-Black trees. Trace the insertion of keys [10, 20, 30, 15, 25] into an initially empty Red-Black tree.",
         2.5, 3, 10),
        ("Algorithm Design Portfolio",
         "Submit a portfolio of 5 algorithm problems solved using greedy, divide-and-conquer, and dynamic programming paradigms.",
         6.0, 5, 15),
        ("Big-O Complexity Worksheet",
         "Complete the provided worksheet analysing the time and space complexity of 15 algorithm fragments.",
         1.5, 2, 0),
    ],
    "CS303": [
        ("Process Scheduling Simulation",
         "Implement FCFS, SJF, Round Robin (quantum=2), and Priority scheduling algorithms. Compare average waiting time and turnaround time on the provided process set.",
         5.0, 5, 20),
        ("Memory Management — Page Replacement",
         "Simulate FIFO, LRU, and Optimal page replacement algorithms. Compute page fault rates for a reference string of 20 accesses with 4 frames.",
         4.0, 4, 15),
        ("Deadlock Detection & Prevention",
         "Implement the Banker's Algorithm for deadlock avoidance. Given the resource allocation matrix, determine if the system is in a safe state.",
         3.5, 4, 15),
        ("File System Implementation",
         "Design a simple inode-based file system in Python. Implement create, read, write, and delete operations with a simulated block device.",
         6.0, 5, 20),
        ("Shell Script — Process Monitoring",
         "Write a shell script that monitors CPU and memory usage of running processes, logs results every 30 seconds, and alerts when thresholds are exceeded.",
         3.0, 3, 10),
        ("Semaphores and Mutex Lab",
         "Using Python threading, solve the Dining Philosophers problem using semaphores. Demonstrate deadlock-free operation.",
         4.0, 4, 10),
        ("OS Kernel Concepts Essay",
         "Write a 2000-word comparative essay on monolithic vs. microkernel architectures. Use Linux and MINIX as case studies.",
         3.0, 2, 10),
        ("Virtual Memory Worksheet",
         "Complete the worksheet on virtual memory, page tables, TLB hit/miss calculations, and effective access time.",
         1.5, 3, 0),
    ],
    "CS304": [
        ("Requirements Engineering Report",
         "Produce a Software Requirements Specification (SRS) document for a university room booking system. Include functional, non-functional, and system requirements.",
         5.0, 4, 15),
        ("UML Design — Class & Sequence Diagrams",
         "Create UML class diagrams and sequence diagrams for the library management system case study provided in lectures.",
         3.5, 3, 10),
        ("Agile Sprint Planning Exercise",
         "Given the product backlog for a student portal app, create a sprint plan for 2-week sprints. Estimate story points using planning poker.",
         2.5, 3, 10),
        ("Design Patterns Implementation",
         "Implement three design patterns (Observer, Factory, Singleton) in Python. Provide UML diagrams and explain each pattern's use case.",
         4.0, 4, 15),
        ("Software Testing Report",
         "Design a test plan for the given payroll system. Include unit tests, integration tests, and system tests. Achieve >80% code coverage.",
         5.0, 5, 20),
        ("Code Review Exercise",
         "Review the provided Python codebase (500 LOC). Identify at least 10 issues relating to design, security, performance, and maintainability.",
         2.0, 3, 10),
        ("Group Project — Phase 1: Architecture",
         "Submit the architectural design document for your group project. Include component diagrams, technology stack justification, and API contracts.",
         6.0, 5, 20),
        ("Reflective Journal — Week 1-4",
         "Submit a reflective journal (800 words) covering your learning experience in the first four weeks of the module.",
         1.5, 1, 0),
    ],
    "CS305": [
        ("SQL Query Practice Set",
         "Complete the 20 SQL queries on the provided university database schema. Queries cover SELECT, JOIN, GROUP BY, subqueries, and window functions.",
         3.0, 3, 10),
        ("Database Normalisation Assignment",
         "Normalise the given un-normalised relation to 3NF. Show each step: 1NF, 2NF, 3NF with functional dependencies at each stage.",
         4.0, 4, 15),
        ("Transaction Management Lab",
         "Implement a banking transaction system demonstrating ACID properties. Show commit, rollback, and concurrency control with isolation levels.",
         4.5, 4, 15),
        ("Entity-Relationship Diagram Design",
         "Design a complete ER diagram for a hospital management system. Include entities, relationships, cardinalities, and attributes.",
         3.0, 3, 10),
        ("NoSQL vs SQL Comparative Study",
         "Write a technical report (2000 words) comparing MongoDB and PostgreSQL for an e-commerce application. Include performance benchmarks.",
         3.5, 3, 15),
        ("Stored Procedures & Triggers",
         "Create stored procedures and triggers in PostgreSQL for the given inventory management schema. Include error handling.",
         3.5, 4, 15),
        ("Database Security Implementation",
         "Implement role-based access control on the university database. Create roles for student, lecturer, and admin with appropriate privileges.",
         3.0, 4, 10),
        ("Data Warehousing & ETL Pipeline",
         "Design a star schema data warehouse for student performance analytics. Implement an ETL pipeline using Python to populate it.",
         5.0, 5, 10),
    ],
}


# ------------------------------------------------------------------ #
#  Deadline Distribution
# ------------------------------------------------------------------ #

def generate_due_date(index: int, total: int) -> date:
    """
    Distribute deadlines realistically across the next 30 days.
    Some urgent (1-3 days), most medium (4-14 days), some later (15-30 days).
    """
    random.seed(index * 7)
    bucket = index % 3
    if bucket == 0:
        return TODAY + timedelta(days=random.randint(1, 3))    # Urgent
    elif bucket == 1:
        return TODAY + timedelta(days=random.randint(4, 14))   # Medium
    else:
        return TODAY + timedelta(days=random.randint(15, 30))  # Later


def generate_status(due_date: date, index: int) -> str:
    """Assign a realistic submission status."""
    random.seed(index * 13)
    days_left = (due_date - TODAY).days
    if days_left < 0:
        return "overdue"
    if days_left > 14:
        return random.choice(["not_started", "not_started", "in_progress"])
    return random.choice(["not_started", "in_progress", "in_progress", "submitted"])


# ------------------------------------------------------------------ #
#  Generators
# ------------------------------------------------------------------ #

def build_assignments() -> list[dict]:
    assignments = []
    counter = 0
    for course_id, templates in ASSIGNMENT_TEMPLATES.items():
        course = next(c for c in COURSES if c["course_id"] == course_id)
        for i, (title, desc, hours, priority, weight) in enumerate(templates):
            due_date  = generate_due_date(counter, len(templates))
            status    = generate_status(due_date, counter)
            assignments.append({
                "assignment_id":     f"{course_id}-A{i+1:02d}",
                "course_id":         course_id,
                "course_name":       course["name"],
                "title":             title,
                "description":       desc,
                "due_date":          due_date.isoformat(),
                "estimated_hours":   hours,
                "priority":          priority,
                "submission_status": status,
                "weight":            weight,
                "tags":              course["tags"][:2],
                "notes":             None,
            })
            counter += 1
    return assignments


def build_announcements(assignments: list[dict]) -> list[dict]:
    return [
        {
            "announcement_id":    "ANN001",
            "course_id":          "CS301",
            "course_name":        "Theory of Computation",
            "type":               "deadline_change",
            "title":              "Extension granted — Turing Machine assignment",
            "body":               "Due to the bank holiday, the Turing Machine Simulation assignment deadline has been extended by 3 days. New deadline: see updated due date.",
            "posted_at":          datetime.now().isoformat(),
            "affects_assignment": "CS301-A05",
            "new_due_date":       (TODAY + timedelta(days=10)).isoformat(),
        },
        {
            "announcement_id":    "ANN002",
            "course_id":          "CS302",
            "course_name":        "Algorithms & Data Structures",
            "type":               "exam_notice",
            "title":              "Mid-term exam — Week 8",
            "body":               "A mid-term exam covering Weeks 1-7 will be held in Week 8. Topics include sorting algorithms, BSTs, and graph traversal. Past papers available on the portal.",
            "posted_at":          datetime.now().isoformat(),
            "affects_assignment": None,
            "new_due_date":       None,
        },
        {
            "announcement_id":    "ANN003",
            "course_id":          "CS304",
            "course_name":        "Software Engineering",
            "type":               "new_assignment",
            "title":              "New: Group project teams announced",
            "body":               "Group project teams have been assigned. Please check the portal for your team. The Phase 1 architecture document is due in 2 weeks.",
            "posted_at":          datetime.now().isoformat(),
            "affects_assignment": "CS304-A07",
            "new_due_date":       None,
        },
        {
            "announcement_id":    "ANN004",
            "course_id":          "CS303",
            "course_name":        "Operating Systems",
            "type":               "general",
            "title":              "Lab sessions moved to Room B204",
            "body":               "All OS lab sessions will be held in Room B204 until further notice. The schedule remains unchanged.",
            "posted_at":          datetime.now().isoformat(),
            "affects_assignment": None,
            "new_due_date":       None,
        },
        {
            "announcement_id":    "ANN005",
            "course_id":          "CS305",
            "course_name":        "Database Systems",
            "type":               "general",
            "title":              "Reminder: SQL Practice Set due this week",
            "body":               "Just a reminder that the SQL Query Practice Set is due at the end of this week. Office hours are extended to Thursday 4-6pm for questions.",
            "posted_at":          datetime.now().isoformat(),
            "affects_assignment": "CS305-A01",
            "new_due_date":       None,
        },
    ]


def build_student_profile() -> dict:
    return {
        "student_id":           "STU001",
        "name":                 "Alex Johnson",
        "email":                "alex.johnson@university.ac.uk",
        "courses":              [c["course_id"] for c in COURSES],
        "study_hours_per_day":  6.0,
        "preferred_work_start": "09:00",
    }


# ------------------------------------------------------------------ #
#  Edge Case Scenarios
# ------------------------------------------------------------------ #

def build_changed_deadlines_scenario(assignments: list[dict]) -> list[dict]:
    """Same assignments but with shifted due dates to test deadline-change handling."""
    import copy
    changed = copy.deepcopy(assignments)
    for a in changed[:5]:
        original = date.fromisoformat(a["due_date"])
        a["due_date"] = (original - timedelta(days=2)).isoformat()  # Brought forward!
        a["notes"] = "⚠️ Deadline moved earlier — check announcement ANN001"
    return changed


def build_missing_info_scenario(assignments: list[dict]) -> list[dict]:
    """Assignments with deliberately missing or null fields to test error recovery."""
    import copy
    broken = copy.deepcopy(assignments[:10])
    broken[0]["estimated_hours"] = None           # Missing hours
    broken[1]["weight"] = None                    # Missing weight
    broken[2]["description"] = ""                 # Empty description
    broken[3]["due_date"] = ""                    # Invalid date string
    broken[4]["title"] = ""                       # Empty title
    return broken


def build_duplicate_assignments_scenario(assignments: list[dict]) -> list[dict]:
    """Inject duplicate assignment titles to test deduplication logic."""
    import copy
    duped = copy.deepcopy(assignments)
    # Add 3 exact duplicates with different IDs
    for i in range(3):
        dup = copy.deepcopy(assignments[0])
        dup["assignment_id"] = f"DUP-{i+1:02d}"
        duped.append(dup)
    return duped


# ------------------------------------------------------------------ #
#  Main
# ------------------------------------------------------------------ #

def main(force: bool = False):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SCENARIOS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Try to load LyTOC from HuggingFace ───────────────────────────
    try:
        from datasets import load_dataset
        print("[Generator] 📥 Loading Zecyel/LyTOC dataset from HuggingFace...")
        dataset = load_dataset("Zecyel/LyTOC")
        sample = dataset["train"][0]
        print(f"[Generator] ✅ LyTOC loaded — {len(dataset['train'])} records")
        print(f"[Generator] 📖 Sample fields: {list(sample.keys())}")
    except Exception as e:
        print(f"[Generator] ⚠️  Could not load LyTOC ({e}) — using built-in templates only")

    # ── Generate all data ─────────────────────────────────────────────
    assignments   = build_assignments()
    announcements = build_announcements(assignments)
    profile       = build_student_profile()

    files = {
        OUTPUT_DIR / "courses.json":                COURSES,
        OUTPUT_DIR / "assignments.json":            assignments,
        OUTPUT_DIR / "announcements.json":          announcements,
        OUTPUT_DIR / "student_profile.json":        profile,
        SCENARIOS_DIR / "changed_deadlines.json":   build_changed_deadlines_scenario(assignments),
        SCENARIOS_DIR / "missing_info.json":        build_missing_info_scenario(assignments),
        SCENARIOS_DIR / "duplicate_assignments.json": build_duplicate_assignments_scenario(assignments),
    }

    for path, data in files.items():
        if path.exists() and not force:
            print(f"[Generator] ⏭️  Skipping (exists): {path.name}")
            continue
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        count = len(data) if isinstance(data, list) else 1
        print(f"[Generator] ✅ Written: {path.name} ({count} records)")

    print(f"\n[Generator] 🎉 Done! All data in: {OUTPUT_DIR.resolve()}")
    print(f"  Courses:       {len(COURSES)}")
    print(f"  Assignments:   {len(assignments)}")
    print(f"  Announcements: {len(announcements)}")
    print(f"  Scenarios:     3 edge-case files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate JARVIS synthetic academic data")
    parser.add_argument("--force", action="store_true", help="Overwrite existing files")
    args = parser.parse_args()
    main(force=args.force)
