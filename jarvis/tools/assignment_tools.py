"""
JARVIS — Assignment Tools
==========================
Tools for querying, filtering, and inspecting academic assignments.

All functions are registered with the ToolRegistry and called by
the JARVIS agent during its ReAct reasoning loop.

Registered tools:
    list_assignments(status)          → All assignments filtered by status
    get_assignment_details(id)        → Full detail for a single assignment
    find_duplicates()                 → Detect duplicate assignment titles
"""

from jarvis.tools.registry import registry


# ------------------------------------------------------------------ #
#  list_assignments
# ------------------------------------------------------------------ #

@registry.register(
    description=(
        "List all academic assignments, optionally filtered by submission status. "
        "Returns title, course, due date, estimated hours, priority, and status for each."
    ),
    needs_context=True,
)
def list_assignments(context, status: str = "all") -> list[dict]:
    """
    Return assignments filtered by submission status.

    Args:
        status: Filter option — 'all' | 'not_started' | 'in_progress' | 'submitted' | 'overdue'

    Returns:
        List of assignment summaries sorted by due date.
    """
    assignments = context.assignments

    # Apply status filter
    if status != "all":
        assignments = [
            a for a in assignments
            if a.submission_status == status
            or (status == "overdue" and a.is_overdue)
        ]

    # Sort by due date (earliest first)
    sorted_assignments = sorted(assignments, key=lambda a: a.due_date)

    return [
        {
            "assignment_id":     a.assignment_id,
            "title":             a.title,
            "course":            a.course_name,
            "due_date":          a.due_date.isoformat(),
            "days_until_due":    a.days_until_due,
            "estimated_hours":   a.estimated_hours,
            "priority":          a.priority,
            "submission_status": a.submission_status,
            "weight":            a.weight,
            "is_urgent":         a.is_urgent,
            "is_overdue":        a.is_overdue,
        }
        for a in sorted_assignments
    ]


# ------------------------------------------------------------------ #
#  get_assignment_details
# ------------------------------------------------------------------ #

@registry.register(
    description=(
        "Get full details for a single assignment by its ID, including "
        "description, priority score, and any student notes."
    ),
    needs_context=True,
)
def get_assignment_details(context, assignment_id: str) -> dict:
    """
    Return full detail for a single assignment.

    Args:
        assignment_id: The assignment identifier, e.g. 'CS301-A01'.

    Returns:
        Full assignment record including description and computed priority score.
    """
    match = next(
        (a for a in context.assignments if a.assignment_id == assignment_id),
        None,
    )

    if match is None:
        # Try case-insensitive partial match
        lower_id = assignment_id.lower()
        match = next(
            (a for a in context.assignments if lower_id in a.assignment_id.lower()),
            None,
        )

    if match is None:
        all_ids = [a.assignment_id for a in context.assignments]
        return {
            "error":       f"Assignment '{assignment_id}' not found.",
            "available_ids": all_ids[:10],  # Show first 10 as hint
        }

    return {
        "assignment_id":     match.assignment_id,
        "title":             match.title,
        "course":            match.course_name,
        "description":       match.description,
        "due_date":          match.due_date.isoformat(),
        "days_until_due":    match.days_until_due,
        "estimated_hours":   match.estimated_hours,
        "priority":          match.priority,
        "priority_score":    round(match.priority_score, 2),
        "submission_status": match.submission_status,
        "weight":            match.weight,
        "is_urgent":         match.is_urgent,
        "is_overdue":        match.is_overdue,
        "notes":             match.notes,
        "tags":              match.tags,
    }


# ------------------------------------------------------------------ #
#  find_duplicates
# ------------------------------------------------------------------ #

@registry.register(
    description=(
        "Detect assignments with duplicate titles across all courses. "
        "Returns a list of duplicated titles with their IDs for deduplication."
    ),
    needs_context=True,
)
def find_duplicates(context) -> dict:
    """
    Scan all assignments for duplicate titles.

    Returns:
        Dict with 'has_duplicates' flag and list of duplicated groups.
    """
    seen:       dict[str, list] = {}
    duplicates: list[dict]      = []

    for a in context.assignments:
        title_key = a.title.lower().strip()
        if title_key not in seen:
            seen[title_key] = []
        seen[title_key].append({
            "assignment_id": a.assignment_id,
            "course":        a.course_name,
            "due_date":      a.due_date.isoformat(),
            "status":        a.submission_status,
        })

    for title, instances in seen.items():
        if len(instances) > 1:
            duplicates.append({
                "title":     title,
                "count":     len(instances),
                "instances": instances,
            })

    return {
        "has_duplicates": len(duplicates) > 0,
        "duplicate_count": len(duplicates),
        "duplicates":      duplicates,
        "recommendation":  (
            "Include only the earliest-due instance in your plan, and flag the rest."
            if duplicates else "No duplicates found — all assignment titles are unique."
        ),
    }
