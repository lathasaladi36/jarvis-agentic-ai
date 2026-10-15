"""
JARVIS — Deadline Tools
========================
Tools for calculating deadlines, urgency, and composite priority scores.

All functions are registered with the ToolRegistry and called by
the JARVIS agent during its ReAct reasoning loop.

Registered tools:
    get_urgent_assignments(threshold_days)   → Assignments due within N days
    calculate_priority_score(assignment_id)  → Composite urgency score
    days_until_deadline(assignment_id)       → Integer days remaining
    list_announcements()                     → Announcements incl. deadline changes
"""

from jarvis.tools.registry import registry


# ------------------------------------------------------------------ #
#  get_urgent_assignments
# ------------------------------------------------------------------ #

@registry.register(
    description=(
        "Get all assignments due within a given number of days. "
        "Sorted by urgency — most critical first. "
        "Returns title, course, due date, estimated hours, and priority score."
    ),
    needs_context=True,
)
def get_urgent_assignments(context, threshold_days: int = 3) -> dict:
    """
    Return assignments due within threshold_days days.

    Args:
        threshold_days: Number of days to look ahead (default 3).

    Returns:
        Dict with urgent assignment list and summary counts.
    """
    urgent  = []
    overdue = []

    for a in context.assignments:
        if a.submission_status == "submitted":
            continue

        days = a.days_until_due
        if days < 0:
            overdue.append(a)
        elif days <= threshold_days:
            urgent.append(a)

    # Sort urgent by days remaining (most urgent first), then by priority score
    urgent.sort(key=lambda a: (a.days_until_due, -a.priority_score))
    # Sort overdue by how far past deadline (most overdue first)
    overdue.sort(key=lambda a: a.days_until_due)

    def fmt(a, label: str) -> dict:
        return {
            "assignment_id":   a.assignment_id,
            "title":           a.title,
            "course":          a.course_name,
            "due_date":        a.due_date.isoformat(),
            "days_until_due":  a.days_until_due,
            "estimated_hours": a.estimated_hours,
            "priority":        a.priority,
            "priority_score":  round(a.priority_score, 2),
            "status":          a.submission_status,
            "flag":            label,
        }

    return {
        "threshold_days":  threshold_days,
        "urgent_count":    len(urgent),
        "overdue_count":   len(overdue),
        "urgent":  [fmt(a, "URGENT")  for a in urgent],
        "overdue": [fmt(a, "OVERDUE") for a in overdue],
        "total_hours_needed": round(
            sum(a.estimated_hours for a in urgent + overdue), 1
        ),
        "recommendation": _urgency_recommendation(urgent, overdue),
    }


def _urgency_recommendation(urgent: list, overdue: list) -> str:
    if overdue:
        return (
            f"{len(overdue)} overdue assignment(s) detected — address these immediately. "
            f"Contact lecturers if needed."
        )
    if not urgent:
        return "No urgent assignments — great time to work ahead on upcoming tasks."
    total_hours = sum(a.estimated_hours for a in urgent)
    return (
        f"{len(urgent)} urgent assignment(s) totalling {total_hours}h. "
        f"Prioritise these today and tomorrow."
    )


# ------------------------------------------------------------------ #
#  calculate_priority_score
# ------------------------------------------------------------------ #

@registry.register(
    description=(
        "Calculate a composite priority score for a specific assignment. "
        "Score is based on deadline urgency, grade weight, and estimated hours. "
        "Higher score = more important to work on now."
    ),
    needs_context=True,
)
def calculate_priority_score(context, assignment_id: str) -> dict:
    """
    Compute and explain the priority score for a given assignment.

    Formula:
        score = (priority_level × 2) + (grade_weight / 10) + urgency_bonus
        urgency_bonus = max(0, (7 - days_remaining) × 0.5)   if not overdue
                      = 10.0                                   if overdue

    Args:
        assignment_id: The assignment ID, e.g. 'CS301-A01'.

    Returns:
        Dict with score, breakdown, and ranking context.
    """
    match = next(
        (a for a in context.assignments if a.assignment_id == assignment_id),
        None,
    )
    if match is None:
        return {"error": f"Assignment '{assignment_id}' not found."}

    days          = match.days_until_due
    priority_pts  = match.priority * 2
    weight_pts    = match.weight / 10
    urgency_bonus = (
        10.0 if days < 0
        else max(0.0, (7 - days) * 0.5)
    )
    total_score   = priority_pts + weight_pts + urgency_bonus

    # Rank among all pending assignments
    all_pending = [
        a for a in context.assignments
        if a.submission_status != "submitted"
    ]
    all_scores  = sorted([a.priority_score for a in all_pending], reverse=True)
    rank        = all_scores.index(total_score) + 1 if total_score in all_scores else "N/A"

    return {
        "assignment_id":    match.assignment_id,
        "title":            match.title,
        "course":           match.course_name,
        "priority_score":   round(total_score, 2),
        "breakdown": {
            "priority_level_pts": priority_pts,
            "grade_weight_pts":   round(weight_pts, 2),
            "urgency_bonus":      round(urgency_bonus, 2),
        },
        "rank_among_pending": f"{rank} of {len(all_pending)}",
        "interpretation": _interpret_score(total_score),
    }


def _interpret_score(score: float) -> str:
    if score >= 20:
        return "🔴 Critical — work on this immediately."
    if score >= 14:
        return "🟠 High — schedule within the next 24 hours."
    if score >= 9:
        return "🟡 Medium — plan for this week."
    return "🟢 Low — can be deferred without risk."


# ------------------------------------------------------------------ #
#  days_until_deadline
# ------------------------------------------------------------------ #

@registry.register(
    description=(
        "Return the number of days remaining until an assignment's deadline. "
        "Negative values mean the assignment is overdue."
    ),
    needs_context=True,
)
def days_until_deadline(context, assignment_id: str) -> dict:
    """
    Return days remaining until the deadline for a given assignment.

    Args:
        assignment_id: The assignment ID, e.g. 'CS301-A01'.

    Returns:
        Dict with days remaining, due date, and status label.
    """
    match = next(
        (a for a in context.assignments if a.assignment_id == assignment_id),
        None,
    )
    if match is None:
        return {"error": f"Assignment '{assignment_id}' not found."}

    days = match.days_until_due

    if days < 0:
        label = f"OVERDUE by {abs(days)} day(s)"
    elif days == 0:
        label = "DUE TODAY"
    elif days == 1:
        label = "DUE TOMORROW"
    elif days <= 3:
        label = f"URGENT — {days} days remaining"
    elif days <= 7:
        label = f"This week — {days} days remaining"
    else:
        label = f"{days} days remaining"

    return {
        "assignment_id":   match.assignment_id,
        "title":           match.title,
        "due_date":        match.due_date.isoformat(),
        "days_remaining":  days,
        "status":          label,
        "already_submitted": match.submission_status == "submitted",
    }


# ------------------------------------------------------------------ #
#  list_announcements
# ------------------------------------------------------------------ #

@registry.register(
    description=(
        "List all course announcements including deadline changes, new assignments, "
        "and general notices. Always check this before finalising the study plan."
    ),
    needs_context=True,
)
def list_announcements(context) -> dict:
    """
    Return all course announcements sorted by post date (newest first).

    Returns:
        Dict with announcement list and count of deadline changes.
    """
    announcements = sorted(
        context.announcements,
        key=lambda a: a.posted_at,
        reverse=True,
    )

    deadline_changes = [
        a for a in announcements if a.type == "deadline_change"
    ]

    return {
        "total":            len(announcements),
        "deadline_changes": len(deadline_changes),
        "announcements": [
            {
                "announcement_id":    a.announcement_id,
                "course":             a.course_name,
                "type":               a.type,
                "title":              a.title,
                "body":               a.body,
                "posted_at":          a.posted_at.isoformat(),
                "affects_assignment": a.affects_assignment,
                "new_due_date":       a.new_due_date.isoformat() if a.new_due_date else None,
            }
            for a in announcements
        ],
        "action_required": (
            f"⚠️  {len(deadline_changes)} deadline change(s) found — update your plan accordingly."
            if deadline_changes
            else "No deadline changes found."
        ),
    }
