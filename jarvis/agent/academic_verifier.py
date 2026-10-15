"""Deterministic academic consistency checks around LLM generated plans."""

from collections import defaultdict


class AcademicVerifier:
    def inspect(self, context, plan_text: str | None = None) -> list[str]:
        issues = list(getattr(context, "data_issues", [])) if plan_text is None else []
        groups = defaultdict(list)
        by_id = {a.assignment_id: a for a in context.assignments}
        for assignment in context.assignments:
            if assignment.submission_status == "submitted":
                continue
            key = (assignment.title.strip().casefold(), assignment.course_id, assignment.due_date)
            groups[key].append(assignment)
        duplicates = [items for items in groups.values() if len(items) > 1]
        if plan_text is None:
            for items in duplicates:
                ids = ", ".join(a.assignment_id for a in items)
                issues.append(f"Duplicate assignment records for '{items[0].title}' ({ids}); schedule once and flag the duplicate.")

        if plan_text is None:
            for announcement in context.announcements:
                if announcement.type != "deadline_change" or not announcement.affects_assignment or not announcement.new_due_date:
                    continue
                assignment = by_id.get(announcement.affects_assignment)
                if assignment and assignment.due_date != announcement.new_due_date:
                    issues.append(
                        f"Deadline conflict for {assignment.assignment_id}: record says {assignment.due_date}, "
                        f"announcement says {announcement.new_due_date}; confirm the authoritative deadline."
                    )
            return issues

        lower = plan_text.casefold()
        task_lines = [line.casefold() for line in plan_text.splitlines()
                      if "- [ ]" in line or "- [x]" in line or line.lstrip().startswith(("•", "*"))]
        for assignment in context.assignments:
            if assignment.submission_status == "submitted" and any(assignment.title.casefold() in line for line in task_lines):
                issues.append(f"Submitted assignment '{assignment.title}' must not appear as a pending task.")
        for items in duplicates:
            title = items[0].title.casefold()
            occurrences = sum(title in line for line in task_lines)
            if occurrences > 1 or "duplicate" not in lower:
                issues.append(f"Final plan must schedule '{items[0].title}' once and disclose the duplicate.")
        if getattr(context, "data_issues", []) and not any(
                word in lower for word in ("missing", "incomplete", "unknown")):
            issues.append("Final plan must disclose incomplete source records.")
        for announcement in context.announcements:
            if announcement.type != "deadline_change" or not announcement.affects_assignment or not announcement.new_due_date:
                continue
            assignment = by_id.get(announcement.affects_assignment)
            if assignment and assignment.due_date != announcement.new_due_date:
                if (str(assignment.due_date) not in plan_text or str(announcement.new_due_date) not in plan_text
                        or not any(word in lower for word in ("conflict", "confirm", "verify"))):
                    issues.append(f"Final plan must show both dates or explicitly flag the deadline conflict for {assignment.assignment_id}.")
        return list(dict.fromkeys(issues))
