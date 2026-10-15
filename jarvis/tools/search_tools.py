"""
JARVIS — Search Tools
======================
Tools for searching graduate job listings via Adzuna.

Current state: Routes to the Adzuna adapter.
Returns 'not_configured' gracefully until API credentials are added.

Registered tools:
    search_jobs(keywords, location)         → General job search
    search_graduate_jobs(field, location)   → Entry-level / graduate roles
"""

from jarvis.tools.registry import registry
from jarvis.adapters.adzuna_adapter import adzuna


# ------------------------------------------------------------------ #
#  search_jobs
# ------------------------------------------------------------------ #

@registry.register(
    description=(
        "Search for job listings matching given keywords and optional location. "
        "Returns job titles, companies, salaries, and links. "
        "Useful when the student wants to explore career opportunities. "
        "Returns 'not_configured' if Adzuna credentials are not yet set."
    ),
)
def search_jobs(keywords: str, location: str = "") -> dict:
    """
    Search Adzuna job listings by keywords.

    Args:
        keywords: Job search keywords, e.g. 'Python developer', 'data analyst'.
        location: Optional location filter, e.g. 'London'. Empty = nationwide.

    Returns:
        Dict with job listings or a not_configured status.
    """
    return adzuna.search_jobs(
        keywords=keywords,
        location=location,
        results_per_page=5,
    )


# ------------------------------------------------------------------ #
#  search_graduate_jobs
# ------------------------------------------------------------------ #

@registry.register(
    description=(
        "Search specifically for graduate and entry-level job opportunities "
        "in a given field. Ideal for final-year students exploring careers. "
        "Returns 'not_configured' if Adzuna credentials are not yet set."
    ),
)
def search_graduate_jobs(field: str = "computer science", location: str = "") -> dict:
    """
    Search for graduate / entry-level positions in a specific field.

    Args:
        field:    Study area, e.g. 'computer science', 'software engineering'.
        location: Optional location filter.

    Returns:
        Dict with graduate job listings or a not_configured status.
    """
    return adzuna.search_graduate_jobs(
        field=field,
        location=location,
        results=5,
    )
