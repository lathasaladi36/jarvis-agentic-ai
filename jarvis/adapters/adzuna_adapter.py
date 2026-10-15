"""
JARVIS — Adzuna Jobs Adapter
==============================
Base code for searching job listings via the Adzuna API.

Current state: BASE CODE READY — no credentials mapped.
Activate by adding to .env:
    ADZUNA_APP_ID=your_app_id
    ADZUNA_APP_KEY=your_app_key
    ADZUNA_COUNTRY=gb        (gb | us | au | ca | de | fr | in | nl | pl | ru | sg | za)

No OAuth required — Adzuna uses simple API key authentication.
Register for free at: https://developer.adzuna.com

Capabilities (once activated):
    - search_jobs()          → Search jobs by keyword and location
    - search_graduate_jobs() → Search specifically for graduate/entry-level roles
    - get_job_categories()   → List available job categories
    - get_salary_stats()     → Get average salary for a job type
"""

import json
import urllib.parse
import urllib.request
from typing import Optional

from config import config


class AdzunaAdapter:
    """
    Adzuna Jobs adapter for JARVIS.

    Provides job search capabilities for students exploring graduate opportunities.
    Uses API key authentication — no OAuth required.
    """

    # ── Status ────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        return config.is_adzuna_configured

    def status(self) -> dict:
        if not config.is_adzuna_configured:
            return {
                "status":  "not_configured",
                "message": (
                    "Add ADZUNA_APP_ID and ADZUNA_APP_KEY to .env to activate. "
                    "Register free at https://developer.adzuna.com"
                ),
            }
        return {
            "status":  "ready",
            "message": f"Adzuna adapter active. Country: {config.ADZUNA_COUNTRY.upper()}",
        }

    # ── Job Search ────────────────────────────────────────────────────

    def search_jobs(
        self,
        keywords:     str,
        location:     str  = "",
        results_per_page: int = 10,
        page:         int  = 1,
        sort_by:      str  = "relevance",   # relevance | date | salary
        full_time:    bool = True,
    ) -> dict:
        """
        Search for job listings matching keywords and location.

        Args:
            keywords:         Job search keywords (e.g. "Python developer").
            location:         Location filter (e.g. "London"). Empty = nationwide.
            results_per_page: Number of results (max 50).
            page:             Results page number.
            sort_by:          Sort order: 'relevance' | 'date' | 'salary'.
            full_time:        Filter to full-time positions only.

        Returns:
            dict with 'status', 'count', 'total', and 'jobs' list.
        """
        guard = self._check_availability()
        if guard:
            return guard

        try:
            params = {
                "app_id":          config.ADZUNA_APP_ID,
                "app_key":         config.ADZUNA_APP_KEY,
                "results_per_page": min(results_per_page, 50),
                "what":            keywords,
                "sort_by":         sort_by,
                "content-type":    "application/json",
            }
            if location:
                params["where"] = location
            if full_time:
                params["full_time"] = 1

            country  = config.ADZUNA_COUNTRY
            endpoint = f"jobs/{country}/search/{page}"
            result   = self._api_get(endpoint, params)

            jobs = [self._format_job(j) for j in result.get("results", [])]
            return {
                "status":   "success",
                "total":    result.get("count", 0),
                "page":     page,
                "count":    len(jobs),
                "keywords": keywords,
                "location": location or "nationwide",
                "jobs":     jobs,
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def search_graduate_jobs(
        self,
        field:    str = "computer science",
        location: str = "",
        results:  int = 10,
    ) -> dict:
        """
        Search specifically for graduate and entry-level positions.

        Args:
            field:    Subject area (e.g. 'computer science', 'software engineering').
            location: Location filter.
            results:  Number of results.

        Returns:
            dict with job listings.
        """
        keywords = f"graduate {field} entry level"
        return self.search_jobs(
            keywords=keywords,
            location=location,
            results_per_page=results,
            sort_by="date",
        )

    # ── Categories ────────────────────────────────────────────────────

    def get_job_categories(self) -> dict:
        """
        Retrieve available job categories from Adzuna.

        Returns:
            dict with 'status' and 'categories' list.
        """
        guard = self._check_availability()
        if guard:
            return guard

        try:
            params   = {"app_id": config.ADZUNA_APP_ID, "app_key": config.ADZUNA_APP_KEY}
            country  = config.ADZUNA_COUNTRY
            result   = self._api_get(f"jobs/{country}/categories", params)
            return {
                "status":     "success",
                "categories": [
                    {"tag": c.get("tag"), "label": c.get("label")}
                    for c in result.get("results", [])
                ],
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    # ── Salary Stats ──────────────────────────────────────────────────

    def get_salary_stats(self, keywords: str, location: str = "") -> dict:
        """
        Get average, min, and max salary data for a given job type.

        Args:
            keywords: Job type to query (e.g. 'software engineer').
            location: Optional location filter.

        Returns:
            dict with salary statistics.
        """
        guard = self._check_availability()
        if guard:
            return guard

        try:
            params = {
                "app_id":  config.ADZUNA_APP_ID,
                "app_key": config.ADZUNA_APP_KEY,
                "what":    keywords,
            }
            if location:
                params["where"] = location

            country = config.ADZUNA_COUNTRY
            result  = self._api_get(f"jobs/{country}/histogram", params)
            return {
                "status":   "success",
                "keywords": keywords,
                "location": location or "nationwide",
                "histogram": result.get("histogram", {}),
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    # ── Private Helpers ───────────────────────────────────────────────

    def _check_availability(self) -> Optional[dict]:
        s = self.status()
        return None if s["status"] == "ready" else s

    def _format_job(self, job: dict) -> dict:
        """Simplify a raw Adzuna job result."""
        return {
            "id":          job.get("id"),
            "title":       job.get("title"),
            "company":     job.get("company", {}).get("display_name", "Unknown"),
            "location":    job.get("location", {}).get("display_name", ""),
            "salary_min":  job.get("salary_min"),
            "salary_max":  job.get("salary_max"),
            "description": job.get("description", "")[:300] + "..." if job.get("description") else "",
            "created":     job.get("created"),
            "redirect_url": job.get("redirect_url"),
        }

    def _api_get(self, endpoint: str, params: dict) -> dict:
        """Make a GET request to the Adzuna API."""
        base    = config.ADZUNA_BASE_URL.rstrip("/").rsplit("/api", 1)[0]
        url     = f"{base}/v1/api/{endpoint}?{urllib.parse.urlencode(params)}"
        req     = urllib.request.Request(url, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read().decode("utf-8"))


# ── Module-level singleton ────────────────────────────────────────────
adzuna = AdzunaAdapter()

if __name__ == "__main__":
    print(adzuna.status())
