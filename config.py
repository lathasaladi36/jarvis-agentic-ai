"""
JARVIS — Central Configuration
================================
Reads all environment variables from .env and exposes a single
typed config object to the rest of the application.

Usage:
    from config import config
    print(config.OLLAMA_MODEL)

Environment modes:
    local       → reads from .env file (default, used now)
    production  → reads from macOS Keychain via keyring
    cloud       → reads from Google Cloud Secret Manager
"""

import os
from dataclasses import dataclass
from dotenv import load_dotenv

# Load .env file into environment (safe no-op if file doesn't exist)
load_dotenv()


def _get(key: str, default: str = "") -> str:
    """Fetch an environment variable with a safe default."""
    return os.getenv(key, default).strip()


def _get_int(key: str, default: int = 0) -> int:
    """Fetch an integer environment variable with a safe default."""
    try:
        return int(os.getenv(key, str(default)))
    except ValueError:
        return default


# ------------------------------------------------------------------ #
#  Config Dataclass — single source of truth for all settings
# ------------------------------------------------------------------ #

@dataclass(frozen=True)
class JarvisConfig:

    # ── Environment ──────────────────────────────────────────────────
    ENV: str

    # ── LLM Engine Selection ─────────────────────────────────────────
    LLM_ENGINE: str          # Primary engine: 'gemini' | 'ollama'
    LLM_FALLBACK_ENGINE: str # Fallback engine: 'ollama' | 'none'
    LLM_FALLBACK_ENABLED: bool  # Enable fallback if primary fails

    # ── Ollama (Fallback LLM) ─────────────────────────────────────────
    OLLAMA_BASE_URL: str
    OLLAMA_MODEL: str
    OLLAMA_TIMEOUT: int
    OLLAMA_MAX_RETRIES: int

    # ── Data Paths ───────────────────────────────────────────────────
    DATA_DIR: str
    LOG_DIR: str
    HF_DATASET: str

    # ── Agent Settings ───────────────────────────────────────────────
    AGENT_MAX_ITERATIONS: int
    AGENT_SESSION_TIMEOUT: int           # seconds (3600 = 1 hour)

    # ── Gmail (OAuth 2.0) ────────────────────────────────────────────
    GMAIL_AUTH_MODE: str
    GMAIL_CLIENT_ID: str
    GMAIL_CLIENT_SECRET: str
    GMAIL_REDIRECT_URI: str
    GMAIL_ADDRESS: str
    GMAIL_IMAP_PASSWORD: str
    GMAIL_IMAP_HOST: str
    GMAIL_SMTP_HOST: str
    GMAIL_SUMMARY_RECIPIENT: str

    # ── Daily digest ────────────────────────────────────────────────
    DIGEST_ENABLED: bool
    DIGEST_TIME: str
    DIGEST_TIMEZONE: str
    DIGEST_LOOKBACK_HOURS: int
    DIGEST_MAX_EMAILS: int
    DIGEST_STATE_FILE: str

    # ── Google Classroom (OAuth 2.0) ─────────────────────────────────
    GCLASSROOM_CLIENT_ID: str
    GCLASSROOM_CLIENT_SECRET: str

    # ── Moodle Web Services ───────────────────────────────────────────
    ACADEMIC_SOURCE: str
    MOODLE_BASE_URL: str
    MOODLE_TOKEN: str

    # ── Adzuna Jobs (API Key) ────────────────────────────────────────
    ADZUNA_APP_ID: str
    ADZUNA_APP_KEY: str
    ADZUNA_COUNTRY: str
    ADZUNA_BASE_URL: str
    JOB_PREFERRED_LOCATIONS: str
    JOB_TARGET_LEVELS: str
    JOB_PRIMARY_SKILLS: str

    # ── Gemini API (Primary LLM) ──────────────────────────────────────
    GEMINI_API_KEY: str
    GEMINI_MODEL: str

    # ── Student-Trained LoRA Adapter (Local Open-Weights LLM) ─────────
    LORA_BASE_MODEL: str = "Qwen/Qwen2.5-1.5B-Instruct"
    LORA_ADAPTER_PATH: str = "./models/jarvis_lora_adapter"

    # ── Derived helpers ──────────────────────────────────────────────
    @property
    def is_gemini_primary(self) -> bool:
        """Returns True if Gemini is configured as the primary LLM engine."""
        return self.LLM_ENGINE == "gemini" and bool(self.GEMINI_API_KEY)

    @property
    def is_ollama_fallback(self) -> bool:
        """Returns True if Ollama fallback is enabled."""
        return self.LLM_FALLBACK_ENABLED and self.LLM_FALLBACK_ENGINE == "ollama"

    @property
    def is_gmail_configured(self) -> bool:
        """Return whether the selected Gmail authentication mode is configured."""
        if self.GMAIL_AUTH_MODE == "imap_smtp":
            return bool(self.GMAIL_ADDRESS and self.GMAIL_IMAP_PASSWORD)
        return bool(self.GMAIL_CLIENT_ID and self.GMAIL_CLIENT_SECRET)

    @property
    def is_classroom_configured(self) -> bool:
        """Returns True only when Google Classroom credentials have been provided."""
        return bool(self.GCLASSROOM_CLIENT_ID and self.GCLASSROOM_CLIENT_SECRET)

    @property
    def is_moodle_configured(self) -> bool:
        """Return whether the Moodle REST endpoint and token are configured."""
        return bool(self.MOODLE_BASE_URL and self.MOODLE_TOKEN)

    @property
    def is_adzuna_configured(self) -> bool:
        """Returns True only when Adzuna API credentials have been provided."""
        return bool(self.ADZUNA_APP_ID and self.ADZUNA_APP_KEY)

    @property
    def is_gemini_configured(self) -> bool:
        """Returns True only when Gemini API key has been provided."""
        return bool(self.GEMINI_API_KEY)


# ------------------------------------------------------------------ #
#  Secret resolution — adapts based on JARVIS_ENV
# ------------------------------------------------------------------ #

def _resolve_secret(key: str, default: str = "") -> str:
    """
    Resolves a secret based on the active environment:

    local       → reads from .env file (via os.getenv)
    production  → reads from macOS Keychain (via keyring)
    cloud       → reads from Google Cloud Secret Manager
    """
    env = _get("JARVIS_ENV", "local")

    if env == "local":
        return _get(key, default)

    elif env == "production":
        # macOS Keychain — requires: pip install keyring
        try:
            import keyring  # type: ignore
            value = keyring.get_password("jarvis", key.lower())
            return value if value else default
        except ImportError:
            return _get(key, default)

    elif env == "cloud":
        # Google Cloud Secret Manager — requires: pip install google-cloud-secret-manager
        try:
            from google.cloud import secretmanager  # type: ignore
            project_id = _get("GCP_PROJECT_ID", "")
            if not project_id:
                return _get(key, default)
            client = secretmanager.SecretManagerServiceClient()
            name = f"projects/{project_id}/secrets/jarvis-{key.lower()}/versions/latest"
            response = client.access_secret_version(request={"name": name})
            return response.payload.data.decode("UTF-8")
        except Exception:
            return _get(key, default)

    return _get(key, default)


# ------------------------------------------------------------------ #
#  Build the config singleton
# ------------------------------------------------------------------ #

config = JarvisConfig(
    # ── Environment ──────────────────────────────────────────────
    ENV=_get("JARVIS_ENV", "local"),

    # ── LLM Engine ───────────────────────────────────────────────
    LLM_ENGINE=_get("LLM_ENGINE", "gemini"),
    LLM_FALLBACK_ENGINE=_get("LLM_FALLBACK_ENGINE", "ollama"),
    LLM_FALLBACK_ENABLED=_get("LLM_FALLBACK_ENABLED", "false").lower() == "true",

    # ── Ollama (Fallback) ─────────────────────────────────────────
    OLLAMA_BASE_URL=_get("OLLAMA_BASE_URL", "http://localhost:11434"),
    OLLAMA_MODEL=_get("OLLAMA_MODEL", "llama3.2:3b"),
    OLLAMA_TIMEOUT=_get_int("OLLAMA_TIMEOUT", 60),
    OLLAMA_MAX_RETRIES=_get_int("OLLAMA_MAX_RETRIES", 3),

    # ── Data ─────────────────────────────────────────────────────
    DATA_DIR=_get("DATA_DIR", "./data/synthetic"),
    LOG_DIR=_get("LOG_DIR", "./logs"),
    HF_DATASET=_get("HF_DATASET", "Zecyel/LyTOC"),

    # ── Agent ────────────────────────────────────────────────────
    AGENT_MAX_ITERATIONS=_get_int("AGENT_MAX_ITERATIONS", 10),
    AGENT_SESSION_TIMEOUT=_get_int("AGENT_SESSION_TIMEOUT", 3600),

    # ── Gmail ────────────────────────────────────────────────────
    GMAIL_AUTH_MODE=_get("GMAIL_AUTH_MODE", "oauth").lower(),
    GMAIL_CLIENT_ID=_resolve_secret("GMAIL_CLIENT_ID"),
    GMAIL_CLIENT_SECRET=_resolve_secret("GMAIL_CLIENT_SECRET"),
    GMAIL_REDIRECT_URI=_get("GMAIL_REDIRECT_URI", "http://localhost:8080/callback"),
    GMAIL_ADDRESS=_get("GMAIL_ADDRESS"),
    GMAIL_IMAP_PASSWORD=_resolve_secret("GMAIL_IMAP_PASSWORD"),
    GMAIL_IMAP_HOST=_get("GMAIL_IMAP_HOST", "imap.gmail.com"),
    GMAIL_SMTP_HOST=_get("GMAIL_SMTP_HOST", "smtp.gmail.com"),
    GMAIL_SUMMARY_RECIPIENT=_get("GMAIL_SUMMARY_RECIPIENT"),

    # ── Daily digest ────────────────────────────────────────────────
    DIGEST_ENABLED=_get("DIGEST_ENABLED", "false").lower() == "true",
    DIGEST_TIME=_get("DIGEST_TIME"),
    DIGEST_TIMEZONE=_get("DIGEST_TIMEZONE", "America/Chicago"),
    DIGEST_LOOKBACK_HOURS=_get_int("DIGEST_LOOKBACK_HOURS", 24),
    DIGEST_MAX_EMAILS=_get_int("DIGEST_MAX_EMAILS", 100),
    DIGEST_STATE_FILE=_get("DIGEST_STATE_FILE", "./logs/daily_digest_state.json"),

    # ── Google Classroom ─────────────────────────────────────────
    GCLASSROOM_CLIENT_ID=_resolve_secret("GCLASSROOM_CLIENT_ID"),
    GCLASSROOM_CLIENT_SECRET=_resolve_secret("GCLASSROOM_CLIENT_SECRET"),

    # ── Moodle Web Services ────────────────────────────────────────
    ACADEMIC_SOURCE=_get("ACADEMIC_SOURCE", "google_classroom").lower(),
    MOODLE_BASE_URL=_get("MOODLE_BASE_URL").rstrip("/"),
    MOODLE_TOKEN=_resolve_secret("MOODLE_TOKEN"),

    # ── Adzuna ───────────────────────────────────────────────────
    ADZUNA_APP_ID=_resolve_secret("ADZUNA_APP_ID"),
    ADZUNA_APP_KEY=_resolve_secret("ADZUNA_APP_KEY"),
    ADZUNA_COUNTRY=_get("ADZUNA_COUNTRY", "gb"),
    ADZUNA_BASE_URL=_get("ADZUNA_BASE_URL", "https://api.adzuna.com/v1/api/jobs"),
    JOB_PREFERRED_LOCATIONS=_get("JOB_PREFERRED_LOCATIONS", "Dallas,Texas,Remote,US"),
    JOB_TARGET_LEVELS=_get("JOB_TARGET_LEVELS", "intern,entry-level,graduate,junior"),
    JOB_PRIMARY_SKILLS=_get("JOB_PRIMARY_SKILLS", "python,sql,machine learning,ai"),

    # ── Gemini ───────────────────────────────────────────────────
    GEMINI_API_KEY=_resolve_secret("GEMINI_API_KEY"),
    GEMINI_MODEL=_get("GEMINI_MODEL", "gemini-1.5-flash"),

    # ── Student-Trained LoRA Adapter ─────────────────────────────
    LORA_BASE_MODEL=_get("LORA_BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"),
    LORA_ADAPTER_PATH=_get("LORA_ADAPTER_PATH", "./models/jarvis_lora_adapter"),
)


# ------------------------------------------------------------------ #
#  Quick config status check (safe to print — shows NO secret values)
# ------------------------------------------------------------------ #

def print_config_status() -> None:
    """Prints a safe summary of which services are configured."""
    print("\n╔══════════════════════════════╗")
    print("║   JARVIS — Config Status     ║")
    print("╠══════════════════════════════╣")
    print(f"║  ENV          : {config.ENV:<14}║")
    print(f"║  LLM Engine   : {config.LLM_ENGINE:<14}║")
    print(f"║  Fallback     : {config.LLM_FALLBACK_ENGINE if config.LLM_FALLBACK_ENABLED else 'disabled':<14}║")
    print("╠══════════════════════════════╣")
    print(f"║  Gemini (LLM) : {'✅ configured' if config.is_gemini_configured else '⏳ pending':<14}║")
    print(f"║  Ollama       : {'✅ fallback'   if config.is_ollama_fallback   else '⏳ disabled':<14}║")
    print(f"║  Gmail        : {'✅ configured' if config.is_gmail_configured else '⏳ pending':<14}║")
    print(f"║  Classroom    : {'✅ configured' if config.is_classroom_configured else '⏳ pending':<14}║")
    print(f"║  Adzuna       : {'✅ configured' if config.is_adzuna_configured else '⏳ pending':<14}║")
    print("╚══════════════════════════════╝\n")


if __name__ == "__main__":
    print_config_status()
