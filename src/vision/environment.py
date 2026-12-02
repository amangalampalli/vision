"""Load local configuration once at package startup without replacing exports."""

from pathlib import Path

from dotenv import load_dotenv


def load_environment(path: Path | None = None) -> bool:
    """Load the checkout's .env, or cwd/.env for an installed distribution.

    An explicit path supports embedding and tests. Existing process variables
    take precedence. PYTHON_DOTENV_DISABLED=1 disables loading entirely.
    """
    if path is None:
        checkout = Path(__file__).resolve().parents[2]
        root = (
            checkout
            if (checkout / "pyproject.toml").is_file()
            and (checkout / "src" / "vision").is_dir()
            else Path.cwd()
        )
        path = root / ".env"
    return load_dotenv(dotenv_path=path, override=False, interpolate=False)
