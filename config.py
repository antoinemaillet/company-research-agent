"""Central configuration. Change the model here, and only here."""

import os

from dotenv import load_dotenv

# Read the .env file and put GOOGLE_API_KEY into the process environment.
# The key itself never appears in the code.
load_dotenv()

# Silence Pydantic AI's startup banner and daily update check, to keep logs readable.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")

# Bare Gemini model id, used by the raw google-genai SDK (step 1).
GEMINI_MODEL = "gemini-3.7-flash"

# Pydantic AI model string: "<provider>:<model>".
# To switch provider later, change this single line (e.g. "openai:...", "anthropic:...").
MODEL = f"google:{GEMINI_MODEL}"
