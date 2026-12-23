"""Run an agent, waiting and retrying when the model is rate-limited (429) or overloaded (503).

The free Gemini tier allows only a few requests per minute: hitting the limit is normal.
We catch Pydantic AI's provider-independent exceptions, so this keeps working if the model changes.
"""

import time

from pydantic_ai.exceptions import ModelQuotaExceededError, ModelRateLimitError, ModelUnavailableError


def run_with_retry(agent, prompt: str, max_attempts: int = 4, base_delay: float = 15.0):
    """Call agent.run_sync(prompt); on a temporary error, wait and try again.

    Waits base_delay, then 2x, then 4x... ("exponential backoff"), unless the server says how long to wait.
    """
    for attempt in range(1, max_attempts + 1):
        try:
            return agent.run_sync(prompt)

        except ModelQuotaExceededError:
            # Daily quota used up: waiting a minute will not help, so stop right away.
            print("[retry] Daily quota exhausted: try again tomorrow, or switch model in config.py.")
            raise

        except (ModelRateLimitError, ModelUnavailableError) as error:
            if attempt == max_attempts:
                raise  # out of attempts: let the error reach the caller
            wait = error.retry_after or base_delay * 2 ** (attempt - 1)
            print(f"[retry] {type(error).__name__} (attempt {attempt}/{max_attempts}), waiting {wait:.0f} s...")
            time.sleep(wait)
