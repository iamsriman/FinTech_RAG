"""Read the free request counter without recording credentials or key labels."""
import secrets
from generation import client
from generation.errors import GenerationError

def counter(http):
    r = http.get(client.BASE + "/key", params={"_": secrets.token_hex(6)})
    if r.status_code != 200:
        raise GenerationError("authentication" if r.status_code in (401, 403) else "provider")
    val = r.json()["data"].get("free_model_daily_requests")
    if isinstance(val, dict):
        return {
            k: v for k, v in val.items() if k in ("remaining", "used", "limit") and type(v) == int
        }
    return val if type(val) == int else None


