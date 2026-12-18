"""LLM client. Works with OpenAI or Gemini, chosen in .env (LLM_PROVIDER=openai|gemini).

Everyone calls ONE function:   call_llm(prompt) -> str (JSON text)
Every failure becomes one of OUR error types, each with a message the page can show:
  LLMRateLimit, LLMTimeout, LLMError (auth, bad model, network...)
LLMBadOutput is raised by whoever checks the answer (e.g. classify.py).
"""
import os

from dotenv import load_dotenv

load_dotenv()

TIMEOUT_SECONDS = 60
_SECRET_KEYS = (
    "LLM_PROVIDER",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "LLM_MODEL",
    "OPENAI_MODEL",
    "GEMINI_MODEL",
)


def _sync_streamlit_secrets() -> None:
    """Expose Streamlit Secrets and optional session API key to os.environ."""
    try:
        import streamlit as st

        session_key = str(st.session_state.get("session_api_key", "")).strip()
        session_provider = str(st.session_state.get("session_llm_provider", "")).strip().lower()
        session_model = str(st.session_state.get("session_llm_model", "")).strip()
        if session_key and session_provider in ("gemini", "openai"):
            os.environ["LLM_PROVIDER"] = session_provider
            target_key_var = "GEMINI_API_KEY" if session_provider == "gemini" else "OPENAI_API_KEY"
            os.environ[target_key_var] = session_key
            if session_model:
                os.environ["LLM_MODEL"] = session_model

        secrets_obj = st.secrets
        for key in _SECRET_KEYS:
            if not os.getenv(key) and key in secrets_obj:
                val = secrets_obj[key]
                if val is not None and str(val).strip():
                    os.environ[key] = str(val).strip()

        # Also support keys nested under a section like [default] or [api].
        for section_key in list(secrets_obj):
            section = secrets_obj[section_key]
            if hasattr(section, "items"):
                for key in _SECRET_KEYS:
                    if not os.getenv(key) and key in section:
                        val = section[key]
                        if val is not None and str(val).strip():
                            os.environ[key] = str(val).strip()
    except Exception:
        pass


def render_api_key_sidebar() -> None:
    """Show AI provider status in the sidebar, with a session-only key fallback."""
    import streamlit as st

    provider, key, model = settings()
    with st.sidebar:
        if key:
            st.success(f"AI configured: `{provider}:{model}`")
            return

        st.warning(
            "No API key found in Streamlit Secrets or `.env`. "
            "Add `GEMINI_API_KEY` in Streamlit Cloud **Settings → Secrets**, "
            "or paste one below for this session."
        )
        chosen_provider = st.selectbox(
            "Provider (session)",
            options=["gemini", "openai"],
            index=0,
            key="session_llm_provider",
        )
        default_model = "gemini-3.5-flash-lite" if chosen_provider == "gemini" else "gpt-4.1-mini"
        st.text_input(
            "API Key (session only)",
            type="password",
            key="session_api_key",
            placeholder="Paste GEMINI_API_KEY or OPENAI_API_KEY",
        )
        st.text_input(
            "Model (optional)",
            key="session_llm_model",
            placeholder=default_model,
        )


class LLMError(Exception):
    """An LLM call failed. str(e) is a message safe to show to the user."""


class LLMRateLimit(LLMError):
    pass


class LLMTimeout(LLMError):
    pass


class LLMBadOutput(LLMError):
    pass


def settings():
    _sync_streamlit_secrets()
    explicit_provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    gemini_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()

    if explicit_provider:
        provider = explicit_provider
    elif openai_key:
        provider = "openai"
    elif gemini_key:
        provider = "gemini"
    else:
        provider = "openai"

    if provider == "gemini":
        model = (
            os.getenv("GEMINI_MODEL") or os.getenv("LLM_MODEL") or "gemini-3.5-flash-lite"
        ).strip()
        return provider, gemini_key, model

    model = (os.getenv("OPENAI_MODEL") or os.getenv("LLM_MODEL") or "gpt-4.1-mini").strip()
    return "openai", openai_key, model


def model_name():
    provider, _, model = settings()
    return f"{provider}:{model}"


def call_llm(prompt):
    provider, key, model = settings()
    if not key:
        name = "GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY"
        raise LLMError(
            f"{name} is not set. Add it to your .env file or Streamlit Secrets and restart the app."
        )
    if provider == "gemini":
        return _call_gemini(prompt, key, model)
    return _call_openai(prompt, key, model)


def _call_openai(prompt, key, model):
    import openai

    client = openai.OpenAI(api_key=key, timeout=TIMEOUT_SECONDS, max_retries=0,
                           default_headers={"Accept-Encoding": "gzip"})
    try:
        resp = client.chat.completions.create(
            model=model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content
    except openai.RateLimitError:
        raise LLMRateLimit("OpenAI rate limit reached. Wait a minute and run again.")
    except openai.APITimeoutError:
        raise LLMTimeout(f"OpenAI did not answer within {TIMEOUT_SECONDS}s.")
    except openai.AuthenticationError:
        raise LLMError("OpenAI rejected the API key. Check OPENAI_API_KEY.")
    except openai.NotFoundError:
        raise LLMError(f"Model '{model}' not found. Check LLM_MODEL.")
    except openai.APIConnectionError:
        raise LLMError("Could not reach OpenAI. Check your internet connection.")
    except openai.APIStatusError as e:
        raise LLMError(f"OpenAI error {e.status_code}.")
    except Exception as e:
        # anything unexpected (library/version problems etc.) -> message, never a crash
        raise LLMError(f"Unexpected error calling OpenAI ({type(e).__name__}: {e}).")


def _call_gemini(prompt, key, model):
    from google import genai
    from google.genai import errors, types

    client = genai.Client(api_key=key,
                          http_options=types.HttpOptions(timeout=TIMEOUT_SECONDS * 1000))
    config = types.GenerateContentConfig(temperature=0, response_mime_type="application/json")
    try:
        return client.models.generate_content(model=model, contents=prompt, config=config).text
    except errors.APIError as e:
        if e.code == 404 and model == "gemini-2.5-flash":
            try:
                return client.models.generate_content(
                    model="gemini-3.5-flash-lite", contents=prompt, config=config
                ).text
            except errors.APIError as fallback_err:
                e = fallback_err
        if e.code == 429:
            raise LLMRateLimit("Gemini rate limit reached (free tier). Wait a minute and run again.")
        if e.code in (401, 403):
            raise LLMError("Gemini rejected the API key. Check GEMINI_API_KEY.")
        if e.code == 404:
            raise LLMError(f"Model '{model}' not found. Check LLM_MODEL.")
        raise LLMError(f"Gemini error {e.code}.")
    except Exception as e:
        if "timeout" in type(e).__name__.lower():
            raise LLMTimeout(f"Gemini did not answer within {TIMEOUT_SECONDS}s.")
        raise LLMError(f"Could not reach Gemini ({type(e).__name__}).")