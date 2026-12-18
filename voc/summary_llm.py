import json
import os
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

ROOT = Path(__file__).resolve().parents[1]
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env')
except ImportError:
    pass  # OS environment variables also work.

def ask(metrics):
    try:
        from voc.llm import _sync_streamlit_secrets

        _sync_streamlit_secrets()
    except Exception:
        pass
    provider = (
        os.getenv('LLM_PROVIDER', '').strip().lower()
        or ('openai' if os.getenv('OPENAI_API_KEY', '').strip() else 'gemini')
    )
    if provider == 'openai':
        url = 'https://api.openai.com/v1/chat/completions'
        key = os.getenv('OPENAI_API_KEY', '').strip()
        model = (os.getenv('OPENAI_MODEL') or os.getenv('LLM_MODEL') or 'gpt-4.1-mini').strip()
    elif provider == 'gemini':
        url = 'https://generativelanguage.googleapis.com/v1beta/openai/chat/completions'
        key = (os.getenv('GEMINI_API_KEY') or os.getenv('GOOGLE_API_KEY') or '').strip()
        model = (
            os.getenv('GEMINI_MODEL') or os.getenv('LLM_MODEL') or 'gemini-3.5-flash-lite'
        ).strip()
    else:
        raise ValueError('LLM_PROVIDER must be openai or gemini.')
    if not key or not model:
        raise ValueError('Check the provider API key and LLM_MODEL in your environment.')
    prompt = (ROOT/'prompts'/'summary.txt').read_text(encoding='utf-8')

    def _send(target_model):
        payload = {'model':target_model, 'response_format':{'type':'json_object'},
                   'messages':[{'role':'system','content':prompt},
                               {'role':'user','content':json.dumps(metrics,ensure_ascii=False)}]}
        request = Request(url,data=json.dumps(payload).encode(),headers={
            'Authorization':'Bearer '+key,'Content-Type':'application/json'})
        with urlopen(request,timeout=25) as response:
            return json.load(response)['choices'][0]['message']['content']

    try:
        try:
            return _send(model)
        except HTTPError as e:
            if e.code == 404 and model == 'gemini-2.5-flash':
                return _send('gemini-3.5-flash-lite')
            raise
    except HTTPError as e:
        messages = {400:'Check model and JSON mode support.',401:'Check API key.',
                    403:'Check API permissions.',404:'Check model ID.',
                    429:'Rate limit or quota reached. Retry later.'}
        raise ValueError(messages.get(e.code,'AI service unavailable. Retry.')) from None
    except (URLError,TimeoutError,OSError):
        raise ValueError('AI connection failed or timed out. Retry.') from None
    except (ValueError,TypeError,IndexError,KeyError):
        raise ValueError('Unexpected AI response. Retry.') from None
