"""Grounded executive summary generation and report export (Member 4)."""

import json
import re
import pandas as pd

def metrics(frame):
    df = frame.copy()
    df.columns = df.columns.str.strip().str.lower()
    missing = {'feedback_id','comment','theme','sentiment'} - set(df.columns)
    if missing:
        raise ValueError('Missing analysed columns: ' + ', '.join(sorted(missing)))
    df = df[df.comment.fillna('').astype(str).str.strip().ne('')].copy()
    if df.empty:
        raise ValueError('No comments in this selection.')
    if df.feedback_id.isna().any() or df.feedback_id.duplicated().any():
        raise ValueError('Check for missing or duplicate feedback IDs.')
    df.sentiment = (
        df.sentiment.fillna('').astype(str).str.strip().str.lower().replace({'neutral': 'mixed'})
    )
    df.theme = df.theme.fillna('').astype(str).str.strip()
    labels = ['positive','negative','mixed']
    if not df.sentiment.isin(labels).all() or df.theme.eq('').any():
        raise ValueError('Finish classification before generating a report.')
    negative = df[df.sentiment == 'negative']
    ranking = negative.groupby('theme').size().sort_values(ascending=False, kind='stable')
    issues = []
    for i,(theme,count) in enumerate(ranking.head(3).items(),1):
        rows = negative[negative.theme == theme].sort_values('feedback_id')
        sample = rows.iloc[0]
        issues.append(dict(id=f'I{i}', theme=theme, count=int(count),
            source=str(sample.feedback_id), quote=str(sample.comment),
            examples=rows.comment.drop_duplicates().head(3).tolist()))
    return dict(total=len(df), **{k:int(df.sentiment.eq(k).sum()) for k in labels}, issues=issues)



def validate(m, result):
    if not isinstance(result,dict) or set(result) != {'overview','issues'} or not isinstance(result['issues'],list):
        raise ValueError('Invalid AI response structure.')
    texts = [result['overview']]
    ids = []
    for item in result['issues']:
        if not isinstance(item,dict) or set(item) != {'id','finding','action'}:
            raise ValueError('Invalid issue structure.')
        ids.append(item['id'])
        texts.extend([item['finding'], item['action']])
    expected = [i['id'] for i in m['issues']]
    if len(ids) != len(expected) or any(ids.count(i)!=1 for i in expected):
        raise ValueError('Missing, duplicate or unknown issue ID.')
    for text in texts:
        if not isinstance(text,str) or not 5 <= len(text.strip()) <= 240 or re.search(r'[0-9%\n]',text):
            raise ValueError('Invalid prose or unverified figures. Retry generation.')

def report(m, result):
    validate(m,result)
    by_id = {x['id']:x for x in result['issues']}
    lines = ['QuickBite | Executive summary', '   '.join(f'{k.title()} {m[k]}' for k in ('total','positive','negative','mixed')), result['overview']]
    for issue in m['issues']:
        a = by_id[issue['id']]
        lines.append(f"{issue['theme']} | Negative comments: {issue['count']}\n{a['finding']}\n"
                     f"“{issue['quote']}” ({issue['source']})\nRecommended action: {a['action']}")
    return '\n\n'.join(lines)

def generate(m):
    from voc.summary_llm import ask
    if not m['issues']:
        raise ValueError('No negative comments.')
    try:
        raw = (ask(m) or '').strip()
        if raw.startswith('```'):
            raw = raw.strip('`').removeprefix('json').strip()
        answer = json.loads(raw)
    except (TypeError,json.JSONDecodeError):
        raise ValueError('Invalid model JSON. Retry generation.') from None
    return report(m,answer)
