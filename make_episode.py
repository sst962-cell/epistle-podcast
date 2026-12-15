#!/usr/bin/env python3
"""Make today's Epistle episode: pick the next author and one of their writings, write a two-host script about that writing (now and then about the author's life instead), voice it, store it.

Run by GitHub Actions once a day. Needs GEMINI_API_KEY (free key from aistudio.google.com) and ffmpeg.
Local test without a key:  python3 make_episode.py --mock --site /path/to/epistle-web --out /tmp/out
"""
import argparse, base64, datetime as dt, json, os, random, re, subprocess, sys, time, urllib.request, urllib.error, wave, zoneinfo

KEEP_DAYS = 7
HOSTS = {'Hannah': os.environ.get('VOICE_A') or 'Sulafat', 'Eli': os.environ.get('VOICE_B') or 'Charon'}
TEXT_MODEL = os.environ.get('TEXT_MODEL') or 'gemini-3.5-flash-lite'
TTS_MODELS = [m for m in [os.environ.get('TTS_MODEL'), 'gemini-3.1-flash-tts-preview', 'gemini-2.5-flash-preview-tts'] if m]
API = 'https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent'
NOT_PEOPLE = {'hts', 'verbum', 'skriflig', 'wtj', 'heidelberg', 'didache'}   # journals, a catechism and a church order have no one to introduce
SOURCE_WORDS = 2800


def read(site, path):
    if re.match(r'^https?://', site):
        req = urllib.request.Request(site.rstrip('/') + '/' + path, headers={'User-Agent': 'epistle-podcast'})
        return json.load(urllib.request.urlopen(req, timeout=60))
    return json.load(open(os.path.join(site, path)))


def words(t):
    return len(t.split())


def load_catalogue(site):
    auth = {}
    for p in ('data/authors.json', 'data/fathers/authors.json'):
        auth.update(read(site, p))
    units = read(site, 'data/index.json')['units'] + read(site, 'data/fathers/index.json')['units']
    quotes = read(site, 'data/quotes.json') + read(site, 'data/fathers/quotes.json')
    series = {s['id']: s for s in read(site, 'data/fathers/series.json')}
    by = {}
    for u in units:
        by.setdefault(u['a'], {}).setdefault(u['series'], []).append(u)
    for v in by.values():
        for l in v.values():
            l.sort(key=lambda u: u['n'])
    qs = {}
    for q in quotes:
        qs.setdefault(q['a'], []).append(q)
    people = {h: a for h, a in auth.items() if h not in NOT_PEOPLE}
    return people, by, qs, series


def pick_author(people, done, rng):
    left = [h for h in people if h not in done]
    if not left:
        done.clear()
        left = list(people)
    left.sort()
    return rng.choice(left)


def gather(site, handle, a, by, qs, series, rng, kind='writing'):
    """Bio, a run of consecutive passages from one work, and a few of the author's best-known lines.
    Returns (source text, work title, passage label)."""
    parts, work, label = [], None, None
    works = by.get(handle, {})
    if works:
        sid = rng.choice(sorted(works))
        us = works[sid]
        start = rng.randrange(0, max(1, len(us) - 3))
        files = {}
        got = 0
        for u in us[start:]:
            if got >= SOURCE_WORDS:
                break
            f = files.get(u['file']) or files.setdefault(u['file'], read(site, 'data/text/%s.json' % u['file']))
            body = (f.get(u['id']) or {}).get('p') or []
            txt = '\n\n'.join(re.sub(r'^## ', '', p if isinstance(p, str) else p.get('t', '')) for p in body)
            if not txt.strip():
                continue
            if not parts:
                label = u.get('title')
            parts.append(txt)
            got += words(txt)
        work = (us[0].get('work') or (series.get(sid) or {}).get('name') or sid)
    lines = [q['text'] + ' (' + q.get('src', '') + ')' for q in rng.sample(qs.get(handle, []), min(6, len(qs.get(handle, []))))]
    src = 'ABOUT: %s, %s. %s\n' % (a['name'], a['yrs'], a['bio'])
    src += 'Known for: %s\nInfluenced by: %s\nInfluenced: %s\n' % ('; '.join(a.get('gifts', [])), ', '.join(a.get('from', [])), ', '.join(a.get('to', [])))
    if parts:
        src += '\nTEXT FROM %s (starting at "%s"):\n%s\n' % (work, label, '\n\n'.join(parts)[:SOURCE_WORDS * 8])
    if lines and kind == 'story':
        src += '\nLINES THEY ARE KNOWN FOR:\n- ' + '\n- '.join(lines) + '\n'
    return src, work, label


COMMON = """- Warm, curious, unhurried. Plain words, short sentences, no jargon left unexplained.
- Quote the source only where it helps, in short stretches (under 25 words), word for word, and say whose words they are. Never invent a quotation. Facts about the person's life that are not in the source must be ones you are sure of; leave out anything doubtful.
- Hannah opens by welcoming listeners to Epistle Daily. Eli closes. Close plainly, with no slogan or sermon.
- Sound like real people. No lists in speech, no "let's dive in", no "tapestry", "testament", "journey", "delve", "it's not just X, it's Y", and no summing-up line that repeats what was already said. Let them disagree or admit a puzzle now and then.
- Write turns as spoken text only. No stage directions, music cues or sound effects.
- Give an episode title (under 8 words, no colon) and a two-sentence description for the app. The description says what the episode is about; it never says what the show will cover in future.
"""

PROMPT_WRITING = """You write the script for a short daily podcast called Epistle Daily. Each day two friends, Hannah and Eli, read one piece of writing from the church's past and talk it through: what it says, how it works, and what it asks of a reader today.

Today's writing: "{work}" by {name} ({yrs}), beginning at "{label}".

Rules:
- About {target} words of dialogue, roughly {minutes} minutes spoken.
- The episode is about the writing itself. Spend the time on the passage in the source: what the author argues or describes, the images and turns of thought, and the questions it raises. Give the author's life and period only as much room as the passage needs (a sentence or two at the start), not a biography.
- Walk through the passage in order, quote the best lines, and explain anything an ordinary listener would not know. End with one thing a listener could try or think about this week.
{common}
SOURCE
{source}
"""

PROMPT_STORY = """You write the script for a short daily podcast called Epistle Daily. Two friends, Hannah and Eli, talk about one figure from church history so the listener meets them properly.

Today's figure: {name} ({yrs}).

Rules:
- About {target} words of dialogue, roughly {minutes} minutes spoken.
- Cover who this person was and when they lived, one idea or passage from the source below in some depth, why it still matters, and one thing a listener could try or think about this week.
{common}
SOURCE
{source}
"""


def post(model, body, key, tries=6):
    data = json.dumps(body).encode()
    for n in range(tries):
        req = urllib.request.Request(API % model, data, {'Content-Type': 'application/json', 'x-goog-api-key': key})
        try:
            return json.load(urllib.request.urlopen(req, timeout=300))
        except urllib.error.HTTPError as e:
            msg = e.read().decode('utf8', 'replace')
            if e.code in (429, 500, 503) and n < tries - 1:
                m = re.search(r'retry in ([\d.]+)s', msg)
                wait = float(m.group(1)) + 2 if m else 30 * (n + 1)
                print('  %s %s, waiting %ds' % (model, e.code, wait), file=sys.stderr)
                time.sleep(min(wait, 120))
                continue
            raise RuntimeError('%s %s: %s' % (model, e.code, msg[:400]))


def write_script(key, a, source, kind, work, label, minutes):
    real = {5: 780, 8: 1120, 10: 1400}[minutes]
    target = int(real * 2.2)   # the model writes less than half of what it is asked for
    prompt = (PROMPT_WRITING if kind == 'writing' and work else PROMPT_STORY).format(
        name=a['name'], yrs=a['yrs'], source=source, work=work, label=label, target='{:,}'.format(target), minutes=minutes, common=COMMON)
    body = {'contents': [{'parts': [{'text': prompt}]}],
            'generationConfig': {'temperature': 0.8, 'responseMimeType': 'application/json', 'responseSchema': {
                'type': 'OBJECT', 'required': ['title', 'description', 'turns'], 'properties': {
                    'title': {'type': 'STRING'}, 'description': {'type': 'STRING'},
                    'turns': {'type': 'ARRAY', 'items': {'type': 'OBJECT', 'required': ['speaker', 'text'], 'properties': {
                        'speaker': {'type': 'STRING', 'enum': list(HOSTS)}, 'text': {'type': 'STRING'}}}}}}}}
    best = None
    for attempt in range(3):
        try:
            r = post(TEXT_MODEL, body, key, tries=4 if best is None else 2)
            j = json.loads(r['candidates'][0]['content']['parts'][0]['text'])
        except Exception as e:
            if best is not None:        # Google is busy; settle for the best script already in hand
                print('  script try %d failed (%s); using the best so far' % (attempt + 1, str(e)[:80]))
                break
            raise
        j['turns'] = [t for t in j['turns'] if t['text'].strip()]
        n = words(' '.join(t['text'] for t in j['turns']))
        print('  script try %d: %d words (aiming for %d)' % (attempt + 1, n, real))
        if best is None or n > best[0]:
            best = (n, j)
        if n >= real * 0.8:
            break
    if best[0] < 500:
        raise RuntimeError('script came back too short')
    return best[1]


def mock_script(a, source):
    sent = re.split(r'(?<=[.!?])\s+', re.sub(r'\s+', ' ', source))
    turns = [{'speaker': 'Hannah' if i % 2 == 0 else 'Eli', 'text': s} for i, s in enumerate(sent[:40])]
    return {'title': 'A test episode about ' + a['short'], 'description': 'Placeholder text made without the API. ' + a['bio'][:90], 'turns': turns}


def chunks(turns, limit=380):
    cur, n = [], 0
    for t in turns:
        w = words(t['text'])
        if cur and n + w > limit:
            yield cur
            cur, n = [], 0
        cur.append(t)
        n += w
    if cur:
        yield cur


def voice(key, turns, model):
    text = 'Read this as a relaxed, warm conversation between two friends who like church history. Do not read the names aloud.\n\n' + '\n'.join('%s: %s' % (t['speaker'], t['text']) for t in turns)
    body = {'contents': [{'parts': [{'text': text}]}], 'generationConfig': {
        'responseModalities': ['AUDIO'], 'speechConfig': {'multiSpeakerVoiceConfig': {'speakerVoiceConfigs': [
            {'speaker': s, 'voiceConfig': {'prebuiltVoiceConfig': {'voiceName': v}}} for s, v in HOSTS.items()]}}}}
    r = post(model, body, key)
    part = r['candidates'][0]['content']['parts'][0]['inlineData']
    raw = base64.b64decode(part['data'])
    return raw[44:] if raw[:4] == b'RIFF' else raw      # 24 kHz, mono, 16-bit PCM


def silence(sec):
    return b'\x00\x00' * int(24000 * sec)


def encode(pcm, path):
    wav = path + '.wav'
    with wave.open(wav, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(pcm)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', wav, '-ac', '1', '-b:a', '48k', '-af', 'loudnorm=I=-18:TP=-2', path], check=True)
    os.remove(wav)
    return len(pcm) / 2 / 24000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--site', default=os.environ.get('EPISTLE_SITE') or 'https://epistleapp.netlify.app')
    ap.add_argument('--out', default='out')
    ap.add_argument('--mock', action='store_true')
    ap.add_argument('--author')
    ap.add_argument('--date')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--kind', choices=['writing', 'story'])
    ap.add_argument('--minutes', choices=['5', '8', '10'])
    o = ap.parse_args()
    key = os.environ.get('GEMINI_API_KEY', '').strip()
    if not key and not o.mock:
        sys.exit('Set GEMINI_API_KEY (see README).')
    os.makedirs(o.out, exist_ok=True)
    today = o.date or dt.datetime.now(zoneinfo.ZoneInfo('America/New_York')).strftime('%Y-%m-%d')
    fp = os.path.join(o.out, 'episodes.json')
    feed = json.load(open(fp)) if os.path.exists(fp) else {'episodes': [], 'done': []}
    if any(e['id'] == today for e in feed['episodes']) and not o.force:
        print('Already have', today); return
    people, by, qs, series = load_catalogue(o.site)
    rng = random.Random(today)
    handle = o.author or pick_author(people, feed['done'], rng)
    a = people[handle]
    print('Author:', a['name'])
    kind = o.kind or ('story' if rng.random() < 0.15 or handle not in by else 'writing')
    minutes = int(o.minutes) if o.minutes else rng.choice([5, 8, 8, 10, 10])
    source, work, label = gather(o.site, handle, a, by, qs, series, rng, kind)
    if not work:
        kind = 'story'
    used = (work + ((' · ' + label) if label else '')) if work else None
    print('Kind: %s, aiming for %d minutes%s' % (kind, minutes, ', work: ' + work if work else ''))
    sc = mock_script(a, source) if o.mock else write_script(key, a, source, kind, work, label, minutes)
    print('Script: %d words, "%s"' % (words(' '.join(t['text'] for t in sc['turns'])), sc['title']))
    pcm = b''
    for i, grp in enumerate(chunks(sc['turns'])):
        if o.mock:
            piece = silence(words(' '.join(t['text'] for t in grp)) / 2.6)
        else:
            err = None
            for m in TTS_MODELS:
                try:
                    piece = voice(key, grp, m); err = None; break
                except Exception as e:
                    err = e; print('  voice failed on', m, str(e)[:160], file=sys.stderr)
            if err:
                raise err
            time.sleep(8)
        pcm += piece + silence(0.45)
        print('  chunk', i + 1, 'done')
    fn = today + '.mp3'
    secs = encode(pcm, os.path.join(o.out, fn))
    ep = {'id': today, 'date': today, 'a': handle, 'author': a['name'], 'title': sc['title'].strip(), 'blurb': sc['description'].strip(),
          'kind': kind, 'work': work, 'passage': label, 'file': fn, 'dur': round(secs), 'bytes': os.path.getsize(os.path.join(o.out, fn)), 'from': used}
    feed['episodes'] = [e for e in feed['episodes'] if e['id'] != today]
    feed['episodes'].insert(0, ep)
    feed['episodes'].sort(key=lambda e: e['date'], reverse=True)
    cutoff = (dt.date.fromisoformat(today) - dt.timedelta(days=KEEP_DAYS - 1)).isoformat()
    for e in [e for e in feed['episodes'] if e['date'] < cutoff]:
        try: os.remove(os.path.join(o.out, e['file']))
        except OSError: pass
    feed['episodes'] = [e for e in feed['episodes'] if e['date'] >= cutoff]
    if handle not in feed['done']:
        feed['done'].append(handle)
    feed['updated'] = today
    json.dump(feed, open(fp, 'w'), indent=1)
    print('Wrote', fn, '%d s, %.1f MB' % (secs, ep['bytes'] / 1e6))


if __name__ == '__main__':
    main()
