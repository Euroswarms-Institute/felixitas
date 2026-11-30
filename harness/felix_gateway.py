#!/usr/bin/env python3
"""felix-gateway: OpenAI-compatible coding-inference gateway in front of llama-server (Felixitas).

  Hermes Agent / any OpenAI client  ->  felix-gateway  ->  llama-server (our llama.cpp fork)

What it adds on top of a plain llama-server endpoint:

1. MemGPT-style virtual context ("infinite" context). The client sees a huge context window (--advertise-ctx). The
   gateway keeps the real prompt inside the model's window (--real-ctx minus --reserve for the reply):
   * main context = system prompt (+ running summary) + pinned head (the task) + a FIFO tail of recent messages;
   * when the prompt passes --high of the budget, a BLOCK of the oldest tail messages is evicted down to --low
     (cut only at step boundaries: a tool result never loses its tool call), written to a per-conversation SQLite
     FTS5 archive ("recall storage"), and folded into a recursive running summary (the model itself writes it;
     extractive digest as fallback);
   * recall: the most relevant archived snippets for the latest message are attached to it automatically (BM25),
     and the model gets an `archive_search` tool that the gateway executes internally (MemGPT function chaining);
     the client never sees that tool.
   Eviction is block-wise so the prompt prefix stays byte-identical between evictions -> llama-server's prompt cache
   keeps hitting (prefill is the slow part on the laptop: experts run on the CPU).
   Note (Letta): the current Letta server (Letta Code App Server) is itself an agent; its OpenAI endpoint drives
   ITS agent and does not pass a client's tools through, so it cannot sit transparently under Hermes. This module
   implements MemGPT's virtual-context mechanism directly at the endpoint instead.

2. Anti-loop (from the 11-29 DeepSWE analysis: the model's dominant agent failure is an identical-step loop).
   If a reply would exactly repeat the previous tool call, the gateway re-asks up to --resample times
   (temperature 1.0+, DRY, fresh seed) and returns the first reply that does something else.

3. Robust transport: replies capped at --default-max-tokens when the client sets no limit (runaway reasoning);
   streaming clients get a buffered SSE stream with heartbeat chunks while the full pipeline runs (--stream
   buffered, default), or a raw pass-through stream (--stream passthrough: virtual context only, no anti-loop).

Run:  python3 felix_gateway.py --upstream http://127.0.0.1:8080 --listen 8090 --real-ctx 65536
Then point Hermes at http://127.0.0.1:8090/v1 (provider: custom). See docs/harness.md.
"""
import argparse, asyncio, collections, hashlib, json, os, random, re, sqlite3, time, uuid
import aiohttp
from aiohttp import web

ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('--listen', type=int, default=8090)
ap.add_argument('--host', default='127.0.0.1')
ap.add_argument('--upstream', default='http://127.0.0.1:8080')
ap.add_argument('--upstream-key', default=os.environ.get('FELIX_UPSTREAM_KEY', ''))
ap.add_argument('--api-key', default=os.environ.get('FELIX_GATEWAY_KEY', ''), help='require this bearer key from clients')
ap.add_argument('--model-name', default='felixitas')
ap.add_argument('--real-ctx', type=int, default=65536, help="the model's real per-slot context (llama-server -c / -np)")
ap.add_argument('--reserve', type=int, default=16384, help='tokens kept free for the reply')
ap.add_argument('--advertise-ctx', type=int, default=1048576, help='context length reported to clients')
ap.add_argument('--high', type=float, default=0.85, help='evict when the prompt passes this share of the budget')
ap.add_argument('--low', type=float, default=0.55, help='... down to this share')
ap.add_argument('--pin-first', type=int, default=1, help='non-system head messages never evicted (the task)')
ap.add_argument('--keep-last', type=int, default=6, help='minimum recent messages never evicted')
ap.add_argument('--recall-k', type=int, default=4)
ap.add_argument('--recall-chars', type=int, default=6000, help='auto-recall budget attached to the latest message')
ap.add_argument('--summary', choices=['llm', 'extractive'], default='llm')
ap.add_argument('--summary-input-chars', type=int, default=30000, help='cap on archived text sent to the summarizer')
ap.add_argument('--no-archive-tool', action='store_true')
ap.add_argument('--antiloop', action=argparse.BooleanOptionalAction, default=True)
ap.add_argument('--resample', type=int, default=3)
ap.add_argument('--error-guard', action=argparse.BooleanOptionalAction, default=True,
                help='after N identical tool errors in a row, annotate the latest tool result with the tool schema')
ap.add_argument('--error-repeat', type=int, default=3)
ap.add_argument('--dry-last-n', type=int, default=0, help='DRY window (0 = --real-ctx); must be >= 0 for llama-server')
ap.add_argument('--default-max-tokens', type=int, default=16384)
ap.add_argument('--reasoning-budget', type=int, default=4096, help='per-step thinking budget (0 = off); the fork then forces the end of reasoning')
ap.add_argument('--reasoning-budget-message', default='\n\nI have thought about this enough; time to act. I will now make exactly one concrete tool call.\n')
ap.add_argument('--stream', choices=['buffered', 'passthrough'], default='buffered')
ap.add_argument('--heartbeat', type=float, default=10)
ap.add_argument('--db', default=os.path.expanduser('~/.felix/gateway.db'))
ap.add_argument('--log-level', choices=['info', 'debug'], default='info')
ap.add_argument('--restore-reasoning', action=argparse.BooleanOptionalAction, default=True,
                help="put the model's own reasoning back into assistant history when the client dropped it: Qwen3.6 is a "
                     "hybrid Gated-DeltaNet model whose recurrent state cannot roll back, so a changed prefix makes "
                     "llama-server re-process the whole prompt every turn (llama.cpp #22384: 12k tokens -> ~50)")
ap.add_argument('--preserve-thinking', action=argparse.BooleanOptionalAction, default=True,
                help='chat_template_kwargs.preserve_thinking=true: keep the reasoning of ALL past turns, so the prompt '
                     'prefix stays identical across user turns too (cache reuse instead of re-prefill)')
o = ap.parse_args()
BUDGET = o.real_ctx - o.reserve
DRY_N = o.dry_last_n or o.real_ctx
ARCHIVE_TOOL = 'archive_search'
HOP = {'host', 'content-length', 'transfer-encoding', 'connection', 'keep-alive', 'accept-encoding', 'authorization'}
S = {'cpt': 3.0, 'stats': {'requests': 0, 'evictions': 0, 'recalls': 0, 'archive_calls': 0, 'resampled': 0, 'stuck': 0}}


def log(*a):
    print(time.strftime('%T'), *a, flush=True)


# ---------------------------------------------------------------- storage (state + FTS5 recall archive)
os.makedirs(os.path.dirname(o.db) or '.', exist_ok=True)
DB = sqlite3.connect(o.db, check_same_thread=False)
DB.executescript('''
CREATE TABLE IF NOT EXISTS conv(key TEXT PRIMARY KEY, boundary INTEGER, fp TEXT, summary TEXT, updated REAL);
CREATE VIRTUAL TABLE IF NOT EXISTS archive USING fts5(conv UNINDEXED, idx UNINDEXED, role UNINDEXED, text);
''')
LOCKS = {}   # per-conversation locks: a slow summary call must not stall other conversations


def conv_get(key):
    r = DB.execute('SELECT boundary, fp, summary FROM conv WHERE key=?', (key,)).fetchone()
    return {'boundary': r[0], 'fp': r[1], 'summary': r[2]} if r else {'boundary': 0, 'fp': '', 'summary': ''}


def conv_put(key, st):
    DB.execute('INSERT OR REPLACE INTO conv VALUES(?,?,?,?,?)', (key, st['boundary'], st['fp'], st['summary'], time.time()))
    DB.commit()


def conv_reset(key):
    DB.execute('DELETE FROM archive WHERE conv=?', (key,)); DB.execute('DELETE FROM conv WHERE key=?', (key,)); DB.commit()


# ---------------------------------------------------------------- message helpers
def text_of(m, cap=None):
    """Flatten one chat message (content, reasoning, tool calls) to plain text."""
    c = m.get('content')
    if isinstance(c, list):
        c = ''.join(x.get('text', '') for x in c if isinstance(x, dict))
    parts = [str(c or '')]
    for t in m.get('tool_calls') or []:
        f = t.get('function') or {}
        parts.append(f"[call {f.get('name')}] {f.get('arguments')}")
    s = '\n'.join(p for p in parts if p)
    return s if cap is None or len(s) <= cap else s[:cap // 2] + '\n...[clipped]...\n' + s[-cap // 2:]


def est_tokens(obj):
    return int(len(json.dumps(obj, ensure_ascii=False)) / S['cpt']) + 1


def fingerprint(m):
    return hashlib.sha1(json.dumps(m, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def conv_key(msgs):
    head = [m for m in msgs if m.get('role') == 'system'][:1] + [m for m in msgs if m.get('role') == 'user'][:1]
    return hashlib.sha1(json.dumps([text_of(m, 4000) for m in head], ensure_ascii=False).encode()).hexdigest()[:20]


def split_head(msgs):
    """head = leading system message(s) + first --pin-first non-system messages; rest = evictable tail."""
    i = 0
    while i < len(msgs) and msgs[i].get('role') == 'system':
        i += 1
    j, pinned = i, 0
    while j < len(msgs) and pinned < o.pin_first:
        j += 1; pinned += 1
        while j < len(msgs) and msgs[j].get('role') == 'tool':   # never split a call from its results
            j += 1
    return msgs[:i], msgs[i:j], msgs[j:]


def safe_cut(tail, i):
    """Smallest cut index >= i where tail[cut] starts a step (user or assistant message, never a tool result)."""
    while i < len(tail) and tail[i].get('role') == 'tool':
        i += 1
    return i


REASON = collections.OrderedDict()   # assistant-message signature -> the reasoning the model produced for it


def asig(m):
    """signature of an assistant message as a client echoes it back (content + normalized tool calls)"""
    tc = []
    for t in m.get('tool_calls') or []:
        f = t.get('function') or {}
        a = f.get('arguments')
        try:
            a = json.dumps(json.loads(a) if isinstance(a, str) else a, sort_keys=True)
        except Exception:
            a = str(a)
        tc.append([f.get('name'), a])
    return hashlib.sha1(json.dumps([text_of({'content': m.get('content')}).strip(), tc]).encode()).hexdigest()


def remember_reasoning(m):
    r = m.get('reasoning_content')
    if o.restore_reasoning and r:
        k = asig(m); REASON[k] = r; REASON.move_to_end(k)
        while len(REASON) > 20000:
            REASON.popitem(last=False)


def restore_reasoning(msgs):
    if not o.restore_reasoning:
        return msgs
    out, n = [], 0
    for m in msgs:
        if m.get('role') == 'assistant' and not m.get('reasoning_content'):
            r = m.get('reasoning') if isinstance(m.get('reasoning'), str) else None   # OpenRouter-style field name
            r = r or REASON.get(asig(m))
            if r:
                m = dict(m, reasoning_content=r); m.pop('reasoning', None); n += 1
        out.append(m)
    if n:
        S['stats']['reasoning_restored'] = S['stats'].get('reasoning_restored', 0) + n
    return out


def sig(m):
    tc = m.get('tool_calls') or []
    return json.dumps([[(t.get('function') or {}).get('name'), (t.get('function') or {}).get('arguments')] for t in tc]) if tc else None


# ---------------------------------------------------------------- upstream
ERR_RE = re.compile(r"(error|exception|traceback|unknown tool|not found|no such|missing \d+ required|unexpected keyword|"
                    r"invalid|did you mean|is not defined|cannot import|no module named|permission denied)", re.I)


def err_sig(text):
    """normalized signature of the error line in a tool result (None = not an error)"""
    for line in (text or '').splitlines()[::-1]:
        if ERR_RE.search(line):
            return re.sub(r"0x[0-9a-f]+|\d+", "#", line.strip())[:160]
    return None


def error_guard(msgs, tools):
    """Real-world failure (11-29 report): the model sent the same malformed call ~10x and kept calling an invented
    tool after 'Unknown tool'. After --error-repeat tool results in a row with the same error signature, append a note
    to the LATEST tool result (environment feedback, not a user instruction) with that tool's schema."""
    if not o.error_guard:
        return msgs
    names = {}
    for m in msgs:
        for t in (m.get('tool_calls') or []) if m.get('role') == 'assistant' else []:
            names[t.get('id')] = (t.get('function') or {}).get('name')
    streak = []
    for i in range(len(msgs) - 1, -1, -1):
        m = msgs[i]
        if m.get('role') == 'tool':
            sg = err_sig(text_of(m))
            if sg is None:
                break
            streak.append((i, names.get(m.get('tool_call_id')), sg))
            if len(streak) >= o.error_repeat:
                break
        elif m.get('role') != 'assistant':
            break
    if len(streak) < o.error_repeat or len({(n, sg) for _, n, sg in streak}) != 1:
        return msgs
    i, name, sg = streak[0]
    schema = next((t.get('function') for t in tools or [] if (t.get('function') or {}).get('name') == name), None)
    avail = [(t.get('function') or {}).get('name') for t in tools or []]
    if schema is None:
        note = (f"[felix-gateway] The last {o.error_repeat} calls failed the same way ({sg}). Tool `{name}` is not one of "
                f"the available tools: {', '.join(n for n in avail if n)}. Do not call it again.")
    else:
        note = (f"[felix-gateway] The last {o.error_repeat} calls to `{name}` failed with the same error ({sg}). "
                f"Repeating the call will fail again. Its schema is: {json.dumps(schema.get('parameters') or {}, ensure_ascii=False)[:3000]} "
                f"- change the shape of the arguments to match it exactly, or take a different approach.")
    S['stats']['error_guard'] = S['stats'].get('error_guard', 0) + 1
    log(f'error guard: {name} x{o.error_repeat} ({sg[:60]})')
    out = list(msgs)
    out[i] = dict(msgs[i], content=(text_of(msgs[i]) + "\n\n" + note))
    return out


async def upstream(path, body, timeout=None):
    h = {'Content-Type': 'application/json'}
    if o.upstream_key:
        h['Authorization'] = 'Bearer ' + o.upstream_key
    for att in range(200):                       # upstream restarting -> wait up to ~10 min
        try:
            async with S['http'].post(o.upstream + path, json=body, headers=h) as r:
                data = await r.read()
                return r.status, data
        except aiohttp.ClientConnectorError:
            await asyncio.sleep(3)
    return 502, b'{"error":{"message":"felix-gateway: upstream unavailable"}}'


def first_msg(data):
    try:
        return json.loads(data)['choices'][0]['message']
    except Exception:
        return None


# ---------------------------------------------------------------- memory manager
SUMMARY_PROMPT = """You maintain the running memory of a coding agent whose oldest messages were just archived.
Rewrite the running summary so the agent can continue the task WITHOUT the archived messages. Keep, concretely:
the task goal; files read or modified (paths) and what changed; key findings, errors and their causes; commands that
worked; decisions made and why; the current plan and open TODOs. Use exact identifiers, paths and line numbers.
At most 450 words, bullet points, no preamble.

PREVIOUS SUMMARY:
{prev}

NEWLY ARCHIVED MESSAGES:
{new}"""


def extractive_digest(msgs):
    out = []
    for m in msgs:
        r = m.get('role')
        if r == 'user':
            out.append('- user: ' + text_of(m, 300).replace('\n', ' '))
        elif r == 'assistant':
            for t in m.get('tool_calls') or []:
                f = t.get('function') or {}
                out.append(f"- step {f.get('name')}: {str(f.get('arguments'))[:200]}")
            if m.get('content'):
                out.append('- note: ' + text_of({'content': m['content']}, 200).replace('\n', ' '))
        elif r == 'tool':
            first = text_of(m, 400).strip().split('\n')
            out.append('  -> ' + (first[0][:160] if first and first[0] else '(empty output)'))
    return '\n'.join(out[-120:])


async def summarize(prev, msgs):
    new = '\n\n'.join(f"[{m.get('role')}] {text_of(m, 2500)}" for m in msgs)
    if len(new) > o.summary_input_chars:
        new = new[:o.summary_input_chars // 3] + '\n...\n' + new[-2 * o.summary_input_chars // 3:]
    if o.summary == 'llm':
        st, data = await upstream('/v1/chat/completions', {
            'messages': [{'role': 'user', 'content': SUMMARY_PROMPT.format(prev=prev or '(none)', new=new)}],
            'max_tokens': 1200, 'temperature': 0.2, 'chat_template_kwargs': {'enable_thinking': False}})
        m = first_msg(data) if st == 200 else None
        s = (m or {}).get('content') or ''
        if len(s.strip()) > 40:
            return s.strip()
        log('summary LLM call failed (status', st, ') -> extractive digest')
    return ((prev + '\n') if prev else '') + extractive_digest(msgs)


def archive_rows(key, base, msgs):
    rows = []
    for k, m in enumerate(msgs):
        t = text_of(m)
        for c in range(0, max(1, len(t)), 3000):            # long tool outputs -> several searchable chunks
            rows.append((key, base + k, m.get('role'), t[c:c + 3000]))
    DB.executemany('INSERT INTO archive VALUES(?,?,?,?)', rows); DB.commit()


def fts_query(text):
    words = re.findall(r'[A-Za-z_][A-Za-z0-9_]{2,}', text)
    seen, out = set(), []
    for w in sorted(set(words), key=lambda w: (-len(w), w)):
        lw = w.lower()
        if lw in seen or lw in STOP:
            continue
        seen.add(lw); out.append(f'"{w}"')
        if len(out) >= 16:
            break
    return ' OR '.join(out)


STOP = set('the and for with that this from have not but are was you your can will all any let now then than into '
           'what when which there their they them out use using used need file files line lines true false none null '
           'self return import def class print error output command content'.split())


def search(key, query_text, k, chars):
    q = fts_query(query_text)
    if not q:
        return []
    try:
        rows = DB.execute('SELECT idx, role, text FROM archive WHERE conv=? AND archive MATCH ? ORDER BY bm25(archive) LIMIT ?',
                          (key, q, k)).fetchall()
    except sqlite3.OperationalError:
        return []
    out, used = [], 0
    for idx, role, t in rows:
        t = t[:max(200, min(1500, chars - used))]
        used += len(t)
        out.append(f'[archived #{idx} {role}] {t}')
        if used >= chars:
            break
    return out


ARCHIVE_TOOL_DEF = {'type': 'function', 'function': {
    'name': ARCHIVE_TOOL,
    'description': 'Search the archive of your own earlier messages and tool outputs from this task (they were moved out '
                   'of your context window by the memory manager). Use it to recover exact details: file contents you '
                   'read, command outputs, errors, decisions. Returns the best-matching archived snippets.',
    'parameters': {'type': 'object', 'properties': {
        'query': {'type': 'string', 'description': 'keywords: identifiers, file paths, error text'},
        'k': {'type': 'integer', 'description': 'number of snippets (default 5)'}}, 'required': ['query']}}}


async def build_context(body):
    """Return (messages for upstream, conv key, archive_active)."""
    msgs = body.get('messages') or []
    key = conv_key(msgs)
    sysm, pinned, tail = split_head(msgs)
    async with LOCKS.setdefault(key, asyncio.Lock()):
        st = conv_get(key)
        b = st['boundary']
        if b and (b > len(tail) or fingerprint(tail[b - 1]) != st['fp']):   # client rewrote/compressed history
            log(f'conv {key[:8]}: history changed under the archive -> reset'); conv_reset(key); st = conv_get(key); b = 0
        tools_tok = est_tokens(body.get('tools') or [])

        def total(bb, summary):
            return est_tokens(sysm) + est_tokens(pinned) + est_tokens(tail[bb:]) + tools_tok + len(summary) // 3 + 200

        if total(b, st['summary']) > o.high * BUDGET:
            nb = b
            limit = max(b, len(tail) - o.keep_last)
            while nb < limit and total(nb, st['summary']) > o.low * BUDGET:
                nb += 1
            nb = safe_cut(tail, nb)
            if nb > limit:                                 # walk back to the last step boundary inside the limit
                nb = limit
                while nb > b and tail[nb].get('role') == 'tool':
                    nb -= 1
            if nb > b:
                ev = tail[b:nb]
                archive_rows(key, b, ev)
                st['summary'] = await summarize(st['summary'], ev)
                st['boundary'], st['fp'] = nb, fingerprint(tail[nb - 1])
                conv_put(key, st)
                S['stats']['evictions'] += 1
                log(f'conv {key[:8]}: evicted {len(ev)} msgs (tail {b}->{nb} of {len(tail)}), '
                    f'est now {total(nb, st["summary"])} / budget {BUDGET}')
                b = nb
    active = b > 0
    if not active:
        return msgs, key, False                            # untouched: byte-identical prompt, cache-friendly
    out_sys = [dict(m) for m in sysm] or [{'role': 'system', 'content': ''}]
    if active:
        note = ('\n\n## Memory manager\nOlder messages of this task were archived to keep your context small. '
                'Running summary of the archived work:\n' + st['summary'] +
                ('' if o.no_archive_tool else f'\nCall `{ARCHIVE_TOOL}` to retrieve exact archived details.'))
        out_sys[0]['content'] = text_of(out_sys[0]) + note
        live = [dict(m) for m in tail[b:]]
        if live and o.recall_k:
            hits = search(key, text_of(live[-1], 4000) + '\n' + (text_of(live[-2], 2000) if len(live) > 1 else ''),
                          o.recall_k, o.recall_chars)
            if hits:
                S['stats']['recalls'] += 1
                live[-1]['content'] = text_of({'content': live[-1].get('content')}) + \
                    '\n\n[memory recall: possibly relevant archived context]\n' + '\n'.join(hits)
        return out_sys + pinned + live, key, active


# ---------------------------------------------------------------- generation pipeline
async def generate(body):
    """Full pipeline for one client request -> (status, response dict | error bytes)."""
    S['stats']['requests'] += 1
    client_msgs = body.get('messages') or []
    up_msgs, key, active = await build_context(body)
    req = {k: v for k, v in body.items() if k not in ('stream', 'stream_options', 'model')}
    req['messages'] = restore_reasoning(error_guard(up_msgs, req.get('tools')))
    if o.preserve_thinking:
        ck = dict(req.get('chat_template_kwargs') or {}); ck.setdefault('preserve_thinking', True); req['chat_template_kwargs'] = ck
    if not (req.get('max_tokens') or req.get('max_completion_tokens')):
        req['max_tokens'] = o.default_max_tokens
    if o.reasoning_budget > 0 and 'reasoning_budget_tokens' not in req and 'thinking_budget_tokens' not in req:
        req['reasoning_budget_tokens'] = o.reasoning_budget
        req['reasoning_budget_message'] = o.reasoning_budget_message
    if active and not o.no_archive_tool:
        req['tools'] = list(req.get('tools') or []) + [ARCHIVE_TOOL_DEF]
    prev = next((sig(m) for m in reversed(client_msgs) if m.get('role') == 'assistant'), None)
    sent_chars = len(json.dumps(up_msgs, ensure_ascii=False)) + len(json.dumps(req.get('tools') or []))
    for hop in range(3):                                   # archive_search function chaining
        st, data = await upstream('/v1/chat/completions', req)
        if st != 200:
            return st, data
        resp = json.loads(data)
        msg = resp['choices'][0]['message']
        if req.get('tools') and resp['choices'][0].get('finish_reason') == 'length' and not msg.get('tool_calls'):
            for k in range(2):                             # length rescue: tight thinking budget until a tool call
                r2 = dict(req, temperature=max(float(req.get('temperature') or 0.6), 1.0), seed=random.randrange(1 << 30),
                          reasoning_budget_tokens=512 if k else 1024, reasoning_budget_message=o.reasoning_budget_message,
                          max_tokens=min(int(req.get('max_tokens') or o.default_max_tokens), 6144),
                          dry_multiplier=0.8, dry_base=1.75, dry_allowed_length=3, dry_penalty_last_n=DRY_N)
                st2, d2 = await upstream('/v1/chat/completions', r2)
                m2 = first_msg(d2) if st2 == 200 else None
                if m2 and m2.get('tool_calls'):
                    resp, msg = json.loads(d2), m2
                    S['stats']['rescued'] = S['stats'].get('rescued', 0) + 1; log(f'length rescue after {k + 1} retry(ies)')
                    break
        pt = (resp.get('usage') or {}).get('prompt_tokens')
        if pt:                                             # calibrate chars-per-token for the estimator
            S['cpt'] = 0.8 * S['cpt'] + 0.2 * max(1.5, min(6.0, sent_chars / pt))
        if o.antiloop and prev and sig(msg) == prev:
            for k in range(o.resample):
                r2 = dict(req, temperature=max(float(req.get('temperature') or 0.6), 1.0) + 0.15 * k, seed=random.randrange(1 << 30),
                          dry_multiplier=0.8, dry_base=1.75, dry_allowed_length=3, dry_penalty_last_n=DRY_N)
                st2, d2 = await upstream('/v1/chat/completions', r2)
                m2 = first_msg(d2) if st2 == 200 else None
                if m2 is not None and sig(m2) != prev:
                    resp, msg = json.loads(d2), m2
                    S['stats']['resampled'] += 1; log(f'antiloop: repeated tool call replaced after {k + 1} resample(s)')
                    break
            else:
                S['stats']['stuck'] += 1; log('antiloop: reply still repeats the previous call')
        calls = msg.get('tool_calls') or []
        mine = [t for t in calls if (t.get('function') or {}).get('name') == ARCHIVE_TOOL]
        if not mine:
            break
        if len(mine) < len(calls):                         # mixed with client tools: hand the client its calls only
            msg['tool_calls'] = [t for t in calls if t not in mine]
            break
        req['messages'] = req['messages'] + [msg] + [
            {'role': 'tool', 'tool_call_id': t.get('id', ''), 'content': archive_call(key, t)} for t in mine]
        S['stats']['archive_calls'] += len(mine)
        if hop == 2:                                       # out of hops: ask for a final answer without the tool
            req['tools'] = [t for t in req.get('tools') or [] if (t.get('function') or {}).get('name') != ARCHIVE_TOOL]
            st, data = await upstream('/v1/chat/completions', req)
            if st != 200:
                return st, data
            resp = json.loads(data); msg = resp['choices'][0]['message']
    if not msg.get('tool_calls'):
        msg.pop('tool_calls', None)
        if resp['choices'][0].get('finish_reason') == 'tool_calls':
            resp['choices'][0]['finish_reason'] = 'stop'
    remember_reasoning(msg)
    resp['model'] = o.model_name
    return 200, resp


def archive_call(key, t):
    try:
        a = json.loads((t.get('function') or {}).get('arguments') or '{}')
    except Exception:
        a = {}
    hits = search(key, str(a.get('query', '')), int(a.get('k') or 5), 8000)
    return '\n\n'.join(hits) if hits else 'No archived snippet matched; try other keywords (identifiers, paths, error text).'


# ---------------------------------------------------------------- HTTP surface
def authorized(req):
    return not o.api_key or req.headers.get('Authorization', '') == 'Bearer ' + o.api_key


def chunk(cid, created, delta, finish=None):
    return {'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': o.model_name,
            'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]}


async def sse(resp, obj):
    await resp.write(b'data: ' + json.dumps(obj, ensure_ascii=False).encode() + b'\n\n')


async def chat(req):
    if not authorized(req):
        return web.json_response({'error': {'message': 'invalid api key'}}, status=401)
    body = await req.json()
    if not body.get('stream'):
        st, r = await generate(body)
        return web.json_response(r) if st == 200 else web.Response(status=st, body=r, content_type='application/json')
    if o.stream == 'passthrough':
        up_msgs, _, _ = await build_context(body)
        b2 = dict(body, messages=up_msgs, model=o.model_name)
        if not (b2.get('max_tokens') or b2.get('max_completion_tokens')):
            b2['max_tokens'] = o.default_max_tokens
        h = {'Content-Type': 'application/json'}
        if o.upstream_key:
            h['Authorization'] = 'Bearer ' + o.upstream_key
        async with S['http'].post(o.upstream + '/v1/chat/completions', json=b2, headers=h) as r:
            resp = web.StreamResponse(status=r.status, headers={'Content-Type': r.headers.get('Content-Type', 'text/event-stream')})
            await resp.prepare(req)
            async for c in r.content.iter_any():
                await resp.write(c)
            await resp.write_eof(); return resp
    # buffered stream: run the full pipeline, heartbeat chunks meanwhile, then emit the reply as SSE deltas
    cid, created = 'chatcmpl-' + uuid.uuid4().hex[:24], int(time.time())
    resp = web.StreamResponse(status=200, headers={'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache'})
    await resp.prepare(req)
    task = asyncio.ensure_future(generate(body))
    try:
        await sse(resp, chunk(cid, created, {'role': 'assistant', 'content': ''}))
        while not task.done():
            done, _ = await asyncio.wait({task}, timeout=o.heartbeat)
            if not done:
                await sse(resp, chunk(cid, created, {}))
    except BaseException:
        task.cancel(); raise
    st, r = task.result()
    if st != 200:
        try:
            err = json.loads(r)
        except Exception:
            err = {'error': {'message': r.decode(errors='replace')[:500]}}
        await sse(resp, err); await resp.write(b'data: [DONE]\n\n'); await resp.write_eof(); return resp
    m, fin = r['choices'][0]['message'], r['choices'][0].get('finish_reason') or 'stop'
    for field in ('reasoning_content', 'content'):
        v = m.get(field) or ''
        for i in range(0, len(v), 400):
            await sse(resp, chunk(cid, created, {field: v[i:i + 400]}))
    for i, t in enumerate(m.get('tool_calls') or []):
        f = t.get('function') or {}
        await sse(resp, chunk(cid, created, {'tool_calls': [{'index': i, 'id': t.get('id') or f'call_{uuid.uuid4().hex[:12]}',
                                                            'type': 'function', 'function': {'name': f.get('name'), 'arguments': f.get('arguments') or ''}}]}))
    await sse(resp, chunk(cid, created, {}, fin))
    if (body.get('stream_options') or {}).get('include_usage'):
        await sse(resp, {'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': o.model_name, 'choices': [], 'usage': r.get('usage')})
    await resp.write(b'data: [DONE]\n\n'); await resp.write_eof()
    return resp


async def models(req):
    m = {'id': o.model_name, 'object': 'model', 'created': int(time.time()), 'owned_by': 'felixitas',
         'context_length': o.advertise_ctx, 'max_context_length': o.advertise_ctx, 'meta': {'n_ctx_train': o.advertise_ctx}}
    return web.json_response({'object': 'list', 'data': [m]})


async def stats(req):
    return web.json_response({**S['stats'], 'chars_per_token': round(S['cpt'], 3), 'budget': BUDGET,
                              'conversations': DB.execute('SELECT count(*) FROM conv').fetchone()[0]})


async def passthrough(req):
    if not authorized(req):
        return web.json_response({'error': {'message': 'invalid api key'}}, status=401)
    h = {k: v for k, v in req.headers.items() if k.lower() not in HOP}
    if o.upstream_key:
        h['Authorization'] = 'Bearer ' + o.upstream_key
    async with S['http'].request(req.method, o.upstream + req.rel_url.path_qs, headers=h, data=await req.read()) as r:
        return web.Response(status=r.status, body=await r.read(), content_type=(r.content_type or 'application/json'))


async def start(app):
    S['http'] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=None),
                                      connector=aiohttp.TCPConnector(limit=0))
    log(f'felix-gateway on {o.host}:{o.listen} -> {o.upstream} | real ctx {o.real_ctx} (budget {BUDGET}), '
        f'advertised {o.advertise_ctx} | antiloop {o.antiloop} | stream {o.stream} | db {o.db}')


async def stop(app):
    await S['http'].close()


app = web.Application(client_max_size=512 * 1024 ** 2)
app.router.add_post('/v1/chat/completions', chat)
app.router.add_get('/v1/models', models)
app.router.add_get('/felix/stats', stats)
app.router.add_route('*', '/{tail:.*}', passthrough)
app.on_startup.append(start); app.on_cleanup.append(stop)
if __name__ == '__main__':
    web.run_app(app, host=o.host, port=o.listen, access_log=None, print=lambda *a: None)
