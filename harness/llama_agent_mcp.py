#!/usr/bin/env python3
"""MCP (stdio) bridge: lets Hermes Agent delegate a self-contained coding sub-task to llama-agent.

Hermes  --MCP tools/call-->  this bridge  --HTTP/SSE-->  llama-agent-server  -->  felix-gateway  -->  llama-server

Tool `llama_agent_delegate(task, working_dir, max_iterations)`: opens a llama-agent session rooted at working_dir,
streams the agent's run (bash/read/write/edit/glob/update_plan tools, its own context compaction), answers its
permission requests with a fixed policy, and returns the agent's final answer + a compact step log.

Permission policy (non-yolo sessions; `--policy`):
  safe (default): allow normal tool use inside working_dir; DENY anything llama-agent marks dangerous (rm -rf, sudo,
                  curl|bash, ...), file access outside working_dir, and llama-agent's "repeated identical tool calls"
                  check (denial tells the model to change course - the loop failure seen on DeepSWE).
  yolo:           session runs with llama-agent --yolo semantics (no prompts at all). Only for throwaway sandboxes.
Stdlib only (no MCP SDK needed): newline-delimited JSON-RPC 2.0 on stdin/stdout, logs on stderr.
"""
import argparse, http.client, json, os, re, sys, time, urllib.parse

ap = argparse.ArgumentParser()
ap.add_argument('--agent-url', default=os.environ.get('LLAMA_AGENT_URL', 'http://127.0.0.1:8081'))
ap.add_argument('--policy', choices=['safe', 'yolo'], default='safe')
ap.add_argument('--timeout', type=float, default=3600, help='wall-clock cap per delegated task (s)')
ap.add_argument('--default-max-iterations', type=int, default=60)
o = ap.parse_args()
U = urllib.parse.urlparse(o.agent_url)

TOOL = {
    'name': 'llama_agent_delegate',
    'description': ('Delegate a self-contained coding sub-task to llama-agent, a local coding agent (same Felixitas model) '
                    'with bash/read/write/edit/glob tools that works inside one directory and returns a final report. '
                    'Good for: implementing a function or fix in a repo, running and fixing tests, investigating a codebase '
                    'and summarising findings. Give a complete, specific task description; it does not see this conversation.'),
    'inputSchema': {'type': 'object', 'properties': {
        'task': {'type': 'string', 'description': 'Full instructions, incl. acceptance criteria (e.g. which tests must pass).'},
        'working_dir': {'type': 'string', 'description': 'Absolute path of the directory the agent may work in.'},
        'max_iterations': {'type': 'integer', 'description': f'Agent step budget (default {o.default_max_iterations}).'}},
        'required': ['task', 'working_dir']}}


def err(*a):
    print(*a, file=sys.stderr, flush=True)


def conn():
    C = http.client.HTTPSConnection if U.scheme == 'https' else http.client.HTTPConnection
    return C(U.hostname, U.port or (443 if U.scheme == 'https' else 80), timeout=o.timeout)


def post_json(path, body):
    c = conn(); c.request('POST', path, json.dumps(body), {'Content-Type': 'application/json'})
    r = c.getresponse(); data = r.read(); c.close()
    if r.status >= 300:
        raise RuntimeError(f'llama-agent-server {path} -> HTTP {r.status}: {data[:300]!r}')
    return json.loads(data or b'{}')


def decide(ev, wd):
    """Permission policy -> (allow, reason)."""
    desc = f"{ev.get('description', '')} {ev.get('details', '')}"
    if 'repeated identical' in desc.lower():
        return False, 'repeated identical tool call (loop guard)'
    if 'outside working directory' in desc.lower() or 'outside the working directory' in desc.lower():
        return False, 'outside working_dir'
    if ev.get('dangerous'):
        return False, 'marked dangerous'
    return True, 'ok'


def run_task(a):
    task, wd = a.get('task', '').strip(), os.path.abspath(os.path.expanduser(a.get('working_dir', '')))
    if not task or not os.path.isdir(wd):
        return f'error: need a task and an existing working_dir (got {wd!r})', True
    sess = post_json('/v1/agent/session', {'yolo': o.policy == 'yolo', 'working_dir': wd,
                                           'max_iterations': int(a.get('max_iterations') or o.default_max_iterations)})
    sid = sess.get('session_id')
    c = conn()
    c.request('POST', f'/v1/agent/session/{sid}/chat', json.dumps({'content': task}),
              {'Content-Type': 'application/json', 'Accept': 'text/event-stream'})
    r = c.getresponse()
    if r.status >= 300:
        return f'error: chat HTTP {r.status}: {r.read()[:300]!r}', True
    text, steps, denied, done, t0 = [], [], [], None, time.time()
    event, data = None, []
    while True:
        if time.time() - t0 > o.timeout:
            steps.append('[bridge] wall-clock timeout reached'); break
        line = r.readline()
        if not line:
            break
        line = line.decode('utf-8', 'replace').rstrip('\r\n')
        if line.startswith('event:'):
            event = line[6:].strip(); continue
        if line.startswith('data:'):
            data.append(line[5:].strip()); continue
        if line or not data:
            continue
        try:
            ev = json.loads('\n'.join(data))
        except Exception:
            ev = {}
        data = []
        if event == 'text_delta':
            text.append(ev.get('content', ''))
        elif event == 'tool_start':
            steps.append(f"{ev.get('name')}: {str(ev.get('args'))[:160]}")
        elif event == 'tool_result':
            out = str(ev.get('output', '')).strip().split('\n')
            steps.append(f"  -> {'ok' if ev.get('success') else 'FAIL'} {out[-1][:140] if out and out[-1] else ''}")
        elif event == 'permission_required':
            allow, why = decide(ev, wd)
            if not allow:
                denied.append(f"{ev.get('tool')}: {why} ({str(ev.get('details'))[:120]})")
            try:
                post_json(f"/v1/agent/permission/{ev.get('request_id')}", {'allow': allow, 'scope': 'once'})
            except Exception as e:
                err('permission reply failed:', e)
        elif event == 'compaction_completed':
            steps.append('[agent compacted its context]')
        elif event in ('completed', 'error'):
            done = (event, ev); break
    c.close()
    final = re.sub(r'<tool_call>.*?</tool_call>\s*', '', ''.join(text), flags=re.S).strip() or '(no final message)'   # tool calls are in STEPS
    rep = [f'llama-agent finished: {done[0] if done else "stream ended"} {json.dumps(done[1])[:300] if done else ""}',
           '', 'FINAL ANSWER:', final, '', f'STEPS ({len([s for s in steps if not s.startswith("  ")])} tool calls, last 40 shown):']
    rep += steps[-80:]
    if denied:
        rep += ['', 'DENIED BY POLICY:'] + denied[-20:]
    return '\n'.join(rep), bool(done and done[0] == 'error')


def reply(id_, result=None, error=None):
    m = {'jsonrpc': '2.0', 'id': id_}
    m.update({'error': error} if error else {'result': result})
    sys.stdout.write(json.dumps(m) + '\n'); sys.stdout.flush()


def main():
    err(f'llama-agent MCP bridge -> {o.agent_url} (policy {o.policy})')
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            continue
        mid, meth, p = msg.get('id'), msg.get('method'), msg.get('params') or {}
        if mid is None:                                   # notification (e.g. notifications/initialized)
            continue
        try:
            if meth == 'initialize':
                reply(mid, {'protocolVersion': p.get('protocolVersion', '2025-06-18'), 'capabilities': {'tools': {}},
                            'serverInfo': {'name': 'llama-agent-bridge', 'version': '1.0'}})
            elif meth == 'ping':
                reply(mid, {})
            elif meth == 'tools/list':
                reply(mid, {'tools': [TOOL]})
            elif meth == 'tools/call':
                if p.get('name') != TOOL['name']:
                    reply(mid, error={'code': -32602, 'message': f"unknown tool {p.get('name')}"}); continue
                out, is_err = run_task(p.get('arguments') or {})
                reply(mid, {'content': [{'type': 'text', 'text': out}], 'isError': is_err})
            else:
                reply(mid, error={'code': -32601, 'message': f'method not found: {meth}'})
        except Exception as e:
            reply(mid, {'content': [{'type': 'text', 'text': f'bridge error: {e!r}'}], 'isError': True})


if __name__ == '__main__':
    main()
