#!/usr/bin/env python3
"""End-to-end test of felix_gateway.py against a fake llama-server (no model needed).
python3 tools/harness/test_gateway.py   (needs aiohttp; starts both servers on 127.0.0.1:19981/19982)"""
import asyncio, json, os, subprocess, sys, tempfile, time
import aiohttp
from aiohttp import web

HERE = os.path.dirname(os.path.abspath(__file__))
UP, GW = 19981, 19982
LOG = []


async def fake_chat(req):
    b = await req.json(); LOG.append(b); M = b['messages']
    first = str(M[0].get('content'))
    usage = {'prompt_tokens': len(json.dumps(M)) // 3, 'completion_tokens': 5}
    def reply(msg):
        return web.json_response({'id': 'x', 'object': 'chat.completion', 'choices': [{'index': 0, 'message': msg, 'finish_reason': 'tool_calls' if msg.get('tool_calls') else 'stop'}], 'usage': usage})
    if 'You maintain the running memory' in first:
        return reply({'role': 'assistant', 'content': 'SUMMARY: archived %d chars of work; secret lives in config/settings.py' % len(first)})
    last = str(M[-1].get('content'))
    tools = [t['function']['name'] for t in b.get('tools') or []]
    if M[-1].get('role') == 'tool' and 'secret_token_xyz is defined' in last:      # archive tool result came back
        hit = [l for l in last.split('\n') if 'secret_token_xyz is defined' in l]
        return reply({'role': 'assistant', 'content': 'FOUND: ' + hit[0]})
    if 'RECALL' in last and 'archive_search' in tools:
        return reply({'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'c_arch', 'type': 'function', 'function': {'name': 'archive_search', 'arguments': json.dumps({'query': 'secret_token_xyz'})}}]})
    if 'LOOPME' in last:
        prev = [m for m in M if m.get('role') == 'assistant'][-1]['tool_calls'][0]['function']['arguments']
        args = prev if float(b.get('temperature') or 0.6) < 1.0 else json.dumps({'command': 'cat go.mod'})
        return reply({'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'c_l', 'type': 'function', 'function': {'name': 'bash', 'arguments': args}}]})
    return reply({'role': 'assistant', 'content': 'done', 'reasoning_content': 'thinking...'})


def convo(n, extra_last=None):
    M = [{'role': 'system', 'content': 'You are Hermes.'}, {'role': 'user', 'content': 'TASK: fix the config loader.'}]
    for i in range(n):
        M.append({'role': 'assistant', 'content': '', 'tool_calls': [{'id': f'c{i}', 'type': 'function', 'function': {'name': 'bash', 'arguments': json.dumps({'command': f'cat part{i}.py'})}}]})
        out = f'# part {i}\n' + ('x = compute_value(%d)\n' % i) * 12
        if i == 5:
            out += 'NOTE: secret_token_xyz is defined in config/settings.py line 42\n'
        M.append({'role': 'tool', 'tool_call_id': f'c{i}', 'content': out})
    if extra_last:
        M.append({'role': 'user', 'content': extra_last})
    return M


TOOLS = [{'type': 'function', 'function': {'name': 'bash', 'description': 'run', 'parameters': {'type': 'object', 'properties': {'command': {'type': 'string'}}}}}]


async def main():
    app = web.Application(client_max_size=64 * 1024 ** 2); app.router.add_post('/v1/chat/completions', fake_chat)
    runner = web.AppRunner(app); await runner.setup(); await web.TCPSite(runner, '127.0.0.1', UP).start()
    db = tempfile.mktemp(suffix='.db')
    gw = subprocess.Popen([sys.executable, os.path.join(HERE, 'felix_gateway.py'), '--listen', str(GW), '--upstream', f'http://127.0.0.1:{UP}',
                           '--real-ctx', '3000', '--reserve', '500', '--db', db, '--heartbeat', '0.2'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    ok = True
    def check(name, cond, info=''):
        nonlocal ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info if not cond else '')
    try:
        async with aiohttp.ClientSession() as s:
            for _ in range(50):
                try:
                    async with s.get(f'http://127.0.0.1:{GW}/v1/models') as r:
                        mdl = await r.json(); break
                except Exception:
                    await asyncio.sleep(0.2)
            check('models advertises big context', mdl['data'][0]['context_length'] == 1048576)
            post = lambda body: s.post(f'http://127.0.0.1:{GW}/v1/chat/completions', json=body)
            # 1) small conversation: untouched
            async with post({'messages': convo(2), 'tools': TOOLS}) as r:
                await r.json()
            check('small convo forwarded byte-identical', LOG[-1]['messages'] == convo(2))
            # 2) long conversation -> eviction + summary + archive tool
            n0 = len(LOG)
            async with post({'messages': convo(40), 'tools': TOOLS}) as r:
                d = await r.json()
            main = [b for b in LOG[n0:] if 'You maintain the running memory' not in str(b['messages'][0].get('content'))][-1]
            summ = [b for b in LOG[n0:] if 'You maintain the running memory' in str(b['messages'][0].get('content'))]
            check('summary call made', len(summ) == 1)
            check('prompt shrank', len(main['messages']) < len(convo(40)), f"{len(main['messages'])} msgs")
            check('summary in system prompt', 'SUMMARY:' in main['messages'][0]['content'])
            check('task message pinned', main['messages'][1]['content'] == 'TASK: fix the config loader.')
            check('archive tool offered', 'archive_search' in [t['function']['name'] for t in main['tools']])
            check('no orphan tool result after head', main['messages'][2]['role'] != 'tool')
            check('reply passed back', d['choices'][0]['message']['content'] == 'done')
            # 3) one more step -> no new eviction, identical prefix (prompt cache stays valid)
            c41 = convo(41)
            n1 = len(LOG)
            async with post({'messages': c41, 'tools': TOOLS}) as r:
                await r.json()
            main2 = LOG[-1]
            check('no re-eviction on +1 step', len(LOG) - n1 == 1)
            k = len(main['messages']) - 1                    # last message of the previous prompt carried recall text
            check('prefix byte-stable', json.dumps(main2['messages'][:k]) == json.dumps(main['messages'][:k]))
            # 4) recall of an evicted detail via archive_search (function chaining inside the gateway)
            async with post({'messages': convo(41, 'RECALL where is secret_token_xyz defined?'), 'tools': TOOLS}) as r:
                d = await r.json()
            msg = d['choices'][0]['message']
            check('archive_search executed internally', 'FOUND:' in (msg.get('content') or '') and 'settings.py' in msg['content'], msg)
            check('archive tool hidden from client', not msg.get('tool_calls'))
            # 5) anti-loop: last two calls identical -> resampled to a different call
            L = convo(1); L[1] = {'role': 'user', 'content': 'TASK: loop test (separate conversation)'}
            for i in range(2):
                L += [{'role': 'assistant', 'content': '', 'tool_calls': [{'id': f'l{i}', 'type': 'function', 'function': {'name': 'bash', 'arguments': json.dumps({'command': 'go mod list'})}}]},
                      {'role': 'tool', 'tool_call_id': f'l{i}', 'content': 'LOOPME'}]
            async with post({'messages': L, 'tools': TOOLS}) as r:
                d = await r.json()
            a = d['choices'][0]['message']['tool_calls'][0]['function']['arguments']
            check('antiloop replaced repeated call', 'cat go.mod' in a, a)
            # 6) buffered streaming reassembles to the same reply
            async with post({'messages': L, 'tools': TOOLS, 'stream': True, 'stream_options': {'include_usage': True}}) as r:
                raw = (await r.read()).decode()
            ev = [json.loads(l[6:]) for l in raw.split('\n') if l.startswith('data: {')]
            calls = [c for e in ev for ch in e.get('choices', []) for c in ch['delta'].get('tool_calls', [])]
            check('stream: tool call delta', calls and 'cat go.mod' in calls[0]['function']['arguments'])
            check('stream: finish + usage + DONE', any(ch.get('finish_reason') for e in ev for ch in e.get('choices', [])) and any('usage' in e for e in ev) and raw.rstrip().endswith('data: [DONE]'))
            # 8) client dropped the model's reasoning from history (most OpenAI clients do) -> the gateway restores it, so the
            #    hybrid model's prompt cache stays valid; preserve_thinking keeps the prefix stable across user turns
            c = convo(2) + [{'role': 'assistant', 'content': 'done'}, {'role': 'user', 'content': 'and now run the tests?'}]
            async with post({'messages': c, 'tools': TOOLS}) as r:
                await r.json()
            am = [m for m in LOG[-1]['messages'] if m.get('role') == 'assistant']
            check('reasoning restored into dropped history', am[-1].get('reasoning_content') == 'thinking...', am[-1])
            check('other assistant turns untouched', all('reasoning_content' not in m for m in am[:-1]))
            check('preserve_thinking sent upstream', (LOG[-1].get('chat_template_kwargs') or {}).get('preserve_thinking') is True)
            # 7) client rewrote history (e.g. Hermes' own compression) -> archive reset, no stale summary
            rew = convo(40); rew[3]['content'] = 'REWRITTEN'
            rew = rew[:2] + rew[2:][-30:]
            async with post({'messages': rew, 'tools': TOOLS}) as r:
                await r.json()
    finally:
        gw.terminate(); log = gw.communicate(timeout=10)[0]
        await runner.cleanup()
    check('history change detected -> reset', 'history changed under the archive -> reset' in log)
    print('--- gateway log ---\n' + log[-1500:])
    print('ALL PASS' if ok else 'SOME FAILED'); return ok


if __name__ == '__main__':
    sys.exit(0 if asyncio.run(main()) else 1)
