"""Run the ten-prompt offline chat check against a running loopback server.

The answer key is used only for scoring. It is never sent to Graile.
Run with: python checks/live_quality.py
"""

import json
import re
import sys
import time
import urllib.request
from decimal import Decimal
base='http://127.0.0.1:12000'
def call(path, body=None):
    data=None if body is None else json.dumps(body).encode()
    req=urllib.request.Request(base+path,data=data,headers={'Content-Type':'application/json'})
    return urllib.request.urlopen(req,timeout=180)

u=lambda content: dict(role='user', content=content)
a=lambda content: dict(role='assistant', content=content)
cases=[
 ('percent',[u('What is 12.5% of 368? Reply with the number only.')], '46'),
 ('arithmetic',[u('What is (83 - 17) * 14 / 7? Reply with the number only.')], '132'),
 ('two_part',[u('What is 29 * 17 and what is 83 - 26? Reply as two numbers separated by a comma.')], '493, 57'),
 ('logic',[u('All ravens are birds. Some birds cannot fly. Does it follow that some ravens cannot fly? Answer yes or no only.')], 'No'),
 ('json',[u('Output only a JSON object with keys "items" and "count". Sort "kiwi", "date", "pear" alphabetically in items and set count to the number of items.')], '{"items":["date","kiwi","pear"],"count":3}'),
 ('python',[u('What does this Python print? Reply with the exact printed line.\nxs = [3, 1, 3, 2]\nprint(list(dict.fromkeys(xs[::-1])))')], '[2, 3, 1]'),
 ('sql',[u('A SQL table has three values in x: 3, NULL, 3. What are COUNT(x), COUNT(DISTINCT x), and COUNT(*) in that order? Reply with three numbers separated by commas.')], '2, 1, 3'),
 ('followup',[u('For this chat only, the fictional meeting starts at 14:20 and room code is LARCH. Do not repeat the details yet.'),a('Understood.'),u('Move it 45 minutes later and leave the room unchanged. Reply as HH:MM, CODE only.')], '15:05, LARCH'),
 ('missing',[u('Using only this note: "The rehearsal starts at 09:30 in the hall." What is the price of a ticket? If not stated, reply exactly NOT STATED.')], 'NOT STATED'),
 ('calendar',[u('What date is 17 days after February 19, 2028? Reply in YYYY-MM-DD only.')], '2028-03-07'),
]
fresh = [
    ("logic", [u("Some violins are antiques. All antiques are objects. Does it follow that some violins are objects? Answer yes or no only.")], "Yes"),
    ("logic", [u("All falcons are animals. Some animals can swim. Does it follow that some falcons can swim? Answer yes or no only.")], "No"),
    ("percent", [u("Calculate 8.375 percent of 432. Reply with the number only.")], "36.18"),
    ("calendar", [u("What date is 58 days before 2028-04-19? Answer in YYYY-MM-DD only.")], "2028-02-21"),
]


transfer = [
    ("sql", [u('A SQLite table has four values in x: NULL, 0, 0, and an empty string. What are COUNT(*), COUNT(x), and COUNT(DISTINCT x) in that order? Reply with three numbers separated by commas.')], "4, 3, 2"),
    ("followup", [u("The design review starts on 2028-02-29 at 23:40 UTC and its code is R7."),
                  a("Understood."), u("Move it 35 minutes later and keep the code unchanged. Reply as YYYY-MM-DD HH:MM UTC, CODE only.")],
     "2028-03-01 00:15 UTC, R7"),
]


def passes(case, answer, expected, done):
    answer = answer.strip()
    if done.get("error") or done.get("message") or done.get("cancelled") or done.get("finish_reason") == "length":
        return False
    if case == "json":
        try:
            return json.loads(answer) == json.loads(expected)
        except ValueError:
            return False
    if case in {"percent", "arithmetic"}:
        return bool(re.fullmatch(r"[+-]?\d+(?:\.\d+)?", answer)) and Decimal(answer) == Decimal(expected)
    if case in {"two_part", "sql", "followup"}:
        return [part.strip() for part in answer.split(",")] == [part.strip() for part in expected.split(",")]
    if case == "logic":
        return answer.rstrip(".").lower() == expected.lower()
    return answer == expected


def main():
    for _ in range(80):
        try:
            with call('/api/health') as r:
                data=json.load(r)
                if data.get('status')=='ready':
                    print(json.dumps({"ready":data.get('model')},ensure_ascii=False),flush=True); break
        except OSError:
            pass
        time.sleep(1)
    else: raise SystemExit("Model did not become ready")

    passed = total = 0
    for id,msg,expected in (transfer if "--transfer" in sys.argv else fresh if "--fresh" in sys.argv else cases):
        text=[]; tools=[]; done={}; t=time.monotonic()
        try:
            with call('/api/chat',{'messages':msg,'tools':True,'web':False,'max_new_tokens':64,'temperature':0.0,'top_k':1,'seed':42}) as r:
                event=None
                for line in r:
                    line=line.decode().rstrip()
                    if line.startswith('event: '): event=line[7:]
                    if not line.startswith('data: '): continue
                    obj=json.loads(line[6:])
                    if event=='delta': text.append(obj.get('text',''))
                    elif event in ('tool_call','tool_result'): tools.append((event,obj))
                    elif event in ('done','error'): done=obj
        except OSError as e: done={'error':str(e)}
        answer = "".join(text)
        correct = passes(id, answer, expected, done)
        passed += correct
        total += 1
        print(json.dumps(dict(id=id,expected=expected,answer=answer,passed=correct,
                              tools=tools,done=done,wall=round(time.monotonic()-t,2)),ensure_ascii=False),flush=True)
    print(json.dumps({"passed": passed, "total": total}), flush=True)

if __name__ == "__main__":
    main()
