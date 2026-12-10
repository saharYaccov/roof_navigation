# sonexaII — Roof Navigation

סימולטור ניווט תלת־ממדי וסביבת למידת חיזוקים. הפרויקט כולל חמש מפות, משחק, שחזור מסלולים, אימון והשוואת מודלים.

![sonexaII navigating the multi-floor building](sonexII_preview.gif)

## הפעלה ב-macOS / Linux

נדרשים Python 3.10 ומעלה ו־Git.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py --open-browser
```

אפשר גם ללחוץ פעמיים על `Start_sonexII.command` ב־macOS. השאירו את המסוף פתוח בזמן השימוש ולחצו `Ctrl+C` כדי לעצור.

## הפעלה ב-Windows

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py --open-browser
```

## אימון ושמירת נתונים

בחרו **אימון בזמן אמת** בממשק. לאימון מהמסוף:

```bash
python train_policies.py --seed 7 --steps 80000
```

לאימון מקובץ ההגדרות המצורף:

```bash
python auto_train.py --all-models auto_train.json
```

תוצאות אימון, יומנים והיסטוריית המשחק נשמרים מקומית ונוצרים בעת הצורך תחת `auto_runs/`, `experiment_history/` וקובץ SQLite. הם אינם חלק מהגרסה הנקייה. קובצי המדיניות המצורפים מאפשרים לפתוח את ההדגמה מיד, בלי להעלות את יומני האימון והמודלים הזמניים.

## מבנה

- `app.py` — ממשק Gradio.
- `building.py`, `missions.py`, `navigation.py` — מפות, משחק ומשימות.
- `rl_agent.py`, `auto_train.py`, `train_policies.py` — מודלים ואימון.
- `course_policies.json`, `cube_policies.json` וקובצי המדיניות האחרים — מדיניות לדוגמה.
- `tests/` — בדיקות הפרויקט.
- `docs/EXPERIMENTS_HE.md` — תיעוד ניסויים בעברית.

מידע נוסף על המשחק והאלגוריתמים נמצא ב־`implementation_he.txt`, `implementation_en.txt` ובתיעוד שבתיקיית `docs/`.
