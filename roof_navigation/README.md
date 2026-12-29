# sonexaII — Roof Navigation

סימולטור ניווט תלת־ממדי וסביבת למידת חיזוקים. הפרויקט כולל חמש מפות, משחק, שחזור מסלולים, אימון והשוואת מודלים.

![sonexaII navigating the multi-floor building](docs/sonexII_preview.gif)

## הפעלה

בלי התקנה: [ההדגמה ב־Hugging Face](https://huggingface.co/spaces/sahar-yaccov/roof-navigation).

על המחשב נדרש **Python 3.11 עד 3.14** (מומלץ [3.13](https://www.python.org/downloads/)). החבילות עוד לא תומכות ב־3.15. פותחים מסוף בתיקייה הזו ומריצים:

```bash
python3 start.py    # macOS / Linux
```

```powershell
py start.py         # Windows
```

בפעם הראשונה `start.py` יוצר סביבה בתיקייה `.venv`, מתקין את `requirements.txt` (דרוש אינטרנט, כמה דקות) ופותח את הדפדפן. בפעמים הבאות האפליקציה נפתחת מיד. אפשר גם בלחיצה כפולה: `Start_sonexII.bat` ב־Windows, `Start_sonexII.command` ב־macOS. אם macOS חוסם את הקובץ, הריצו את הפקודה מהמסוף. השאירו את המסוף פתוח בזמן השימוש ולחצו `Ctrl+C` כדי לעצור.

התקנה ידנית: `python -m venv .venv`, הפעלת הסביבה (`source .venv/bin/activate` או `.venv\Scripts\Activate.ps1`), `python -m pip install -r requirements.txt` ואז `python app.py --open-browser`.

## אימון ושמירת נתונים

בחרו **אימון בזמן אמת** בממשק. לאימון מהמסוף:

```bash
python train_policies.py --seed 7 --steps 80000
```

לאימון מקובץ ההגדרות המצורף:

```bash
python -m training.auto_train --all-models auto_train.json
```

**עמוד הניסויים.** בראש האפליקציה יש קישור **ניסויים**. בעמוד הזה בוחרים אחד מניסויי הדוח (E1 עד E10) או ניסוי חופשי, מריצים, ומקבלים את אותם גרפים וטבלאות. "הצגת תוצאות שמורות" מציירת את גרפי הדוח מהתוצאות השמורות, בלי אימון. ההסבר המלא ב־[docs/EXPERIMENTS_HE.md](docs/EXPERIMENTS_HE.md#עמוד-הניסויים-בממשק).

**אימון לפי זמן.** כדי לאמן כמה מודלים במקביל עד שהם מגיעים לגג או עד שנגמר הזמן, ולשמור טבלאות וגרפים לדוח: `python timed_training.py run experiments/timed_2h.json`. ההסבר המלא ב־[docs/TIMED_TRAINING_HE.md](docs/TIMED_TRAINING_HE.md). תוצאות שלוש ההרצות נמצאות ב־`results/timed_training/`, והסיכום והתובנות ב־[INSIGHTS.md](INSIGHTS.md).

**פרס על עלייה בקומה.** תיבת הסימון "פרס קטן על עלייה בקומה" בממשק מוסיפה ‎+5 לתגמול על כל קומה שהסוכן עולה, ומורידה 5 על כל קומה שהוא יורד או נופל. כך עלייה וירידה חוזרות לא מרוויחות כלום. ההגדרה חלה על אימון בזמן אמת ועל האימון האוטומטי. בקובץ JSON של האימון האוטומטי מפעילים אותה עם `"floor_bonus": true`. מודלים שאומנו עם הפרס נשמרים בנפרד. ניסוי השוואה: `python experiments.py run experiments/floor_bonus.json --plot`.

תוצאות אימון, יומנים והיסטוריית המשחק נשמרים מקומית ונוצרים בעת הצורך תחת `auto_runs/`, `experiment_history/` וקובץ SQLite. הם אינם חלק מהגרסה הנקייה. קובצי המדיניות המצורפים מאפשרים לפתוח את ההדגמה מיד, בלי להעלות את יומני האימון והמודלים הזמניים.

## שחזור תוצאות הדוח

הדרך הקלה היא עמוד הניסויים באפליקציה. אפשר גם מהמסוף, כשהסביבה `.venv` פעילה (`source .venv/bin/activate` או `.venv\Scripts\activate`):

| ניסוי | פקודה |
| --- | --- |
| כל גרפי הדוח, מהתוצאות השמורות ובלי אימון | `python report_figures.py` |
| E1 מדיניות מוכנה | בעמוד הניסויים |
| E2 סריקת היפר־פרמטרים | `python experiments.py run experiments/moss_sweep.json --plot` |
| E3 תקציב קטן | `python experiments.py run experiments/floor_bonus.json --plot` |
| E4 לפי זמן, שלוש מפות | `python timed_training.py run experiments/timed_2h.json`, ועוד ארבעה seeds על Olympus Citadel: `timed_olympus_seeds` |
| E5, E6, E7 לפי זמן, Cedar | `python timed_training.py run experiments/timed_cedar_seeds.json`, ובאותה צורה `timed_cedar_rest`, `timed_cedar_plus_k0` |
| E8 שעון ומורה | `python experiments.py run experiments/clock_teacher.json --plot` |
| E9 הערכה סופית | `python experiments.py run experiments/final_moss.json --plot`, ובאותה צורה `final_moss_rest`, `final_fern`, `final_fern_rest`, `final_cedar`, `final_cedar_rest` |
| E10 כיוון על Fern Gallery | `python experiments.py run experiments/tune_fern_td.json --plot`, ובאותה צורה `tune_fern_dyna` |

בדיקות: `python -m unittest discover -s tests`

## מבנה

בתיקייה הראשית נמצאים רק הקבצים שמריצים. כל השאר מחולק לפי תפקיד:

| קובץ או תיקייה | תוכן |
| --- | --- |
| `start.py` | התקנה והפעלה |
| `app.py` | הפעלת ממשק Gradio |
| `experiments.py`, `timed_training.py`, `report_figures.py` | ניסויים לפי צעדים, ניסויים לפי זמן, גרפי הדוח |
| `train_policies.py` | אימון המודלים המצורפים |
| `environment/` | הסביבה: מפות, כללי תנועה ותגמול (`building.py`), קוביית האלים, משימות וניקוד |
| `agents/` | הסוכנים: שמונת אלגוריתמי ה־RL (`rl_agent.py`), ‏MCTS, הרשת הנוירונית וניווט לפי מדיניות |
| `training/` | לולאות אימון, בדיקת התכנסות, מדדים, יומנים וגרפי ניסויים |
| `ui/` | הממשק. `simulator_page.py` ו־`experiment_page.py` הם הפריסה, `simulator_events.py` התגובה לכל פעולה, `session.py` מצב המשתמש |
| `policies/` | מודלים מאומנים לדוגמה |
| `experiments/`, `results/` | קובצי ההגדרות של הניסויים והתוצאות שלהם |
| `tests/` | בדיקות |
| `docs/` | תיעוד |

מידע נוסף: [docs/EXPERIMENTS_HE.md](docs/EXPERIMENTS_HE.md), [docs/TIMED_TRAINING_HE.md](docs/TIMED_TRAINING_HE.md), [docs/implementation_he.txt](docs/implementation_he.txt), [docs/implementation_en.txt](docs/implementation_en.txt).
