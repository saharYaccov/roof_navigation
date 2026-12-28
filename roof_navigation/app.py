"""sonexaII building lab. Start with python app.py and open the local Gradio URL."""

import argparse
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
try:
    import gradio as gr
    import orjson  # noqa: F401
except ModuleNotFoundError:
    if __name__ != "__main__" or "SONEXA_STARTED" in os.environ:
        raise
    # A computer without the packages: start.py installs them into .venv and opens the app from there.
    import start

    raise SystemExit(start.main(package_missing=True)) from None

from ui import experiment_page, simulator_page
from ui.styles import EXPERIMENTS_CSS, SIMULATOR_CSS


def create_app():
    with gr.Blocks(title="sonexaII · הבניין המשתנה", analytics_enabled=False) as app:
        simulator_page.build_page(app)
    with app.route("ניסויים", "experiments") as page:
        gr.Navbar(main_page_name="סימולטור")
        experiment_page.build_page(page)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    create_app().launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=False,
        inbrowser=args.open_browser,
        css=SIMULATOR_CSS + EXPERIMENTS_CSS,
        theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
        footer_links=[],
        show_error=True,
    )
