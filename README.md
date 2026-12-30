# AI Research Assistant

A beginner-friendly, single-agent research assistant built with Streamlit, CrewAI,
Google Gemini and DuckDuckGo search. CrewAI's native Google GenAI integration is used.

## Features

- Enter a research topic and select research depth.
- A single CrewAI agent searches the web using DuckDuckGo.
- Gemini analyzes the available search findings and drafts a structured report.
- Download the report as Markdown or TXT.
- Streamlit interface designed for deployment on Streamlit Community Cloud.

## Project files

```text
ai-research-agent/
├── .gitignore
├── README.md
├── agent.py
├── app.py
└── requirements.txt
```

## Deploy on Streamlit Community Cloud

1. Upload these files to a GitHub repository.
2. Create a new app at https://share.streamlit.io/.
3. Select your repository, branch and `app.py` as the main file.
4. Open the app's Settings → Secrets.
5. Add your Gemini API key as shown below.

## Streamlit secrets

```toml
GEMINI_API_KEY = "paste-your-google-ai-studio-api-key-here"
GEMINI_MODELS = "your-primary-model-id,your-backup-model-id"
```

Never commit your real API key to GitHub.

## Model configuration and fallback

Add a comma-separated list of exact Gemini API model IDs to `GEMINI_MODELS`.
The app tries them in order. If one model fails, it tries the next configured
model. This is best-effort fallback: it cannot guarantee availability if all
models are out of quota or unavailable.

Before adding "Gemini Helium", confirm its exact API model ID and access in
Google AI Studio / Google's current Gemini API model catalogue. A display name
or nickname is not necessarily a valid API model ID. Put the verified ID first,
followed by verified backup model IDs. Do not assume a model has free API quota.

## Important limitations

- DuckDuckGo search results are discovery results, not proof that a page has
  been opened or independently verified.
- The number of sources is a target, not a guarantee.
- Free API quotas, model availability, and package versions can change.
- Always check important facts against the original source documents.

## Security

- Keep `GEMINI_API_KEY` in Streamlit Secrets.
- Do not upload `.streamlit/secrets.toml` or `.env` to GitHub.
