# portfolio-risk

## Run locally
```
python -m pip install -r requirements.txt   # needs Python 3.11+
python -m streamlit run app.py
```

## Share a link (Streamlit Community Cloud)
1. Sign in at https://share.streamlit.io with GitHub and click **Create app**.
2. Pick this repo, branch `main`, main file `app.py`. Under **Advanced settings** choose Python 3.12.
3. Under **Advanced settings > Secrets**, paste the key(s) for your provider (see `.streamlit/secrets.toml.example`):
   ```
   ANTHROPIC_API_KEY = "sk-ant-..."
   ```
4. Deploy and share the `*.streamlit.app` link.

With a secret set, users don't need to type an API key in the sidebar; one typed there still overrides it.
Never commit real keys. Anyone with the link can spend the demo key, so set a spending limit on it.
