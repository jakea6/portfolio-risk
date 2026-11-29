# portfolio-risk

## Run locally
```
python -m pip install -r requirements.txt   # needs Python 3.11+
python -m streamlit run app.py
```
Prices for the 100-asset universe come from `data/prices.csv`; refresh it with `python fetch_data.py`.
Tickers typed in that aren't in the file are downloaded live from Yahoo Finance.

## Share a link (Streamlit Community Cloud)
1. Sign in at https://share.streamlit.io with GitHub and click **Create app**.
2. Pick this repo, branch `main`, main file `app.py`. Under **Advanced settings** choose Python 3.12.
3. Under **Advanced settings > Secrets**, paste the Claude key (see `.streamlit/secrets.toml.example`):
   ```
   ANTHROPIC_API_KEY = "sk-ant-..."
   ```
4. Deploy and share the `*.streamlit.app` link.

Everyone using the app shares this key; there are no AI settings in the sidebar.
For local runs, put the same line in `.streamlit/secrets.toml` (gitignored).
Never commit real keys. Anyone with the link can spend the demo key, so set a spending limit on it.
