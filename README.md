# Jirafales (`0.1.0`)

Workshop Ledger diagnostic web app + pure-Python skill evaluation runner (`runner/jirafales/`).

## Quick Start (AI Studio Build, Amplify, or Local)
1. Point your platform at `https://github.com/chamuyoai/jirafales` (Node `>=18`, zero npm dependencies).
2. Add server secrets (see `.env.example`):
   - **Recommended:** `GOOGLE_CLIENT_ID` + `GOOGLE_CLIENT_SECRET` (add `<your-app-url>/auth/callback` as an authorized redirect URI in Google Cloud Console).
   - **Or quick test:** `GOOGLE_DRIVE_ACCESS_TOKEN`.
3. Run `npm start` (port `8080`) and click **Connect Google Drive** once.

Tokens stay strictly on the server—no token input box exists in the browser UI.
