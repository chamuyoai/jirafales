# Threat Model & Six Context Firewalls

1. **Layer Firewall**: `chamuyo/` contains zero references to `strands`, `gepa`, `optimizer`, `harness`, `chamuyador`, `bedrock`, `amplify`, or `helium`. Verified automatically by `check-layers`.
2. **Progressive Disclosure & Shadow Throwaway**: Only frontmatter loads at startup; one phase loads at a time; `shadow-rehearse-x2` discards raw runs A and B before advancing.
3. **Split & Holdout Isolation**: Optimizer evaluation respects `Split(train=0.5, validation=0.25, test=0.25)` and pinned case flags.
4. **Untrusted Inputs & Secret Scrubbing**: `LocalDriveBus` and `check-layers` reject `AKIA...`, `AIza...`, `sk-...`, private keys, and proprietary `application/vnd.google-apps.*` / `.docx` uploads.
5. **Tamper-Evident Detached Bundles**: Every detached spec and result carries a canonical SHA-256 digest checked on both Python worker execution and browser ingestion.
6. **Zero Fake Cloud Scores**: Every displayed metric carries honest `provenance` (`strands-local-verify`, `lint`, `ratchet`, `local-verify`, or `user`). `n < 20` evaluates strictly as `UNDERPOWERED`.
