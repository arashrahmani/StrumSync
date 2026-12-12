# strumsync app (standalone, no server)

Everything runs on your device: the song is analysed in the browser (analysis.js), songs are saved
in the browser's own storage, and nothing is uploaded. The only network use is the optional
"Find online" lyrics lookup (LRCLIB).

The folder just needs to be put somewhere that serves files over https (free) once.
After the first open the app works offline.

## Put it online once (free, GitHub Pages)
1. On github.com make a new public repository, e.g. `strumsync`.
2. "Add file > Upload files", drag in everything in this `web/` folder (index.html, analysis.js,
   easy.js, sw.js, manifest.webmanifest, the icons folder). Commit.
3. Settings > Pages > Source: "Deploy from a branch", branch `main`, folder `/ (root)`. Save.
4. After a minute the app is at `https://<your-user>.github.io/strumsync/`.

## PC (Ubuntu, Windows, Mac)
Open the link in Chrome or Edge, then the install icon in the address bar (or menu > "Install strumsync").
No internet at all? `cd web && python3 -m http.server 8000` and open http://localhost:8000 instead.

## Android
Open the link in Chrome > menu (three dots) > "Add to Home screen" / "Install app".

## iPhone / iPad
Open the link in Safari > Share > "Add to Home Screen". (Must be Safari, and https.)

## Updating
After changing the template run `python tools/build_web.py`, then upload the files again.

## Chord model
Chords come from the BTC model (Park et al., ISMIR 2019, MIT licence, github.com/jayg996/BTC-ISMIR19),
run in plain JavaScript by `btc.js` with weights in `models/btc-large.bin` (6 MB, half precision,
made with `tools/export_btc.py`). If the model can't load, the app falls back to the simple matcher.

## Beat, bar and time-signature model
`beats.js` is a JavaScript port of madmom's joint beat/downbeat network and bar-tracking HMM
(Böck, Krebs & Widmer 2016). Weights: 4 of the 8 networks from github.com/CPJKU/madmom_models,
licence CC BY-NC-SA 4.0 (non-commercial use only), packed by `tools/export_beats.py` into `models/beats-4.bin`.
